"""Candidate generation: extra candidate sources and the union of all sources.

Two lightweight sources live here (the heavy ones, EASE and the two-tower, are
in ``animerec.models``):

* :class:`FranchiseNext` -- "next in franchise": for every franchise a user has
  started, the earliest unwatched entry whose direct prequels the user has
  completed.
* :class:`ContentSimilarity` -- cosine between item content vectors and the
  user's grade-weighted profile. Works for cold items.

:func:`generate_candidates` takes the top ``per_source`` items of each source
(after masking history and disallowed items) and returns their union as a long
frame with per-source scores and ranks. :func:`candidate_recall` measures how
many held-out targets survive candidate generation.

Conventions shared with :mod:`animerec.ranker`:

* ``UserHistory`` entries are assumed to be in chronological order (oldest
  first), as produced by the split; "recency" is the relative position of an
  entry in its history.
* Every per-user quantity is computed from the history only (no targets, no
  live catalogue stats).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from animerec.data.schema import Status, grade, shrunk_user_mean
from animerec.models.base import Recommender, TrainData, UserHistory

logger = logging.getLogger(__name__)

DEFAULT_GLOBAL_MEAN = 7.0
"""Fallback global mean score used for user grades when no split meta is available."""

RECENCY_BONUS = 0.1
"""FranchiseNext: max bonus added to the franchise grade for the most recently touched franchise."""

_WATCHED_STATUSES = np.array([int(Status.WATCHING), int(Status.COMPLETED)], dtype=np.int8)


# ---------------------------------------------------------------------------
# History helpers (vectorized over a list of UserHistory)
# ---------------------------------------------------------------------------
@dataclass
class HistoryArrays:
    """All entries of a list of histories, flattened into aligned arrays.

    ``row`` indexes into the history list, ``pos`` is the entry's position within
    its history (0 = oldest) and ``recency`` is ``pos / (len - 1)`` (1 = most recent).
    ``grade`` uses the user's shrunk mean over the scored history entries.
    """

    row: np.ndarray  # int64 [n_entries]
    item: np.ndarray  # int64 [n_entries]
    status: np.ndarray  # int8
    score: np.ndarray  # int8
    pos: np.ndarray  # int64
    recency: np.ndarray  # float32
    grade: np.ndarray  # int8
    lengths: np.ndarray  # int64 [n_users]
    user_mean: np.ndarray  # float32 [n_users], shrunk mean of scored history entries
    n_scored: np.ndarray  # int64 [n_users]

    @property
    def n_users(self) -> int:
        return len(self.lengths)


def history_arrays(histories: Sequence[UserHistory], global_mean: float) -> HistoryArrays:
    """Flatten histories into aligned arrays and compute per-entry grades."""
    n_users = len(histories)
    lengths = np.fromiter((len(h) for h in histories), dtype=np.int64, count=n_users)
    total = int(lengths.sum())
    if total:
        item = np.concatenate([h.item_idx for h in histories]).astype(np.int64)
        status = np.concatenate([h.status for h in histories]).astype(np.int8)
        score = np.concatenate([h.score for h in histories]).astype(np.int8)
    else:
        item = np.zeros(0, dtype=np.int64)
        status = np.zeros(0, dtype=np.int8)
        score = np.zeros(0, dtype=np.int8)
    row = np.repeat(np.arange(n_users, dtype=np.int64), lengths)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]) if n_users else np.zeros(0, dtype=np.int64)
    pos = np.arange(total, dtype=np.int64) - np.repeat(starts, lengths)
    denom = np.maximum(lengths - 1, 1)[row] if total else np.ones(0)
    recency = (pos / denom).astype(np.float32)

    scored = score > 0
    sum_scores = np.bincount(row[scored], weights=score[scored].astype(np.float64), minlength=n_users)
    n_scored = np.bincount(row[scored], minlength=n_users).astype(np.int64)
    user_mean = shrunk_user_mean(sum_scores, n_scored, float(global_mean)).astype(np.float32)
    g = grade(score, status, user_mean[row]) if total else np.zeros(0, dtype=np.int8)
    return HistoryArrays(
        row=row,
        item=item,
        status=status,
        score=score,
        pos=pos,
        recency=recency,
        grade=g,
        lengths=lengths,
        user_mean=user_mean,
        n_scored=n_scored,
    )


def _user_item_matrix(
    row: np.ndarray, item: np.ndarray, values: np.ndarray, n_users: int, n_items: int
) -> sp.csr_matrix:
    """Sparse [n_users, n_items] matrix; duplicate (row, item) pairs are summed."""
    m = sp.csr_matrix((values.astype(np.float32), (row, item)), shape=(n_users, n_items), dtype=np.float32)
    m.sum_duplicates()
    return m


def profile_weights(h: HistoryArrays) -> np.ndarray:
    """Grade weights for content profiles; users without any positive grade weigh every entry 1."""
    w = h.grade.astype(np.float32)
    per_user = np.bincount(h.row, weights=w, minlength=h.n_users)
    fallback = per_user[h.row] <= 0
    w[fallback] = 1.0
    return w


def _resolve_global_mean(data: TrainData) -> float:
    gm = data.meta.get("global_mean") if data.meta else None
    if gm is not None:
        return float(gm)
    inter = data.interactions
    scored = inter["score"].to_numpy() > 0
    if scored.any():
        return float(inter["score"].to_numpy()[scored].astype(np.float64).mean())
    return DEFAULT_GLOBAL_MEAN


def _expand_ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Concatenate ``arange(s, s + c)`` for every (s, c) without a Python loop."""
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    offsets = np.repeat(starts - np.concatenate([[0], np.cumsum(counts)[:-1]]), counts)
    return np.arange(total, dtype=np.int64) + offsets


# ---------------------------------------------------------------------------
# Franchise index (shared by FranchiseNext and ranker features)
# ---------------------------------------------------------------------------
@dataclass
class FranchiseIndex:
    """Franchise structure addressed by item_idx.

    ``franchise_of[i]`` is a dense franchise code (``-1`` if unknown), ``order[i]``
    the watch order inside the franchise, ``prequels`` a CSR [n_items, n_items]
    with ``prequels[i, j] = 1`` iff ``j`` is a direct prequel of ``i``.
    ``members`` / ``member_ptr`` list each franchise's items sorted by order.
    """

    franchise_of: np.ndarray  # int64 [n_items]
    order: np.ndarray  # int64 [n_items] (large value if unknown)
    prequels: sp.csr_matrix  # float32 [n_items, n_items]
    n_franchises: int

    def __post_init__(self) -> None:
        self.n_items = len(self.franchise_of)
        self.n_prequels = np.diff(self.prequels.indptr).astype(np.int64)
        known = np.flatnonzero(self.franchise_of >= 0)
        srt = known[np.lexsort((known, self.order[known], self.franchise_of[known]))]
        self.members = srt.astype(np.int64)
        counts = np.bincount(self.franchise_of[srt], minlength=self.n_franchises)
        self.member_ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.sizes = counts.astype(np.int64)
        # item -> franchise one-hot [n_items, n_franchises] (unknown items have no column)
        self.onehot = sp.csr_matrix(
            (np.ones(len(known), dtype=np.float32), (known, self.franchise_of[known])),
            shape=(self.n_items, max(self.n_franchises, 1)),
        )

    @classmethod
    def from_frames(cls, franchises: pd.DataFrame, items: pd.DataFrame) -> FranchiseIndex:
        """Build from ``franchises.parquet`` (anime_id keyed) and the split's item index."""
        n_items = int(items["item_idx"].max()) + 1 if len(items) else 0
        id_to_idx = pd.Series(items["item_idx"].to_numpy(np.int64), index=items["anime_id"].to_numpy(np.int64))
        fr = franchises[franchises["anime_id"].isin(id_to_idx.index)]
        idx = id_to_idx.reindex(fr["anime_id"].to_numpy(np.int64)).to_numpy(np.int64)
        codes, _ = pd.factorize(fr["franchise_id"], sort=True)
        franchise_of = np.full(n_items, -1, dtype=np.int64)
        franchise_of[idx] = codes
        order = np.full(n_items, np.iinfo(np.int32).max, dtype=np.int64)
        order[idx] = fr["order"].to_numpy(np.int64)

        if "prequel_ids" in fr.columns and len(fr):
            pq = pd.DataFrame({"item": idx, "prequel_ids": fr["prequel_ids"].to_numpy()})
            pq = pq.explode("prequel_ids").dropna(subset=["prequel_ids"])
            pre_idx = id_to_idx.reindex(pq["prequel_ids"].to_numpy(np.int64)).to_numpy()
            ok = ~np.isnan(pre_idx.astype(np.float64))
            rows = pq["item"].to_numpy(np.int64)[ok]
            cols = pre_idx[ok].astype(np.int64)
            keep = rows != cols
            rows, cols = rows[keep], cols[keep]
        else:
            rows = cols = np.zeros(0, dtype=np.int64)
        prequels = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_items, n_items))
        prequels.sum_duplicates()
        prequels.data[:] = 1.0
        return cls(
            franchise_of=franchise_of,
            order=order,
            prequels=prequels,
            n_franchises=int(codes.max()) + 1 if len(codes) else 0,
        )

    def restricted(self, keep: np.ndarray) -> FranchiseIndex:
        """The franchise structure as it was known when only items with ``keep[i]`` existed.

        Items not kept leave their franchise (``franchise_of = -1``), prequel edges
        touching them are dropped and ``order`` is re-ranked densely among the kept
        members of each franchise. Franchise codes are unchanged (a franchise may
        end up empty). Used to compute ranker features as of a reference time, so
        entries announced or aired later do not leak into ``fr_size`` / ``fr_order``.
        """
        keep = np.asarray(keep, dtype=bool)
        if keep.shape != (self.n_items,):
            raise ValueError(f"keep has shape {keep.shape}, expected ({self.n_items},)")
        if keep.all():
            return self
        franchise_of = np.where(keep, self.franchise_of, -1)
        order = np.full(self.n_items, np.iinfo(np.int32).max, dtype=np.int64)
        known = np.flatnonzero(franchise_of >= 0)
        if len(known):
            srt = known[np.lexsort((known, self.order[known], franchise_of[known]))]
            fr_sorted = franchise_of[srt]
            first = np.r_[True, fr_sorted[1:] != fr_sorted[:-1]]
            group_start = np.maximum.accumulate(np.where(first, np.arange(len(srt)), 0))
            order[srt] = np.arange(len(srt)) - group_start
        coo = self.prequels.tocoo()
        ok = keep[coo.row] & keep[coo.col]
        prequels = sp.csr_matrix((coo.data[ok], (coo.row[ok], coo.col[ok])), shape=self.prequels.shape)
        return FranchiseIndex(franchise_of=franchise_of, order=order, prequels=prequels, n_franchises=self.n_franchises)

    def to_arrays(self) -> dict[str, np.ndarray]:
        coo = self.prequels.tocoo()
        return {
            "franchise_of": self.franchise_of,
            "order": self.order,
            "pre_rows": coo.row.astype(np.int64),
            "pre_cols": coo.col.astype(np.int64),
            "n_franchises": np.array(self.n_franchises),
        }

    @classmethod
    def from_arrays(cls, a: Mapping[str, np.ndarray]) -> FranchiseIndex:
        n_items = len(a["franchise_of"])
        pre = sp.csr_matrix(
            (np.ones(len(a["pre_rows"]), dtype=np.float32), (a["pre_rows"], a["pre_cols"])), shape=(n_items, n_items)
        )
        return cls(
            franchise_of=np.asarray(a["franchise_of"], dtype=np.int64),
            order=np.asarray(a["order"], dtype=np.int64),
            prequels=pre,
            n_franchises=int(a["n_franchises"]),
        )

    def completed_prequels(self, completed: sp.csr_matrix, rows: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Number of direct prequels of ``items[k]`` completed by user ``rows[k]``.

        ``completed`` is a [n_users, n_items] 0/1 matrix of completed entries.
        """
        if len(rows) == 0:
            return np.zeros(0, dtype=np.int64)
        m = (completed @ self.prequels.T).tocsr()
        return np.asarray(m[rows, items]).ravel().astype(np.int64)


# ---------------------------------------------------------------------------
# FranchiseNext
# ---------------------------------------------------------------------------
class FranchiseNext:
    """Next-in-franchise candidate source.

    For every franchise containing a watching/completed entry of the user, score
    the earliest (by franchise order) entry that is not on the user's list
    (plan-to-watch counts as not watched) and whose direct prequels the user has
    all completed. Score = max grade the user gave within the franchise plus up
    to :data:`RECENCY_BONUS` for how recently (in list order) the user touched it.
    Everything else is ``-inf``. Non-recommendable media are never picked.
    """

    name = "franchise_next"

    def __init__(self, franchises: pd.DataFrame, items: pd.DataFrame, global_mean: float = DEFAULT_GLOBAL_MEAN) -> None:
        self.index = FranchiseIndex.from_frames(franchises, items)
        self.global_mean = float(global_mean)
        n = self.index.n_items
        if "recommendable" in items.columns:
            rec = np.ones(n, dtype=bool)
            rec[items["item_idx"].to_numpy(np.int64)] = items["recommendable"].to_numpy(bool)
        else:
            rec = np.ones(n, dtype=bool)
        self.recommendable = rec

    @property
    def n_items(self) -> int:
        return self.index.n_items

    def fit(self, data: TrainData) -> FranchiseNext:
        """No learning; picks up the split's global mean for user grades."""
        self.global_mean = _resolve_global_mean(data)
        return self

    def score(self, histories: list[UserHistory]) -> np.ndarray:
        n_users, n_items = len(histories), self.n_items
        out = np.full((n_users, n_items), -np.inf, dtype=np.float32)
        rows, items, scores = self.score_pairs(histories)
        out[rows, items] = scores
        return out

    def score_pairs(self, histories: Sequence[UserHistory]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sparse form of :meth:`score`: (row, item_idx, score) for the finite entries."""
        idx = self.index
        n_items = idx.n_items
        h = history_arrays(histories, self.global_mean)
        empty = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32))
        if len(h.item) == 0 or idx.n_franchises == 0:
            return empty
        fr = idx.franchise_of[h.item]
        inf = fr >= 0
        if not inf.any():
            return empty
        # per (user, franchise): started flag, max grade, max recency
        key = h.row[inf] * idx.n_franchises + fr[inf]
        uniq, inv = np.unique(key, return_inverse=True)
        started = np.zeros(len(uniq), dtype=bool)
        np.logical_or.at(started, inv, np.isin(h.status[inf], _WATCHED_STATUSES))
        max_grade = np.zeros(len(uniq), dtype=np.float32)
        np.maximum.at(max_grade, inv, h.grade[inf].astype(np.float32))
        max_rec = np.zeros(len(uniq), dtype=np.float32)
        np.maximum.at(max_rec, inv, h.recency[inf])
        uniq, max_grade, max_rec = uniq[started], max_grade[started], max_rec[started]
        if len(uniq) == 0:
            return empty
        p_row, p_fr = uniq // idx.n_franchises, uniq % idx.n_franchises
        pair_score = max_grade + RECENCY_BONUS * max_rec

        # expand to every member of each started franchise (members are sorted by order)
        counts = idx.sizes[p_fr]
        member_pos = _expand_ranges(idx.member_ptr[p_fr], counts)
        c_item = idx.members[member_pos]
        c_pair = np.repeat(np.arange(len(uniq)), counts)
        c_row = p_row[c_pair]

        # drop items already on the list (plan-to-watch does not count as watched)
        listed = h.status != int(Status.PLAN_TO_WATCH)
        listed_keys = np.unique(h.row[listed] * n_items + h.item[listed])
        keep = ~np.isin(c_row * n_items + c_item, listed_keys, assume_unique=False)
        keep &= self.recommendable[c_item]
        c_item, c_pair, c_row = c_item[keep], c_pair[keep], c_row[keep]
        if len(c_item) == 0:
            return empty

        # prequel gate: all direct prequels completed
        comp = h.status == int(Status.COMPLETED)
        completed = _user_item_matrix(h.row[comp], h.item[comp], np.ones(int(comp.sum())), h.n_users, n_items)
        completed.data[:] = 1.0
        n_done = idx.completed_prequels(completed, c_row, c_item)
        ok = n_done >= idx.n_prequels[c_item]
        c_item, c_pair, c_row = c_item[ok], c_pair[ok], c_row[ok]
        if len(c_item) == 0:
            return empty

        # earliest eligible entry per (user, franchise): members are already in order within a pair
        _, first = np.unique(c_pair, return_index=True)
        return c_row[first], c_item[first], pair_score[c_pair[first]].astype(np.float32)

    def save(self, path: str) -> None:
        arrays = self.index.to_arrays()
        with open(path, "wb") as f:
            np.savez(f, recommendable=self.recommendable, global_mean=np.array(self.global_mean), **arrays)

    @classmethod
    def load(cls, path: str) -> FranchiseNext:
        with np.load(path) as a:
            arrays = {k: a[k] for k in a.files}
        obj = cls.__new__(cls)
        obj.index = FranchiseIndex.from_arrays(arrays)
        obj.recommendable = arrays["recommendable"].astype(bool)
        obj.global_mean = float(arrays["global_mean"])
        return obj


# ---------------------------------------------------------------------------
# Content vectors and ContentSimilarity
# ---------------------------------------------------------------------------
def _row_normalize(m: sp.csr_matrix | np.ndarray) -> sp.csr_matrix | np.ndarray:
    if sp.issparse(m):
        m = sp.csr_matrix(m, dtype=np.float32)
        norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
        inv = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
        return sp.csr_matrix(sp.diags(inv.astype(np.float32)) @ m)
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, norms, out=np.zeros_like(m), where=norms > 0)


def multi_hot(idx: np.ndarray, n_cols: int | None = None) -> sp.csr_matrix:
    """[n_items, n_cols] 0/1 CSR from a padded index matrix (0 = padding)."""
    idx = np.asarray(idx, dtype=np.int64)
    if idx.ndim == 1:
        idx = idx[:, None]
    n_items = idx.shape[0]
    if n_cols is None:
        n_cols = int(idx.max()) + 1 if idx.size else 1
    r, c = np.nonzero(idx > 0)
    m = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, idx[r, c])), shape=(n_items, max(n_cols, 1)))
    m.sum_duplicates()
    m.data[:] = 1.0
    return m


def content_vectors(features, studio_weight: float = 0.5, text_weight: float = 1.0) -> sp.csr_matrix:
    """L2-normalized sparse content vectors: [genre multi-hot | studio multi-hot | text embedding].

    Each block is L2-normalized before weighting so no block dominates by size.
    ``features`` is an ``animerec.data.features.ItemFeatures`` (only its
    ``genre_idx``, ``studio_idx`` and ``text`` attributes are used).
    """
    blocks = [_row_normalize(multi_hot(features.genre_idx))]
    studio = getattr(features, "studio_idx", None)
    if studio is not None and np.asarray(studio).size and studio_weight > 0:
        blocks.append(_row_normalize(multi_hot(studio)) * np.float32(studio_weight))
    text = getattr(features, "text", None)
    if text is not None and np.asarray(text).size and text_weight > 0 and np.any(text):
        blocks.append(sp.csr_matrix(_row_normalize(np.asarray(text, dtype=np.float32)) * np.float32(text_weight)))
    return _row_normalize(sp.hstack(blocks, format="csr"))


def _profile_cosine(weights: sp.csr_matrix, vectors: sp.csr_matrix | np.ndarray) -> np.ndarray:
    """Cosine of each user's weighted profile with every item: [n_users, n_items] float32.

    ``vectors`` must be row-normalized; ``weights`` is [n_users, n_items].
    """
    prof = weights @ vectors
    prof = prof.toarray() if sp.issparse(prof) else np.asarray(prof)
    prof = _row_normalize(prof.astype(np.float32))
    return np.asarray(vectors @ prof.T, dtype=np.float32).T


class ContentSimilarity:
    """Content-based candidate source; scores cold items too.

    Item vectors are either the provided ``item_vectors`` (e.g. two-tower item
    vectors) or genre/studio multi-hot + text embeddings from ``features``. The
    user profile is the grade-weighted sum of history item vectors (every entry
    weighs 1 for users without a positive grade); score = cosine. Users with an
    empty history score 0 everywhere.
    """

    name = "content"

    def __init__(
        self,
        features=None,
        item_vectors: np.ndarray | None = None,
        global_mean: float = DEFAULT_GLOBAL_MEAN,
        batch_size: int = 1024,
    ) -> None:
        if item_vectors is not None:
            self.vectors: sp.csr_matrix | np.ndarray = _row_normalize(np.asarray(item_vectors, dtype=np.float32))
        elif features is not None:
            self.vectors = content_vectors(features)
        else:
            raise ValueError("ContentSimilarity needs features or item_vectors")
        self.global_mean = float(global_mean)
        self.batch_size = int(batch_size)

    @property
    def n_items(self) -> int:
        return int(self.vectors.shape[0])

    def fit(self, data: TrainData) -> ContentSimilarity:
        """No learning; picks up the split's global mean for user grades."""
        self.global_mean = _resolve_global_mean(data)
        return self

    def score(self, histories: list[UserHistory]) -> np.ndarray:
        out = np.zeros((len(histories), self.n_items), dtype=np.float32)
        for start in range(0, len(histories), self.batch_size):
            batch = histories[start : start + self.batch_size]
            h = history_arrays(batch, self.global_mean)
            w = _user_item_matrix(h.row, h.item, profile_weights(h), len(batch), self.n_items)
            out[start : start + len(batch)] = _profile_cosine(w, self.vectors)
        return out

    def save(self, path: str) -> None:
        payload: dict[str, np.ndarray] = {"global_mean": np.array(self.global_mean)}
        if sp.issparse(self.vectors):
            v = self.vectors.tocsr()
            payload.update(
                kind=np.array("sparse"), data=v.data, indices=v.indices, indptr=v.indptr, shape=np.array(v.shape)
            )
        else:
            payload.update(kind=np.array("dense"), dense=self.vectors)
        with open(path, "wb") as f:
            np.savez(f, **payload)

    @classmethod
    def load(cls, path: str) -> ContentSimilarity:
        with np.load(path) as a:
            obj = cls.__new__(cls)
            if str(a["kind"]) == "sparse":
                obj.vectors = sp.csr_matrix((a["data"], a["indices"], a["indptr"]), shape=tuple(a["shape"]))
            else:
                obj.vectors = a["dense"]
            obj.global_mean = float(a["global_mean"])
        obj.batch_size = 1024
        return obj


# ---------------------------------------------------------------------------
# Union of candidate sources
# ---------------------------------------------------------------------------
def _top_k(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-k finite entries per row: (row, item, score, rank 1..k), best first."""
    n_rows, n_items = scores.shape
    k = min(k, n_items)
    if k <= 0 or n_rows == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, np.zeros(0, dtype=np.float32), z
    if k < n_items:
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    else:
        part = np.broadcast_to(np.arange(n_items), (n_rows, n_items))
    vals = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-vals, axis=1, kind="stable")
    items = np.take_along_axis(part, order, axis=1)
    vals = np.take_along_axis(vals, order, axis=1)
    ranks = np.broadcast_to(np.arange(1, k + 1, dtype=np.int64), (n_rows, k))
    rows = np.broadcast_to(np.arange(n_rows, dtype=np.int64)[:, None], (n_rows, k))
    finite = np.isfinite(vals)
    return rows[finite], items[finite].astype(np.int64), vals[finite].astype(np.float32), ranks[finite]


def generate_candidates(
    histories: list[UserHistory],
    sources: dict[str, Recommender],
    per_source: int,
    mask: np.ndarray | None = None,
    batch_size: int = 1024,
) -> pd.DataFrame:
    """Union of every source's top ``per_source`` items per user.

    History items and items where ``mask`` (bool [n_items], True = not allowed)
    is set are excluded before taking each source's top-k; ``-inf`` / NaN scores
    are never retrieved.

    Returns one row per (user, item) candidate, sorted by ``row`` then ``item_idx``:
    ``row`` (index into ``histories``), ``user_key``, ``item_idx``, ``n_sources``,
    and for each source ``s``: ``f"{s}_score"`` (float32, NaN if not retrieved by s)
    and ``f"{s}_rank"`` (int32, 1-based, ``per_source + 1`` if not retrieved).
    """
    names = list(sources)
    cols: dict[str, list[np.ndarray]] = {c: [] for c in ["row", "user_key", "item_idx", "n_sources"]}
    for s in names:
        cols[f"{s}_score"] = []
        cols[f"{s}_rank"] = []
    user_keys = np.fromiter((h.user_key for h in histories), dtype=np.int64, count=len(histories))

    for start in range(0, len(histories), batch_size):
        batch = histories[start : start + batch_size]
        n_b = len(batch)
        lens = np.fromiter((len(h) for h in batch), dtype=np.int64, count=n_b)
        h_rows = np.repeat(np.arange(n_b), lens)
        h_items = (
            np.concatenate([h.item_idx for h in batch]).astype(np.int64) if lens.sum() else np.zeros(0, dtype=np.int64)
        )
        per: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        n_items = None
        for s in names:
            sc = np.array(sources[s].score(batch), dtype=np.float32, copy=True)
            if n_items is None:
                n_items = sc.shape[1]
            elif sc.shape[1] != n_items:
                raise ValueError(f"source {s!r} scores {sc.shape[1]} items, expected {n_items}")
            sc[np.isnan(sc)] = -np.inf
            sc[h_rows, h_items] = -np.inf
            if mask is not None:
                sc[:, np.asarray(mask, dtype=bool)] = -np.inf
            r, i, v, rk = _top_k(sc, per_source)
            per[s] = (r * n_items + i, v, rk)
            del sc
        if not names or n_items is None:
            break
        keys = np.unique(np.concatenate([per[s][0] for s in names]))
        n_src = np.zeros(len(keys), dtype=np.int32)
        for s in names:
            k_s, v, rk = per[s]
            score_col = np.full(len(keys), np.nan, dtype=np.float32)
            rank_col = np.full(len(keys), per_source + 1, dtype=np.int32)
            p = np.searchsorted(keys, k_s)
            score_col[p] = v
            rank_col[p] = rk
            n_src[p] += 1
            cols[f"{s}_score"].append(score_col)
            cols[f"{s}_rank"].append(rank_col)
        local_row = keys // n_items
        cols["row"].append((local_row + start).astype(np.int64))
        cols["user_key"].append(user_keys[local_row + start])
        cols["item_idx"].append((keys % n_items).astype(np.int64))
        cols["n_sources"].append(n_src)

    dtypes = {"row": np.int64, "user_key": np.int64, "item_idx": np.int64, "n_sources": np.int32}
    for s in names:
        dtypes[f"{s}_score"] = np.float32
        dtypes[f"{s}_rank"] = np.int32
    frame = pd.DataFrame(
        {c: (np.concatenate(v) if v else np.zeros(0, dtype=dtypes[c])).astype(dtypes[c]) for c, v in cols.items()}
    )
    logger.info(
        "candidates: %d users, %d candidates (%.1f per user) from %s",
        len(histories),
        len(frame),
        len(frame) / max(len(histories), 1),
        names,
    )
    return frame


def candidate_sources(cands: pd.DataFrame) -> list[str]:
    """Source names present in a candidate frame (from its ``*_score`` columns)."""
    return [c[: -len("_score")] for c in cands.columns if c.endswith("_score")]


def candidate_recall(cands: pd.DataFrame, targets: pd.DataFrame, histories: Sequence[UserHistory]) -> dict:
    """Recall of the candidate union and of each source, averaged over users with targets.

    Per user, recall = (#targets among candidates) / (#targets). Only users in
    ``histories`` with at least one target count. Also reports each source's
    marginal recall (union recall minus recall of the union without that source).

    Returns ``{"n_users", "avg_candidates", "union", "sources": {s: r}, "marginal": {s: r}}``.
    """
    keys = np.fromiter((h.user_key for h in histories), dtype=np.int64, count=len(histories))
    tg = targets[targets["user_key"].isin(keys)][["user_key", "item_idx"]].drop_duplicates()
    names = candidate_sources(cands)
    result: dict = {
        "n_users": 0,
        "avg_candidates": float(len(cands) / max(len(histories), 1)),
        "union": float("nan"),
        "sources": {},
        "marginal": {},
    }
    if tg.empty:
        return result
    flags = cands[["user_key", "item_idx"]].copy()
    for s in names:
        flags[s] = cands[f"{s}_score"].notna().to_numpy()
    m = tg.merge(flags, on=["user_key", "item_idx"], how="left")
    hit = {s: m[s].eq(True).to_numpy() for s in names}
    in_union = np.zeros(len(m), dtype=bool)
    for s in names:
        in_union |= hit[s]
    user_codes, uidx = np.unique(m["user_key"].to_numpy(), return_inverse=True)
    n_t = np.bincount(uidx).astype(np.float64)

    def recall(h: np.ndarray) -> float:
        return float(np.mean(np.bincount(uidx, weights=h.astype(np.float64), minlength=len(n_t)) / n_t))

    result["n_users"] = int(len(user_codes))
    result["union"] = recall(in_union)
    for s in names:
        result["sources"][s] = recall(hit[s])
        others = np.zeros(len(m), dtype=bool)
        for o in names:
            if o != s:
                others |= hit[o]
        result["marginal"][s] = result["union"] - recall(others)
    return result
