"""Learning-to-rank stage: candidate features, LightGBM lambdarank, and the ranked pipeline.

Leakage rules (see docs/DESIGN.md):

* Features use only the user's history (pre-cutoff list entries), the split's
  ``item_stats`` (computed from pre-cutoff train rows), static item metadata
  (``ItemFeatures``, start date, franchise structure) and the candidate sources'
  own outputs. Live catalogue stats (``anime.mean``, ``num_list_users``, ...)
  are never used.
* Labels come from the fold's post-cutoff targets; the ranker is trained on a
  fold of users the candidate sources never saw.
* Candidate rows are sorted by user (``row``) and ``groups`` are the run lengths
  of that sorted order, so LightGBM query groups always align with the rows.
"""

from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from animerec.candidates import (
    FranchiseIndex,
    HistoryArrays,
    _profile_cosine,
    _row_normalize,
    _user_item_matrix,
    candidate_sources,
    content_vectors,
    generate_candidates,
    history_arrays,
    multi_hot,
    profile_weights,
)
from animerec.data.schema import Status
from animerec.data.splits import hash_unit
from animerec.models.base import Recommender, TrainData, UserHistory

logger = logging.getLogger(__name__)

FEATURE_VERSION = 1
LABEL_GAIN = [0, 1, 3, 7]
EVAL_AT = [20]
_LGB_HAS_EVAL_X = "eval_X" in inspect.signature(lgb.LGBMRanker.fit).parameters

ITEM_STAT_COLS = (
    "n_list",
    "n_scored",
    "mean_score",
    "completion_rate",
    "drop_rate",
    "ptw_rate",
    "log_pop",
    "recent_pop",
)
CATEGORICAL_FEATURES = ("item_media_type", "item_source", "item_rating")
_CAT_FIELDS = ("media_type", "source", "rating")
_ORDINAL_CAT_FIELDS = ("year_bucket", "episodes_bucket")
NON_FEATURE_COLS = frozenset({"row", "user_key", "item_idx", "label", "grade"})
FRANCHISE_FEATURES = (
    "fr_started",
    "fr_n_seen",
    "fr_max_score",
    "fr_max_grade",
    "fr_order",
    "fr_size",
    "item_n_prequels",
    "prequels_completed_frac",
    "all_prequels_completed",
)


# ---------------------------------------------------------------------------
# Item-side context (precomputable once per split / serving process)
# ---------------------------------------------------------------------------
def _to_utc(ts: Any) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def started_by(items: pd.DataFrame, n_items: int, ref_ts: Any) -> np.ndarray:
    """Bool [n_items]: the item had started by ``ref_ts`` (``start_ts < ref_ts``).

    Items with an unknown start fall back to ``aired_before_cutoff`` when the
    item table has it (the split's evidence that the item existed), else count
    as started. Items absent from ``items`` count as not started.
    """
    out = np.zeros(n_items, dtype=bool)
    idx = items["item_idx"].to_numpy(np.int64)
    if "start_ts" in items.columns:
        ts = pd.to_datetime(items["start_ts"], utc=True)
        known = ts.notna().to_numpy(bool)
        before = (ts < _to_utc(ref_ts)).fillna(False).to_numpy(bool)
    else:
        known = np.zeros(len(items), dtype=bool)
        before = known
    if "aired_before_cutoff" in items.columns:
        fallback = items["aired_before_cutoff"].fillna(False).to_numpy(bool)
    else:
        fallback = np.ones(len(items), dtype=bool)
    out[idx] = np.where(known, before, fallback)
    return out


@dataclass
class FeatureContext:
    """Item-side arrays used by :func:`build_features`, all aligned to item_idx."""

    n_items: int
    item_stats: dict[str, np.ndarray]  # ITEM_STAT_COLS -> float32 [n_items]
    age_days: np.ndarray  # float32 [n_items], NaN if start unknown
    cat: dict[str, np.ndarray]  # feature name -> int32 [n_items]
    ordinal: dict[str, np.ndarray]  # feature name -> float32 [n_items]
    genre: sp.csr_matrix  # row-normalized multi-hot
    studio: sp.csr_matrix  # row-normalized multi-hot
    content: sp.csr_matrix | np.ndarray  # row-normalized content vectors
    franchise: FranchiseIndex | None

    @classmethod
    def build(cls, items: pd.DataFrame, item_stats: pd.DataFrame, features, franchises, ref_ts: Any) -> FeatureContext:
        n_items = int(np.asarray(features.genre_idx).shape[0])
        stats = item_stats.set_index("item_idx").reindex(np.arange(n_items))
        stat_arrays = {
            c: stats[c].to_numpy(dtype=np.float32, na_value=np.nan) for c in ITEM_STAT_COLS if c in stats.columns
        }

        age = np.full(n_items, np.nan, dtype=np.float32)
        if "start_ts" in items.columns:
            ts = pd.to_datetime(items["start_ts"], utc=True)
            days = (_to_utc(ref_ts) - ts).dt.total_seconds().to_numpy(dtype=np.float64, na_value=np.nan) / 86400.0
            age[items["item_idx"].to_numpy(np.int64)] = days.astype(np.float32)

        cat_src = getattr(features, "cat", {}) or {}
        cat = {f"item_{f}": np.asarray(cat_src[f], dtype=np.int32) for f in _CAT_FIELDS if f in cat_src}
        ordinal = {f"item_{f}": np.asarray(cat_src[f], dtype=np.float32) for f in _ORDINAL_CAT_FIELDS if f in cat_src}
        names = list(getattr(features, "numeric_names", []) or [])
        if "log_episodes" in names:
            ordinal["item_log_episodes"] = np.asarray(features.numeric, dtype=np.float32)[
                :, names.index("log_episodes")
            ]

        if isinstance(franchises, FranchiseIndex):
            fidx: FranchiseIndex | None = franchises
        elif franchises is not None and len(franchises):
            fidx = FranchiseIndex.from_frames(franchises, items)
        else:
            fidx = None
        if fidx is not None and items is not None:
            # franchise structure as of ref_ts: entries that started later (or were not yet
            # announced) must not count towards fr_size / fr_order / prequel features
            fidx = fidx.restricted(started_by(items, fidx.n_items, ref_ts))
        return cls(
            n_items=n_items,
            item_stats=stat_arrays,
            age_days=age,
            cat=cat,
            ordinal=ordinal,
            genre=_row_normalize(multi_hot(features.genre_idx)),
            studio=_row_normalize(multi_hot(features.studio_idx)),
            content=content_vectors(features),
            franchise=fidx,
        )


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def _user_stats(h: HistoryArrays, log_pop: np.ndarray | None) -> dict[str, np.ndarray]:
    """Per-user statistics from history only: float32 arrays of length n_users."""
    n = h.n_users
    lengths = h.lengths.astype(np.float64)
    denom = np.maximum(lengths, 1.0)
    scored = h.score > 0
    s = h.score.astype(np.float64)
    n_sc = h.n_scored.astype(np.float64)
    sum1 = np.bincount(h.row[scored], weights=s[scored], minlength=n)
    sum2 = np.bincount(h.row[scored], weights=s[scored] ** 2, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (sum2 - sum1**2 / n_sc) / (n_sc - 1)
    std = np.where(n_sc >= 2, np.sqrt(np.maximum(var, 0.0)), np.nan)

    def rate(status: Status) -> np.ndarray:
        return np.bincount(h.row, weights=(h.status == int(status)).astype(np.float64), minlength=n) / denom

    out = {
        "u_n_entries": lengths,
        "u_n_scored": n_sc,
        "u_mean": h.user_mean.astype(np.float64),
        "u_score_std": std,
        "u_drop_rate": rate(Status.DROPPED),
        "u_ptw_rate": rate(Status.PLAN_TO_WATCH),
        "u_completed_rate": rate(Status.COMPLETED),
        "u_n_positive": np.bincount(h.row, weights=(h.grade >= 1).astype(np.float64), minlength=n),
    }
    if log_pop is not None:
        lp = np.nan_to_num(log_pop[h.item].astype(np.float64), nan=0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["u_mean_log_pop"] = np.where(lengths > 0, np.bincount(h.row, weights=lp, minlength=n) / denom, np.nan)
    empty = lengths == 0
    for k in ("u_drop_rate", "u_ptw_rate", "u_completed_rate"):
        out[k] = np.where(empty, np.nan, out[k])
    return {k: v.astype(np.float32) for k, v in out.items()}


def _franchise_features(
    h: HistoryArrays, fidx: FranchiseIndex, rows: np.ndarray, items: np.ndarray
) -> dict[str, np.ndarray]:
    """Franchise flags for candidate pairs (user ``rows[k]``, item ``items[k]``) from history only."""
    n = len(rows)
    nf = max(fidx.n_franchises, 1)
    fr = fidx.franchise_of[items]
    out = {name: np.full(n, np.nan, dtype=np.float32) for name in FRANCHISE_FEATURES}
    known = fr >= 0

    # per (user, franchise) aggregates over history entries that are not plan-to-watch
    h_fr = fidx.franchise_of[h.item] if len(h.item) else np.zeros(0, dtype=np.int64)
    sel = (h_fr >= 0) & (h.status != int(Status.PLAN_TO_WATCH))
    hk = h.row[sel] * nf + h_fr[sel]
    uk, inv = np.unique(hk, return_inverse=True)
    n_seen = np.bincount(inv, minlength=len(uk)).astype(np.float32)
    max_score = np.zeros(len(uk), dtype=np.float32)
    np.maximum.at(max_score, inv, h.score[sel].astype(np.float32))
    max_grade = np.zeros(len(uk), dtype=np.float32)
    np.maximum.at(max_grade, inv, h.grade[sel].astype(np.float32))

    # look candidate (user, franchise) keys up in the aggregates; index len(uk) is a "not found" sentinel
    ck = rows * nf + np.where(known, fr, 0)
    p = np.searchsorted(uk, ck)
    uk_pad = np.append(uk, -1)
    found = known & (uk_pad[p] == ck)
    p = np.where(found, p, len(uk))
    n_seen, max_score, max_grade = (np.append(a, 0.0).astype(np.float32) for a in (n_seen, max_score, max_grade))
    out["fr_started"] = np.where(known, found, np.nan).astype(np.float32)
    out["fr_n_seen"] = np.where(known, n_seen[p], np.nan).astype(np.float32)
    out["fr_max_score"] = np.where(found & (max_score[p] > 0), max_score[p], np.nan).astype(np.float32)
    out["fr_max_grade"] = np.where(found, max_grade[p], np.nan).astype(np.float32)
    out["fr_order"] = np.where(known, fidx.order[items], np.nan).astype(np.float32)
    sizes = np.append(fidx.sizes, 0)
    out["fr_size"] = np.where(known, sizes[np.where(known, fr, len(fidx.sizes))], np.nan).astype(np.float32)

    n_pre = fidx.n_prequels[items].astype(np.float32)
    comp = h.status == int(Status.COMPLETED)
    completed = _user_item_matrix(h.row[comp], h.item[comp], np.ones(int(comp.sum())), h.n_users, fidx.n_items)
    completed.data[:] = 1.0
    done = fidx.completed_prequels(completed, rows, items).astype(np.float32)
    frac = np.divide(done, n_pre, out=np.ones(n, dtype=np.float32), where=n_pre > 0)
    out["item_n_prequels"] = n_pre
    out["prequels_completed_frac"] = frac
    out["all_prequels_completed"] = (done >= n_pre).astype(np.float32)
    return out


def build_features(
    cands: pd.DataFrame,
    histories: list[UserHistory],
    items: pd.DataFrame,
    item_stats: pd.DataFrame,
    features,
    franchises: pd.DataFrame | FranchiseIndex | None,
    global_mean: float,
    ref_ts: pd.Timestamp,
    *,
    context: FeatureContext | None = None,
    batch_size: int = 1024,
) -> pd.DataFrame:
    """Ranker features, one row per candidate, aligned with ``cands`` (same index and order).

    Columns: per-source score / rank / gap-to-user's-best, ``n_sources``; item stats
    (``item_*`` from ``item_stats``), item age in days at ``ref_ts``, media type /
    source / rating codes (categorical), year and episode buckets; user stats from
    history only (``u_*``); user-item genre / studio affinity and content cosine
    against grade-weighted history profiles; franchise flags (NaN when
    ``franchises`` is None so the column set is stable).

    ``context`` (from :meth:`FeatureContext.build`) can be passed to reuse the
    item-side arrays across calls; then ``items``/``item_stats``/``features``/
    ``franchises``/``ref_ts`` are ignored.
    """
    ctx = context or FeatureContext.build(items, item_stats, features, franchises, ref_ts)
    rows = cands["row"].to_numpy(np.int64)
    it = cands["item_idx"].to_numpy(np.int64)
    n = len(cands)
    out: dict[str, np.ndarray] = {}

    # --- candidate source outputs
    out["n_sources"] = cands["n_sources"].to_numpy(np.float32) if "n_sources" in cands else np.zeros(n, np.float32)
    for s in candidate_sources(cands):
        sc = cands[f"{s}_score"].to_numpy(dtype=np.float32, na_value=np.nan)
        out[f"{s}_score"] = sc
        out[f"{s}_rank"] = cands[f"{s}_rank"].to_numpy(np.float32)
        best = pd.Series(sc).groupby(rows).transform("max").to_numpy(np.float32) if n else sc
        out[f"{s}_gap"] = best - sc

    # --- item-side
    for c, arr in ctx.item_stats.items():
        out[f"item_{c}"] = arr[it]
    out["item_age_days"] = ctx.age_days[it]
    for c, arr in ctx.ordinal.items():
        out[c] = arr[it]

    # --- user-side (history only)
    h = history_arrays(histories, global_mean)
    log_pop = ctx.item_stats.get("log_pop")
    for c, arr in _user_stats(h, log_pop).items():
        out[c] = arr[rows]
    if "item_mean_score" in out:
        out["item_mean_minus_user_mean"] = out["item_mean_score"] - out["u_mean"]
    if "item_log_pop" in out and "u_mean_log_pop" in out:
        out["item_pop_minus_user_pop"] = out["item_log_pop"] - out["u_mean_log_pop"]

    # --- user-item affinities, batched over users (dense [batch, n_items] products)
    weights = _user_item_matrix(h.row, h.item, profile_weights(h), h.n_users, ctx.n_items)
    aff = {name: np.zeros(n, dtype=np.float32) for name in ("genre_affinity", "studio_affinity", "content_cosine")}
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    for u0 in range(0, h.n_users, batch_size):
        u1 = min(u0 + batch_size, h.n_users)
        lo, hi = np.searchsorted(sorted_rows, [u0, u1])
        if lo == hi:
            continue
        sel = order[lo:hi]
        w = weights[u0:u1]
        r_loc, i_loc = rows[sel] - u0, it[sel]
        for name, vec in (
            ("genre_affinity", ctx.genre),
            ("studio_affinity", ctx.studio),
            ("content_cosine", ctx.content),
        ):
            aff[name][sel] = _profile_cosine(w, vec)[r_loc, i_loc]
    out.update(aff)

    # --- franchise flags
    if ctx.franchise is not None:
        out.update(_franchise_features(h, ctx.franchise, rows, it))
    else:
        for name in FRANCHISE_FEATURES:
            out[name] = np.full(n, np.nan, dtype=np.float32)

    # --- categorical codes last (int32)
    for c, arr in ctx.cat.items():
        out[c] = arr[it]

    frame = pd.DataFrame(out, index=cands.index)
    return frame


# ---------------------------------------------------------------------------
# Ranker
# ---------------------------------------------------------------------------
def group_ids(groups: np.ndarray) -> np.ndarray:
    """Group index of every row for consecutive groups of the given sizes."""
    groups = np.asarray(groups, dtype=np.int64)
    return np.repeat(np.arange(len(groups), dtype=np.int64), groups)


def ndcg_by_group(
    scores: np.ndarray, labels: np.ndarray, groups: np.ndarray, k: int = 20, only_positive: bool = True
) -> np.ndarray:
    """NDCG@k per query group with gains ``2**label - 1`` (ideal from the group's own labels).

    Ties in ``scores`` are broken by row order. Groups without a positive label
    are dropped when ``only_positive`` (their NDCG is undefined).
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    gid = group_ids(groups)
    n_g = len(groups)
    if len(gid) != len(scores):
        raise ValueError("sum(groups) must equal the number of rows")
    starts = np.concatenate([[0], np.cumsum(groups)[:-1]]).astype(np.int64)
    gains = 2.0**labels - 1.0
    scores = np.where(np.isnan(scores), -np.inf, scores)

    def dcg(order: np.ndarray) -> np.ndarray:
        pos = np.arange(len(order)) - starts[gid[order]]
        disc = np.where(pos < k, 1.0 / np.log2(pos + 2.0), 0.0)
        return np.bincount(gid[order], weights=gains[order] * disc, minlength=n_g)

    idx = np.arange(len(scores))
    got = dcg(np.lexsort((idx, -scores, gid)))
    ideal = dcg(np.lexsort((idx, -labels, gid)))
    with np.errstate(invalid="ignore", divide="ignore"):
        nd = np.where(ideal > 0, got / ideal, np.nan)
    return nd[ideal > 0] if only_positive else nd


def _positive_group_rows(y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """Rows of the query groups that have a positive label (None = all rows) and the kept group sizes."""
    gid = group_ids(groups)
    has_pos = np.bincount(gid, weights=(y > 0).astype(np.float64), minlength=len(groups)) > 0
    if has_pos.all():
        return None, np.asarray(groups)
    return np.flatnonzero(has_pos[gid]), np.asarray(groups)[has_pos]


def feature_matrix(X: pd.DataFrame, names: Sequence[str], rows: np.ndarray | None = None) -> np.ndarray:
    """``X[names]`` (optionally only ``rows``) as one float32 column-major matrix.

    Built column by column so no intermediate frame is materialised; LightGBM reads
    float32 Fortran-ordered arrays without copying. (Handing it the DataFrame would
    upcast the mixed float32 / int32 columns to a float64 copy: twice the size of the
    data, which matters for tens of millions of candidate rows.)
    """
    n = len(X) if rows is None else len(rows)
    out = np.empty((n, len(names)), dtype=np.float32, order="F")
    for j, c in enumerate(names):
        col = X[c].to_numpy(dtype=np.float32, na_value=np.nan)
        out[:, j] = col if rows is None else col[rows]
    return out


class Ranker:
    """LightGBM lambdarank over candidate features (``label_gain=[0,1,3,7]``, ``eval_at=[20]``).

    ``cfg`` is the ``[ranker]`` config section: ``num_leaves``, ``learning_rate``,
    ``n_estimators``, ``early_stopping_rounds`` and optional ``min_child_samples``,
    ``feature_fraction``, ``bagging_fraction``, ``reg_lambda``, ``seed``, ``n_jobs``.
    Columns in :data:`NON_FEATURE_COLS` (ids, labels) are never used as features.
    """

    def __init__(self, cfg: Mapping[str, Any] | None = None) -> None:
        self.cfg: dict[str, Any] = dict(cfg or {})
        self.feature_names: list[str] = []
        self.categorical: list[str] = []
        self.booster: lgb.Booster | None = None
        self.best_iteration: int | None = None
        self.report: dict[str, Any] = {}

    def _params(self) -> dict[str, Any]:
        c = self.cfg
        return dict(
            objective="lambdarank",
            label_gain=list(LABEL_GAIN),
            n_estimators=int(c.get("n_estimators", 500)),
            learning_rate=float(c.get("learning_rate", 0.05)),
            num_leaves=int(c.get("num_leaves", 63)),
            min_child_samples=int(c.get("min_child_samples", 20)),
            colsample_bytree=float(c.get("feature_fraction", 0.9)),
            subsample=float(c.get("bagging_fraction", 1.0)),
            subsample_freq=1 if float(c.get("bagging_fraction", 1.0)) < 1.0 else 0,
            reg_lambda=float(c.get("reg_lambda", 1.0)),
            random_state=int(c.get("seed", 42)),
            n_jobs=int(c.get("n_jobs", -1)),
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        groups_val: np.ndarray | None = None,
    ) -> Ranker:
        """Fit on rows grouped by query (``groups`` = consecutive group sizes, summing to ``len(X)``).

        Groups without any positive label carry no lambdarank gradient and are dropped.
        With validation data, early stopping on NDCG@20 is used.
        """
        y = np.asarray(y, dtype=np.int32)
        groups = np.asarray(groups, dtype=np.int64)
        self._check(X, y, groups)
        if y.min(initial=0) < 0 or y.max(initial=0) >= len(LABEL_GAIN):
            raise ValueError(f"labels must be in [0, {len(LABEL_GAIN) - 1}]")
        self.feature_names = [c for c in X.columns if c not in NON_FEATURE_COLS]
        self.categorical = [c for c in CATEGORICAL_FEATURES if c in self.feature_names]
        rows, groups = _positive_group_rows(y, groups)
        if len(groups) == 0:
            raise ValueError("no query group has a positive label; cannot train a ranker")
        Xm = feature_matrix(X, self.feature_names, rows)
        y = y if rows is None else y[rows]

        params = self._params()
        model = lgb.LGBMRanker(**params)
        fit_kw: dict[str, Any] = {
            "group": groups,
            "feature_name": list(self.feature_names),
            "categorical_feature": self.categorical or "auto",
        }
        has_val = X_val is not None and y_val is not None and groups_val is not None
        if has_val:
            y_val = np.asarray(y_val, dtype=np.int32)
            groups_val = np.asarray(groups_val, dtype=np.int64)
            self._check(X_val, y_val, groups_val)
            val_rows, groups_val = _positive_group_rows(y_val, groups_val)
            has_val = len(groups_val) > 0
        if has_val:
            Xv = feature_matrix(X_val, self.feature_names, val_rows)
            y_val = y_val if val_rows is None else y_val[val_rows]
            if _LGB_HAS_EVAL_X:
                fit_kw.update(eval_X=(Xv,), eval_y=(y_val,))
            else:  # lightgbm < 4.7
                fit_kw.update(eval_set=[(Xv, y_val)])
            fit_kw.update(
                eval_group=[groups_val],
                eval_at=list(EVAL_AT),
                eval_metric="ndcg",
                callbacks=[lgb.early_stopping(int(self.cfg.get("early_stopping_rounds", 50)), verbose=False)],
            )
        model.fit(Xm, y, **fit_kw)
        self.booster = model.booster_
        best = getattr(model, "best_iteration_", None)
        self.best_iteration = int(best) if best else None
        logger.info(
            "ranker: %d rows, %d groups, %d features, best_iteration=%s",
            len(Xm),
            len(groups),
            len(self.feature_names),
            self.best_iteration,
        )
        return self

    @staticmethod
    def _check(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> None:
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
        if int(np.sum(groups)) != len(X):
            raise ValueError(f"sum(groups)={int(np.sum(groups))} does not match {len(X)} rows")
        if np.any(groups <= 0):
            raise ValueError("group sizes must be positive")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("Ranker is not fitted")
        missing = [c for c in self.feature_names if c not in X.columns]
        if missing:
            raise KeyError(f"missing ranker features: {missing}")
        if len(X) == 0:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(
            self.booster.predict(feature_matrix(X, self.feature_names), num_iteration=self.best_iteration),
            dtype=np.float32,
        )

    def feature_importance(self, kind: str = "gain") -> pd.Series:
        if self.booster is None:
            raise RuntimeError("Ranker is not fitted")
        imp = self.booster.feature_importance(importance_type=kind)
        return pd.Series(imp, index=self.booster.feature_name()).sort_values(ascending=False)

    def save(self, path: str) -> None:
        """Write ``model.txt`` and ``features.json`` into directory ``path``."""
        if self.booster is None:
            raise RuntimeError("Ranker is not fitted")
        d = Path(path)
        d.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(d / "model.txt"), num_iteration=self.best_iteration)
        meta = {
            "feature_version": FEATURE_VERSION,
            "feature_names": self.feature_names,
            "categorical": self.categorical,
            "cfg": self.cfg,
            "report": self.report,
        }
        (d / "features.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> Ranker:
        d = Path(path)
        meta = json.loads((d / "features.json").read_text(encoding="utf-8"))
        if meta.get("feature_version") != FEATURE_VERSION:
            logger.warning(
                "ranker features version %s != current %s; retrain the ranker",
                meta.get("feature_version"),
                FEATURE_VERSION,
            )
        obj = cls(meta.get("cfg", {}))
        obj.feature_names = list(meta["feature_names"])
        obj.categorical = list(meta.get("categorical", []))
        obj.report = meta.get("report", {})
        obj.booster = lgb.Booster(model_file=str(d / "model.txt"))
        obj.best_iteration = None  # the saved model is already truncated to the best iteration
        return obj


# ---------------------------------------------------------------------------
# Training frame and training
# ---------------------------------------------------------------------------
def disallowed_mask(items: pd.DataFrame, n_items: int) -> np.ndarray:
    """Bool [n_items], True for items that may not be recommended at the split's cutoff."""
    ok = np.ones(n_items, dtype=bool)
    idx = items["item_idx"].to_numpy(np.int64)
    for col in ("aired_before_cutoff", "recommendable"):
        if col in items.columns:
            ok[idx] &= items[col].fillna(False).to_numpy(bool)
    return ~ok


def split_ref_ts(meta: Mapping[str, Any]) -> pd.Timestamp:
    """The as-of time for features: the split cutoff, else its creation time."""
    ts = meta.get("cutoff") or meta.get("created_at")
    return _to_utc(ts) if ts else pd.Timestamp.now(tz="UTC")


def labels_for(cands: pd.DataFrame, targets: pd.DataFrame) -> np.ndarray:
    """Target grade of each candidate (0 if the candidate is not a target), aligned with ``cands``."""
    tg = targets[["user_key", "item_idx", "grade"]].drop_duplicates(["user_key", "item_idx"])
    m = cands[["user_key", "item_idx"]].merge(tg, on=["user_key", "item_idx"], how="left", sort=False)
    return m["grade"].fillna(0).to_numpy(np.int32)


def make_training_frame(
    split,
    sources: dict[str, Recommender],
    features,
    franchises: pd.DataFrame | None,
    per_source: int,
    fold: str = "ranker",
    batch_size: int = 1024,
    histories: list[UserHistory] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Candidates + features + labels for one fold's users.

    Returns ``(X, y, groups)``: ``X`` has ``user_key`` and ``item_idx`` columns
    (ignored by :class:`Ranker`) followed by the features; rows are grouped by
    user in the order of ``histories`` (default ``split.histories(fold)``, i.e. by
    ``user_key``); ``y`` is the target grade (0 if not a target); ``groups`` the
    number of candidates per user in row order.
    """
    if histories is None:
        histories = split.histories(fold)
    targets = split.targets(fold)
    n_items = int(split.n_items)
    mask = disallowed_mask(split.items, n_items)
    cands = generate_candidates(histories, sources, per_source, mask=mask, batch_size=batch_size)
    rows = cands["row"].to_numpy(np.int64)
    if len(rows) and np.any(np.diff(rows) < 0):
        raise AssertionError("candidate rows must be sorted by user")
    X = build_features(
        cands,
        histories,
        split.items,
        split.item_stats,
        features,
        franchises,
        global_mean=float(split.meta["global_mean"]),
        ref_ts=split_ref_ts(split.meta),
        batch_size=batch_size,
    )
    X.insert(0, "item_idx", cands["item_idx"].to_numpy())
    X.insert(0, "user_key", cands["user_key"].to_numpy())
    X.index = pd.RangeIndex(len(X))
    y = labels_for(cands, targets)
    _, groups = np.unique(rows, return_counts=True)
    logger.info("training frame (%s): %d users, %d rows, %d positives", fold, len(groups), len(X), int((y > 0).sum()))
    return X, y, groups.astype(np.int64)


def _settings(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], int, int, float]:
    """(ranker section, per_source, seed, val_frac) from a full Config or a bare [ranker] dict."""
    if "ranker" in cfg and isinstance(cfg["ranker"], Mapping):
        rcfg = dict(cfg["ranker"])
        per_source = int(cfg.get("candidates", {}).get("per_source", rcfg.get("candidates_per_user", 300)))
        seed = int(rcfg.get("seed", cfg.get("split", {}).get("seed", 42)))
    else:
        rcfg = dict(cfg)
        per_source = int(rcfg.get("per_source", rcfg.get("candidates_per_user", 300)))
        seed = int(rcfg.get("seed", 42))
    rcfg.setdefault("seed", seed)
    return rcfg, per_source, seed, float(rcfg.get("val_frac", 0.2))


_VAL_SALT = 7919  # decorrelates the validation hash from the split's fold hash (same seed)


def _val_hash(user_keys: np.ndarray, seed: int) -> np.ndarray:
    return hash_unit(np.asarray(user_keys, dtype=np.int64), int(seed) + _VAL_SALT)


def validation_users(user_keys: np.ndarray | Sequence[int], cfg: Mapping[str, Any]) -> np.ndarray:
    """Bool mask: which ranker-fold users are held out for validation (``[ranker] val_frac``).

    Deterministic in ``user_key`` and the ranker seed. These users drive the
    two-tower's early stopping and the ranker's early stopping; the ranker trains
    only on the others, so no label it learns from selected a source checkpoint.
    """
    _, _, seed, val_frac = _settings(cfg)
    return _val_hash(np.asarray(user_keys, dtype=np.int64), seed) < val_frac


def source_baselines(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, k: int = 20) -> dict[str, float]:
    """Mean NDCG@k of ordering each group by each single source's rank (lower rank first)."""
    out = {}
    for c in X.columns:
        if c.endswith("_rank") and c not in NON_FEATURE_COLS:
            nd = ndcg_by_group(-X[c].to_numpy(np.float64), y, groups, k)
            out[c[: -len("_rank")]] = float(np.mean(nd)) if len(nd) else float("nan")
    return out


def train_ranker(
    split, sources: dict[str, Recommender], features, franchises: pd.DataFrame | None, cfg: Mapping[str, Any]
) -> Ranker:
    """Train on the ranker fold with a seeded 80/20 user split for early stopping.

    The validation users are :func:`validation_users` (a hash of ``user_key``), the
    same users the two-tower uses for its own early stopping, so the ranker never
    trains on labels that selected a candidate source's checkpoint.

    ``cfg`` is the full Config (uses ``[ranker]`` and ``[candidates].per_source``)
    or a bare ranker dict. ``ranker.report`` records validation NDCG@20 of the
    ranker and of each single source ordering (the ship rule: the ranker must win).
    """
    rcfg, per_source, seed, val_frac = _settings(cfg)
    # validation users go last, so train / validation rows are contiguous slices (views, no copies)
    histories = split.histories("ranker")
    keys = np.fromiter((h.user_key for h in histories), dtype=np.int64, count=len(histories))
    u = _val_hash(keys, seed)
    held = u < val_frac
    if len(histories) >= 2 and not held.any():
        held[np.argmin(u)] = True  # tiny folds: still hold one user out
    elif len(histories) >= 2 and held.all():
        held[np.argmax(u)] = False
    order = np.concatenate([np.flatnonzero(~held), np.flatnonzero(held)])
    val_keys = keys[held]
    X, y, groups = make_training_frame(
        split, sources, features, franchises, per_source, fold="ranker", histories=[histories[i] for i in order]
    )
    del histories
    if len(groups) == 0:
        raise ValueError("ranker fold produced no candidates")
    starts = np.concatenate([[0], np.cumsum(groups)[:-1]]).astype(np.int64)
    is_val = np.isin(X["user_key"].to_numpy(np.int64)[starts], val_keys)
    if np.any(np.diff(is_val.astype(np.int8)) < 0):
        raise AssertionError("validation groups must follow the training groups")
    ranker = Ranker(rcfg)
    if is_val.any() and not is_val.all():  # >= 1 group on each side (a single group always trains)
        n_tr = int(groups[~is_val].sum())
        X_tr, X_v = X.iloc[:n_tr], X.iloc[n_tr:]
        ranker.fit(X_tr, y[:n_tr], groups[~is_val], X_v, y[n_tr:], groups[is_val])
        Xv, yv, gv = X_v, y[n_tr:], groups[is_val]
    else:
        is_val[:] = False
        ranker.fit(X, y, groups)
        Xv, yv, gv = X, y, groups
    nd = ndcg_by_group(ranker.predict(Xv), yv, gv, EVAL_AT[0])
    baselines = source_baselines(Xv, yv, gv, EVAL_AT[0])
    ranker.report = {
        "val_users": int(is_val.sum()),
        "train_users": int((~is_val).sum()),
        f"val_ndcg@{EVAL_AT[0]}": float(np.mean(nd)) if len(nd) else float("nan"),
        f"val_ndcg@{EVAL_AT[0]}_by_source": baselines,
        "best_iteration": ranker.best_iteration,
        "per_source": per_source,
    }
    best_src = max(baselines.values(), default=float("nan"))
    logger.info(
        "ranker val NDCG@%d=%.4f, best single source=%.4f",
        EVAL_AT[0],
        ranker.report[f"val_ndcg@{EVAL_AT[0]}"],
        best_src,
    )
    return ranker


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class RankedPipeline:
    """Recommender wrapper: candidates -> features -> ranker score (non-candidates ``-inf``).

    Sources and the ranker must already be trained; :meth:`fit` is a no-op.
    ``mask`` (bool [n_items], True = not allowed) is applied during candidate
    generation so candidate slots are not wasted on items that are filtered later.
    """

    def __init__(
        self,
        sources: dict[str, Recommender],
        ranker: Ranker,
        features,
        items: pd.DataFrame,
        item_stats: pd.DataFrame,
        franchises: pd.DataFrame | FranchiseIndex | None,
        global_mean: float,
        ref_ts: Any,
        per_source: int,
        mask: np.ndarray | None = None,
        name: str = "ranked",
        batch_size: int = 1024,
    ) -> None:
        self.sources = dict(sources)
        self.ranker = ranker
        self.name = name
        self.per_source = int(per_source)
        self.global_mean = float(global_mean)
        self.ref_ts = _to_utc(ref_ts)
        self.mask = None if mask is None else np.asarray(mask, dtype=bool)
        self.batch_size = int(batch_size)
        self.context = FeatureContext.build(items, item_stats, features, franchises, self.ref_ts)

    @classmethod
    def from_split(
        cls,
        split,
        sources: dict[str, Recommender],
        ranker: Ranker,
        features,
        franchises: pd.DataFrame | None,
        per_source: int,
        name: str = "ranked",
    ) -> RankedPipeline:
        """Pipeline as of the split's cutoff, masking unaired / non-recommendable items."""
        return cls(
            sources,
            ranker,
            features,
            split.items,
            split.item_stats,
            franchises,
            global_mean=float(split.meta["global_mean"]),
            ref_ts=split_ref_ts(split.meta),
            per_source=per_source,
            mask=disallowed_mask(split.items, int(split.n_items)),
            name=name,
        )

    @property
    def n_items(self) -> int:
        return self.context.n_items

    def fit(self, data: TrainData) -> RankedPipeline:
        return self

    def rank(self, histories: list[UserHistory]) -> pd.DataFrame:
        """Candidate frame with an added ``score`` column, best first within each user."""
        cands = generate_candidates(
            histories, self.sources, self.per_source, mask=self.mask, batch_size=self.batch_size
        )
        X = build_features(
            cands,
            histories,
            None,
            None,
            None,
            None,
            self.global_mean,
            self.ref_ts,
            context=self.context,
            batch_size=self.batch_size,
        )
        cands = cands.assign(score=self.ranker.predict(X))
        return cands.sort_values(["row", "score"], ascending=[True, False], kind="stable").reset_index(drop=True)

    def score(self, histories: list[UserHistory]) -> np.ndarray:
        out = np.full((len(histories), self.n_items), -np.inf, dtype=np.float32)
        ranked = self.rank(histories)
        out[ranked["row"].to_numpy(np.int64), ranked["item_idx"].to_numpy(np.int64)] = ranked["score"].to_numpy()
        return out

    def save(self, path: str) -> None:
        """Save the ranker plus pipeline settings; sources are saved by their own owners."""
        self.ranker.save(path)
        meta = {
            "name": self.name,
            "per_source": self.per_source,
            "global_mean": self.global_mean,
            "ref_ts": self.ref_ts.isoformat(),
            "sources": list(self.sources),
        }
        (Path(path) / "pipeline.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(
        cls,
        path: str,
        *,
        sources: dict[str, Recommender] | None = None,
        features=None,
        items: pd.DataFrame | None = None,
        item_stats: pd.DataFrame | None = None,
        franchises: pd.DataFrame | None = None,
        mask: np.ndarray | None = None,
    ) -> RankedPipeline:
        """Rebuild from :meth:`save` output; the trained sources and item tables must be supplied."""
        if sources is None or features is None or items is None or item_stats is None:
            raise ValueError("RankedPipeline.load needs sources, features, items and item_stats")
        meta = json.loads((Path(path) / "pipeline.json").read_text(encoding="utf-8"))
        missing = [s for s in meta["sources"] if s not in sources]
        if missing:
            raise KeyError(f"RankedPipeline.load: missing sources {missing}")
        return cls(
            {s: sources[s] for s in meta["sources"]},
            Ranker.load(path),
            features,
            items,
            item_stats,
            franchises,
            meta["global_mean"],
            meta["ref_ts"],
            meta["per_source"],
            mask=mask,
            name=meta["name"],
        )
