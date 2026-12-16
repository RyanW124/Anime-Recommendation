"""Full-catalogue top-k ranking metrics (pure NumPy, vectorised over users).

Conventions
-----------
* ``topk`` is an int matrix ``[n_users, K]`` of ``item_idx`` ordered best-first, as
  returned by :func:`topk_from_scores`. Entries ``< 0`` are padding (no item) and are
  ignored everywhere: they never count as hits, towards coverage or popularity.
* Per-user metrics are returned as float64 arrays of length ``n_users``. Users with
  no relevant items get ``NaN`` so callers can average with ``np.nanmean``.
* ``recall@k = hits / min(k, |relevant|)`` (the "normalised" recall that reaches 1.0
  when the list is perfect even if a user has more than ``k`` relevant items).
* ``ndcg@k`` uses whatever gains it is given; for graded labels the caller passes
  ``2**grade - 1`` (see :func:`gains_from_grades`).

The public dict/list-based functions are convenient for small inputs and tests. The
array-based helpers (:func:`rank_of_relevant`, :func:`recall_from_ranks`,
:func:`ndcg_from_ranks`) are what the evaluation harness uses on large batches.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "topk_from_scores",
    "recall_at_k",
    "ndcg_at_k",
    "coverage_at_k",
    "mean_popularity_at_k",
    "gains_from_grades",
    "relevant_pairs",
    "rank_of_relevant",
    "recall_from_ranks",
    "ndcg_from_ranks",
    "idcg_at_k",
]


# ---------------------------------------------------------------------------
# Top-k selection
# ---------------------------------------------------------------------------
def topk_from_scores(scores: np.ndarray, k: int, fill_value: int | None = None) -> np.ndarray:
    """Indices of the ``k`` highest scores per row, best first.

    Parameters
    ----------
    scores:
        ``[n_users, n_items]`` scores. ``NaN`` is treated as ``-inf``.
    k:
        Number of items to return; clipped to ``n_items``.
    fill_value:
        If ``None`` (default) the result always holds valid item indices, so a row
        with fewer than ``k`` finite scores is padded with (arbitrary) ``-inf``
        items. If an int (typically ``-1``), those padding
        positions are replaced by ``fill_value`` instead, so a ``-inf`` item is never
        returned at all.

    Returns
    -------
    ``int64`` array ``[n_users, min(k, n_items)]``. Within the selected items, ties
    are ordered by ascending ``item_idx`` (which tied items make the cut at the k-th
    boundary is unspecified).
    """
    scores = np.asarray(scores)
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2-D, got shape {scores.shape}")
    n_users, n_items = scores.shape
    k = int(min(k, n_items))
    if k <= 0 or n_users == 0:
        return np.empty((n_users, max(k, 0)), dtype=np.int64)

    neg = -scores.astype(np.float32, copy=False)
    if np.isnan(neg).any():
        neg = np.where(np.isnan(neg), np.inf, neg)
    if k < n_items:
        part = np.argpartition(neg, kth=k - 1, axis=1)[:, :k]
    else:
        part = np.broadcast_to(np.arange(n_items), (n_users, n_items))
    part_scores = np.take_along_axis(neg, part, axis=1)
    # sort by (score desc, item_idx asc): lexsort's last key is the primary key
    order = np.lexsort((part, part_scores), axis=1)
    top = np.take_along_axis(part, order, axis=1).astype(np.int64, copy=False)
    if fill_value is not None:
        top_scores = np.take_along_axis(part_scores, order, axis=1)
        top = np.where(np.isfinite(top_scores), top, np.int64(fill_value))
    return top


# ---------------------------------------------------------------------------
# Array-based core (used by the harness)
# ---------------------------------------------------------------------------
def gains_from_grades(grades: np.ndarray) -> np.ndarray:
    """Exponential gains ``2**grade - 1`` for graded relevance (grade 0..3)."""
    return np.power(2.0, np.asarray(grades, dtype=np.float64)) - 1.0


def relevant_pairs(relevant: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Flatten a per-user list of relevant item arrays into deduplicated (row, item) pairs."""
    lens = np.fromiter((len(r) for r in relevant), dtype=np.int64, count=len(relevant))
    rows = np.repeat(np.arange(len(relevant), dtype=np.int64), lens)
    items = (
        np.concatenate([np.asarray(r, dtype=np.int64).ravel() for r in relevant])
        if lens.sum()
        else np.empty(0, dtype=np.int64)
    )
    if len(items):
        pairs = np.unique(np.stack([rows, items], axis=1), axis=0)
        rows, items = pairs[:, 0], pairs[:, 1]
    return rows, items


def rank_of_relevant(topk: np.ndarray, rel_rows: np.ndarray, rel_items: np.ndarray) -> np.ndarray:
    """0-based position of each relevant ``(row, item)`` pair in ``topk``, ``-1`` if absent.

    If an item occurs more than once in a row of ``topk`` (possible when ``topk``
    holds franchise ids rather than items) its first position is used. Negative
    entries of ``topk`` are padding and never match.
    """
    topk = np.asarray(topk, dtype=np.int64)
    rel_rows = np.asarray(rel_rows, dtype=np.int64)
    rel_items = np.asarray(rel_items, dtype=np.int64)
    if len(rel_rows) == 0:
        return np.empty(0, dtype=np.int64)
    n_users, k = topk.shape
    if k == 0:
        return np.full(len(rel_rows), -1, dtype=np.int64)
    n_key = int(max(topk.max(initial=-1), rel_items.max(initial=-1))) + 1
    valid = topk >= 0
    rows = np.broadcast_to(np.arange(n_users, dtype=np.int64)[:, None], topk.shape)[valid]
    pos = np.broadcast_to(np.arange(k, dtype=np.int64)[None, :], topk.shape)[valid]
    keys = rows * n_key + topk[valid]
    order = np.lexsort((pos, keys))
    keys_s, pos_s = keys[order], pos[order]
    first = np.ones(len(keys_s), dtype=bool)
    first[1:] = keys_s[1:] != keys_s[:-1]
    keys_u, pos_u = keys_s[first], pos_s[first]

    query = rel_rows * n_key + rel_items
    out = np.full(len(query), -1, dtype=np.int64)
    if len(keys_u) == 0:
        return out
    idx = np.searchsorted(keys_u, query)
    idx_c = np.minimum(idx, len(keys_u) - 1)
    found = (idx < len(keys_u)) & (keys_u[idx_c] == query) & (rel_items >= 0)
    out[found] = pos_u[idx_c[found]]
    return out


def recall_from_ranks(ranks: np.ndarray, rel_rows: np.ndarray, n_users: int, k: int) -> np.ndarray:
    """Per-user recall@k from :func:`rank_of_relevant` output (pairs must be unique)."""
    rel_rows = np.asarray(rel_rows, dtype=np.int64)
    n_rel = np.bincount(rel_rows, minlength=n_users).astype(np.float64)
    hit = (ranks >= 0) & (ranks < k)
    hits = np.bincount(rel_rows, weights=hit.astype(np.float64), minlength=n_users)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = hits / np.minimum(float(k), n_rel)
    rec[n_rel == 0] = np.nan
    return rec


def idcg_at_k(rel_rows: np.ndarray, gains: np.ndarray, n_users: int, k: int) -> np.ndarray:
    """Ideal DCG@k per user: the user's ``k`` largest gains at the top positions."""
    rel_rows = np.asarray(rel_rows, dtype=np.int64)
    gains = np.asarray(gains, dtype=np.float64)
    if len(rel_rows) == 0:
        return np.zeros(n_users)
    order = np.lexsort((-gains, rel_rows))
    r, g = rel_rows[order], gains[order]
    starts = np.searchsorted(r, np.arange(n_users))
    pos = np.arange(len(r)) - starts[r]
    keep = pos < k
    disc = 1.0 / np.log2(pos[keep] + 2.0)
    return np.bincount(r[keep], weights=g[keep] * disc, minlength=n_users)


def ndcg_from_ranks(
    ranks: np.ndarray, rel_rows: np.ndarray, gains: np.ndarray, n_users: int, k: int, idcg: np.ndarray | None = None
) -> np.ndarray:
    """Per-user NDCG@k from :func:`rank_of_relevant` output and per-pair gains.

    Users with no relevant pair or zero ideal DCG get ``NaN``.
    """
    rel_rows = np.asarray(rel_rows, dtype=np.int64)
    gains = np.asarray(gains, dtype=np.float64)
    hit = (ranks >= 0) & (ranks < k)
    disc = np.zeros(len(ranks))
    disc[hit] = 1.0 / np.log2(ranks[hit] + 2.0)
    dcg = np.bincount(rel_rows, weights=gains * disc, minlength=n_users)
    if idcg is None:
        idcg = idcg_at_k(rel_rows, gains, n_users, k)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = dcg / idcg
    out[~(idcg > 0)] = np.nan
    return out


# ---------------------------------------------------------------------------
# Public convenience API
# ---------------------------------------------------------------------------
def recall_at_k(topk: np.ndarray, relevant: list[np.ndarray], k: int) -> np.ndarray:
    """Per-user recall@k: ``hits / min(k, |relevant|)``; ``NaN`` for users with no relevant items."""
    topk = np.asarray(topk)
    if len(relevant) != topk.shape[0]:
        raise ValueError("relevant must have one entry per row of topk")
    rows, items = relevant_pairs(relevant)
    ranks = rank_of_relevant(topk[:, :k], rows, items)
    return recall_from_ranks(ranks, rows, topk.shape[0], k)


def ndcg_at_k(topk: np.ndarray, gains: list[dict[int, float]], k: int) -> np.ndarray:
    """Per-user NDCG@k with arbitrary per-item gains.

    ``gains[u]`` maps ``item_idx -> gain`` for user ``u``; for graded MAL labels use
    ``2**grade - 1`` (:func:`gains_from_grades`). Items absent from the dict have gain 0.
    Users with an empty dict (or only zero gains) get ``NaN``.
    """
    topk = np.asarray(topk)
    if len(gains) != topk.shape[0]:
        raise ValueError("gains must have one entry per row of topk")
    lens = np.fromiter((len(g) for g in gains), dtype=np.int64, count=len(gains))
    rows = np.repeat(np.arange(len(gains), dtype=np.int64), lens)
    items = np.fromiter((i for g in gains for i in g.keys()), dtype=np.int64, count=int(lens.sum()))
    vals = np.fromiter((v for g in gains for v in g.values()), dtype=np.float64, count=int(lens.sum()))
    ranks = rank_of_relevant(topk[:, :k], rows, items)
    return ndcg_from_ranks(ranks, rows, vals, topk.shape[0], k)


def coverage_at_k(topk: np.ndarray, n_items: int, k: int) -> float:
    """Fraction of the ``n_items`` catalogue that appears in at least one user's top-k."""
    if n_items <= 0:
        return float("nan")
    top = np.asarray(topk)[:, :k]
    top = top[top >= 0]
    return float(len(np.unique(top)) / n_items)


def mean_popularity_at_k(topk: np.ndarray, log_pop: np.ndarray, k: int) -> float:
    """Mean ``log_pop`` of all recommended items in the top-k lists (padding ignored)."""
    top = np.asarray(topk)[:, :k]
    top = top[top >= 0]
    if top.size == 0:
        return float("nan")
    return float(np.asarray(log_pop, dtype=np.float64)[top].mean())
