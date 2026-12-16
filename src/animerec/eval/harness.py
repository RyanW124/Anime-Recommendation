"""Offline evaluation harness: full-catalogue top-k metrics for any ``Recommender``.

For each evaluated user the model's scores are masked (``-inf``) on

* items already in the user's history,
* items that had not aired before the cutoff (``items.aired_before_cutoff``),
* non-recommendable media (``items.recommendable``),
* items outside ``item_subset`` when given (cold-start evaluation),

then the top ``max(ks)`` items are compared with the fold's targets. Users without any
target left after filtering are skipped. Metrics are computed batch by batch so memory
stays bounded by ``batch_size x n_items`` scores.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from animerec.eval.metrics import (
    gains_from_grades,
    idcg_at_k,
    ndcg_from_ranks,
    rank_of_relevant,
    recall_from_ranks,
    topk_from_scores,
)
from animerec.models.base import Recommender, UserHistory

if TYPE_CHECKING:  # pragma: no cover
    from animerec.data.splits import Split

log = logging.getLogger(__name__)


def score_in_batches(
    model: Recommender, histories: Sequence[UserHistory], batch_size: int
) -> Iterator[tuple[slice, np.ndarray]]:
    """Yield ``(slice into histories, float32 scores [batch, n_items])`` batch by batch."""
    batch_size = max(1, int(batch_size))
    for start in range(0, len(histories), batch_size):
        sl = slice(start, min(len(histories), start + batch_size))
        scores = model.score(list(histories[sl]))
        yield sl, np.asarray(scores, dtype=np.float32)


def _item_flag(items: pd.DataFrame, col: str, n_items: int, default: bool = True) -> np.ndarray:
    out = np.full(n_items, default, dtype=bool)
    if col in items.columns:
        out[items["item_idx"].to_numpy()] = items[col].fillna(False).to_numpy(dtype=bool)
    return out


def _writable_copy(scores: np.ndarray) -> np.ndarray:
    """A float32 array we may modify without touching model internals."""
    if scores.dtype == np.float32 and scores.flags.writeable and scores.flags.owndata and scores.flags.c_contiguous:
        return scores
    return np.array(scores, dtype=np.float32, order="C", copy=True)


def _franchise_ids(franchise_of: np.ndarray, n_items: int) -> np.ndarray:
    """item_idx -> non-negative franchise id; items with a negative id become singletons."""
    fr = np.asarray(franchise_of, dtype=np.int64).copy()
    if len(fr) != n_items:
        raise ValueError(f"franchise_of has length {len(fr)}, expected n_items={n_items}")
    missing = fr < 0
    if missing.any():
        fr[missing] = fr.max(initial=-1) + 1 + np.flatnonzero(missing)
    return fr


def evaluate(
    model: Recommender,
    split: Split,
    fold: str = "test",
    ks: Sequence[int] = (20, 100, 300),
    item_subset: np.ndarray | None = None,
    batch_size: int = 1024,
    franchise_of: np.ndarray | None = None,
    niche_buckets: int = 3,
) -> dict:
    """Evaluate ``model`` on a split fold with full-catalogue ranking metrics.

    Returns a dict with ``model``, ``fold``, ``n_users``, ``n_targets``, ``n_items_eval`` and for
    every ``k``: ``recall@k``, ``ndcg@k`` (gains ``2**grade - 1``), ``coverage@k`` (share of the
    evaluable catalogue recommended to anyone), ``pop@k`` (mean train ``log_pop`` of recommended
    items), ``recall@k_by_niche`` / ``ndcg@k_by_niche`` (lists over user buckets of mean history
    ``log_pop``, bucket 0 = most niche) and, with ``franchise_of``, ``franchise_recall@k``
    (each target franchise counts once; hit if any of its entries is recommended).
    ``niche_edges`` holds the bucket boundaries.
    """
    t0 = time.perf_counter()
    ks = sorted({int(k) for k in ks})
    kmax = max(ks)
    n_items = int(split.n_items)
    items = split.items

    # ---- which items can be recommended / count as targets ----
    allowed = _item_flag(items, "aired_before_cutoff", n_items) & _item_flag(items, "recommendable", n_items)
    if item_subset is not None:
        subset = np.zeros(n_items, dtype=bool)
        subset[np.asarray(item_subset, dtype=np.int64)] = True
        allowed &= subset
    n_allowed = int(allowed.sum())
    log_pop = np.zeros(n_items)
    if "log_pop" in split.item_stats.columns:
        log_pop[split.item_stats["item_idx"].to_numpy()] = split.item_stats["log_pop"].to_numpy(dtype=np.float64)

    # ---- targets mapped to history rows ----
    histories = split.histories(fold)
    targets = split.targets(fold)
    user_keys = np.fromiter((h.user_key for h in histories), dtype=np.int64, count=len(histories))
    t_items = targets["item_idx"].to_numpy(dtype=np.int64)
    t_rows = pd.Index(user_keys).get_indexer(targets["user_key"].to_numpy(dtype=np.int64))
    t_grade = targets["grade"].to_numpy(dtype=np.float64) if "grade" in targets.columns else np.ones(len(targets))
    keep = (t_rows >= 0) & (t_items >= 0) & (t_items < n_items)
    keep[keep] &= allowed[t_items[keep]]
    t_rows, t_items, t_grade = t_rows[keep], t_items[keep], t_grade[keep]
    # dedupe (row, item), keeping the highest grade
    if len(t_rows):
        order = np.lexsort((-t_grade, t_items, t_rows))
        t_rows, t_items, t_grade = t_rows[order], t_items[order], t_grade[order]
        first = np.ones(len(t_rows), dtype=bool)
        first[1:] = (t_rows[1:] != t_rows[:-1]) | (t_items[1:] != t_items[:-1])
        t_rows, t_items, t_grade = t_rows[first], t_items[first], t_grade[first]

    # ---- keep only users with targets; re-index rows densely ----
    eval_rows = np.unique(t_rows)
    n_users = len(eval_rows)
    result: dict = {
        "model": getattr(model, "name", type(model).__name__),
        "fold": fold,
        "n_users": n_users,
        "n_targets": int(len(t_rows)),
        "n_items_eval": n_allowed,
        "ks": ks,
    }
    if n_users == 0:
        log.warning("evaluate(%s): no users with targets in fold %r", result["model"], fold)
        for k in ks:
            result.update(
                {
                    f"recall@{k}": np.nan,
                    f"ndcg@{k}": np.nan,
                    f"coverage@{k}": np.nan,
                    f"pop@{k}": np.nan,
                    f"recall@{k}_by_niche": [],
                    f"ndcg@{k}_by_niche": [],
                }
            )
            if franchise_of is not None:
                result[f"franchise_recall@{k}"] = np.nan
        result["niche_edges"] = []
        return result
    dense = np.searchsorted(eval_rows, t_rows)  # target -> eval user position
    eval_hist = [histories[i] for i in eval_rows]
    gains = gains_from_grades(t_grade)
    starts = np.searchsorted(dense, np.arange(n_users + 1))  # targets are sorted by user

    fr = _franchise_ids(franchise_of, n_items) if franchise_of is not None else None

    recall = {k: np.empty(n_users) for k in ks}
    ndcg = {k: np.empty(n_users) for k in ks}
    fr_recall = {k: np.empty(n_users) for k in ks} if fr is not None else None
    covered = {k: np.zeros(n_items, dtype=bool) for k in ks}
    pop_sum = dict.fromkeys(ks, 0.0)
    pop_cnt = dict.fromkeys(ks, 0)
    user_pop = np.empty(n_users)

    for sl, scores in score_in_batches(model, eval_hist, batch_size):
        scores = _writable_copy(scores)
        if scores.shape != (sl.stop - sl.start, n_items):
            raise ValueError(
                f"{result['model']}.score returned shape {scores.shape}, expected {(sl.stop - sl.start, n_items)}"
            )
        m = scores.shape[0]
        batch_hist = eval_hist[sl]
        lens = np.fromiter((len(h) for h in batch_hist), dtype=np.int64, count=m)
        h_rows = np.repeat(np.arange(m), lens)
        h_items = (
            np.concatenate([h.item_idx for h in batch_hist]).astype(np.int64)
            if lens.sum()
            else np.empty(0, dtype=np.int64)
        )
        valid_h = (h_items >= 0) & (h_items < n_items)
        h_rows, h_items = h_rows[valid_h], h_items[valid_h]

        # niche signal: mean train log-popularity of the user's history
        cnt = np.bincount(h_rows, minlength=m)
        with np.errstate(invalid="ignore", divide="ignore"):
            user_pop[sl] = np.bincount(h_rows, weights=log_pop[h_items], minlength=m) / cnt

        scores[:, ~allowed] = -np.inf
        scores[h_rows, h_items] = -np.inf
        top = topk_from_scores(scores, kmax, fill_value=-1)
        del scores

        b0, b1 = starts[sl.start], starts[sl.stop]
        r_rows = dense[b0:b1] - sl.start
        r_items, r_gains = t_items[b0:b1], gains[b0:b1]
        ranks = rank_of_relevant(top, r_rows, r_items)
        if fr is not None:
            top_fr = np.where(top >= 0, fr[np.maximum(top, 0)], -1)
            fpairs = np.unique(np.stack([r_rows, fr[r_items]], axis=1), axis=0)
            f_ranks = rank_of_relevant(top_fr, fpairs[:, 0], fpairs[:, 1])
        for k in ks:
            recall[k][sl] = recall_from_ranks(ranks, r_rows, m, k)
            ndcg[k][sl] = ndcg_from_ranks(ranks, r_rows, r_gains, m, k, idcg=idcg_at_k(r_rows, r_gains, m, k))
            if fr is not None:
                fr_recall[k][sl] = recall_from_ranks(f_ranks, fpairs[:, 0], m, k)
            tk = top[:, :k]
            tk = tk[tk >= 0]
            covered[k][tk] = True
            pop_sum[k] += float(log_pop[tk].sum())
            pop_cnt[k] += int(tk.size)

    # ---- niche buckets over evaluated users (bucket 0 = lowest mean popularity) ----
    nb = max(1, int(niche_buckets))
    finite = np.isfinite(user_pop)
    edges = np.quantile(user_pop[finite], np.linspace(0, 1, nb + 1)[1:-1]) if finite.any() else np.zeros(nb - 1)
    bucket = np.searchsorted(edges, np.where(finite, user_pop, -np.inf), side="right")

    def by_bucket(v: np.ndarray) -> list[float]:
        return [float(np.nanmean(v[bucket == b])) if np.any(bucket == b) else float("nan") for b in range(nb)]

    for k in ks:
        result[f"recall@{k}"] = float(np.nanmean(recall[k]))
        result[f"ndcg@{k}"] = float(np.nanmean(ndcg[k]))
        result[f"coverage@{k}"] = float(covered[k].sum() / n_allowed) if n_allowed else float("nan")
        result[f"pop@{k}"] = pop_sum[k] / pop_cnt[k] if pop_cnt[k] else float("nan")
        result[f"recall@{k}_by_niche"] = by_bucket(recall[k])
        result[f"ndcg@{k}_by_niche"] = by_bucket(ndcg[k])
        if fr_recall is not None:
            result[f"franchise_recall@{k}"] = float(np.nanmean(fr_recall[k]))
    result["niche_edges"] = [float(e) for e in edges]
    result["niche_sizes"] = [int(np.sum(bucket == b)) for b in range(nb)]
    log.info(
        "evaluate(%s, %s): %d users in %.1fs, %s",
        result["model"],
        fold,
        n_users,
        time.perf_counter() - t0,
        ", ".join(f"recall@{k}={result[f'recall@{k}']:.4f}" for k in ks),
    )
    return result


def compare(models: list[Recommender], split: Split, **kw) -> pd.DataFrame:
    """Evaluate several models with the same settings; one row per model (indexed by name).

    List-valued entries (per-niche metrics) are expanded into ``<metric>_niche<b>`` columns.
    """
    rows = []
    for model in models:
        res = evaluate(model, split, **kw)
        flat: dict = {}
        for key, val in res.items():
            if key in ("ks", "niche_edges", "niche_sizes"):
                continue
            if isinstance(val, list):
                base = key.removesuffix("_by_niche")
                for b, v in enumerate(val):
                    flat[f"{base}_niche{b}"] = v
            else:
                flat[key] = val
        rows.append(flat)
    return pd.DataFrame(rows).set_index("model")
