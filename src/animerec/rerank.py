"""Rule-based re-ranking: the last stage before a list is shown to a user.

Input is a best-first list of scored candidates (``item_idx``, ``score`` and any
source columns). The rules, applied in this order:

1. **On-list items.** Items already on the user's list are removed. Plan-to-watch
   items are not recommended back; they go to a separate "from your PTW" shelf,
   ordered by score.
2. **Content filters.** Non-recommendable media (music, PV, CM, unknown) are always
   removed; NSFW titles (rating ``rx`` or ``nsfw == "black"``), not-yet-aired titles
   and *minor entries* are removed when the config says so. Minor entries are recaps
   (an ``is_recap`` catalogue flag, i.e. a MAL ``full_story`` relation, or "recap" /
   "digest" in the title), specials and TV specials shorter than
   ``minor_special_minutes`` in total, and (if ``min_total_minutes > 0``) anything shorter than
   ``min_total_minutes`` in total (unknown runtimes are never minor). The same
   filters apply to the PTW shelf.
3. **Sequel gate.** An item whose direct prequels are not all *completed* by the user
   is replaced by the earliest unwatched entry of its franchise (taking over the
   candidate's score and position) if that entry passes the filters, or dropped.
   With ``exclude_minor``, minor prequels are not required and are never chosen as
   the entry point.
4. **One per franchise** (optional): only the best entry of each franchise survives.
5. **MMR** over item vectors for diversity, down to ``top_n`` items.

Every step is vectorised over the item table; the per-request cost is a few
array passes over ~20k items plus MMR over the candidate pool.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import pandas as pd

from animerec.data.schema import NON_RECOMMENDABLE_MEDIA, NSFW_RATINGS, Status
from animerec.models.base import UserHistory

logger = logging.getLogger(__name__)

# Statuses that mean the user has started a franchise (for "next in franchise").
STARTED_STATUSES = (int(Status.WATCHING), int(Status.COMPLETED), int(Status.ON_HOLD))
# Media types that count as minor when their total runtime is short.
MINOR_MEDIA = frozenset({"special", "tv_special"})
RECAP_TITLE = re.compile(r"\b(?:recaps?|digest)\b", re.IGNORECASE)


@dataclass
class RerankConfig:
    """Re-ranking rules; mirrors the ``[rerank]`` config section."""

    top_n: int = 20
    mmr_lambda: float = 0.8  # 1.0 = pure relevance, 0.0 = pure diversity
    one_per_franchise: bool = True
    exclude_nsfw: bool = True
    exclude_unaired: bool = True
    ptw_shelf_size: int = 10
    exclude_minor: bool = True  # drop recaps, short specials and very short entries
    minor_special_minutes: float = 60.0
    min_total_minutes: float = 0.0  # 0 disables; short films (e.g. Tsumiki no Ie) are often worth recommending

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **overrides: Any) -> RerankConfig:
        """Build from a full config (uses its ``rerank`` section) or from the section itself."""
        section = cfg.get("rerank", cfg) if isinstance(cfg, Mapping) else {}
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in dict(section).items() if k in known}
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    def with_top_n(self, top_n: int | None) -> RerankConfig:
        return self if top_n is None else replace(self, top_n=int(top_n))


# ---------------------------------------------------------------------------
# Item lookup: per-item attributes as dense arrays aligned to item_idx
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ItemLookup:
    """Dense, item_idx-aligned attributes needed by the re-ranking rules.

    Build it once per process (``ItemLookup.build``) and reuse it for every request.
    """

    n_items: int
    anime_id: np.ndarray  # int64 [n_items], -1 for gaps in the index
    recommendable: np.ndarray  # bool  [n_items], media type may be recommended
    nsfw: np.ndarray  # bool  [n_items]
    unaired: np.ndarray  # bool  [n_items]
    franchise: np.ndarray  # int64 [n_items], dense code; singletons get their own code
    order: np.ndarray  # int64 [n_items], watch order within the franchise (0 = first)
    has_franchise: np.ndarray  # bool  [n_items], item belongs to a multi-entry franchise
    recap: np.ndarray  # bool  [n_items], recap / summary entry
    total_minutes: np.ndarray  # float [n_items], episodes x episode length; NaN if unknown
    media: np.ndarray  # object [n_items], lower-case media type ("" if unknown)
    edge_item: np.ndarray  # int64 [n_edges]  item that has a direct prequel ...
    edge_prequel: np.ndarray  # int64 [n_edges]  ... and that prequel

    @property
    def n_franchise_codes(self) -> int:
        return int(self.franchise.max()) + 1 if self.n_items else 0

    @classmethod
    def build(cls, items: pd.DataFrame, anime: pd.DataFrame | None, franchises: pd.DataFrame | None) -> ItemLookup:
        """Align catalogue, item index and franchise tables to ``item_idx``.

        ``items`` needs ``item_idx`` and ``anime_id`` (``recommendable`` is used when present).
        ``anime`` supplies ``media_type``, ``rating``, ``nsfw`` and ``airing_status``; missing
        rows or columns count as safe (recommendable, not NSFW, aired).
        ``franchises`` supplies ``franchise_id``, ``order`` and ``prequel_ids`` per ``anime_id``.
        """
        item_idx = items["item_idx"].to_numpy(dtype=np.int64)
        n = int(item_idx.max()) + 1 if len(item_idx) else 0
        anime_id = np.full(n, -1, dtype=np.int64)
        anime_id[item_idx] = items["anime_id"].to_numpy(dtype=np.int64)

        recommendable = np.ones(n, dtype=bool)
        if "recommendable" in items.columns:
            recommendable[item_idx] = items["recommendable"].fillna(True).to_numpy(dtype=bool)
        nsfw = np.zeros(n, dtype=bool)
        unaired = np.zeros(n, dtype=bool)
        recap = np.zeros(n, dtype=bool)
        total_minutes = np.full(n, np.nan, dtype=np.float64)
        media_arr = np.full(n, "", dtype=object)

        if anime is not None and len(anime):
            cat = items[["item_idx", "anime_id"]].merge(anime, on="anime_id", how="left")
            idx = cat["item_idx"].to_numpy(dtype=np.int64)
            if "media_type" in cat.columns:
                media = cat["media_type"].astype("string").str.lower()
                bad = media.isin(list(NON_RECOMMENDABLE_MEDIA)).fillna(False).to_numpy(dtype=bool)
                recommendable[idx[bad]] = False
            flag = np.zeros(len(cat), dtype=bool)
            if "rating" in cat.columns:
                flag |= (
                    cat["rating"]
                    .astype("string")
                    .str.lower()
                    .isin(list(NSFW_RATINGS))
                    .fillna(False)
                    .to_numpy(dtype=bool)
                )
            if "nsfw" in cat.columns:
                flag |= (cat["nsfw"].astype("string").str.lower() == "black").fillna(False).to_numpy(dtype=bool)
            nsfw[idx] = flag
            if "airing_status" in cat.columns:
                unaired[idx] = (
                    (cat["airing_status"].astype("string") == "not_yet_aired").fillna(False).to_numpy(dtype=bool)
                )
            if "media_type" in cat.columns:
                media_arr[idx] = cat["media_type"].astype("string").str.lower().fillna("").to_numpy(dtype=object)
            flag = np.zeros(len(cat), dtype=bool)
            if "is_recap" in cat.columns:
                flag |= cat["is_recap"].astype("boolean").fillna(False).to_numpy(dtype=bool)
            if "title" in cat.columns:
                flag |= cat["title"].astype("string").str.contains(RECAP_TITLE, na=False).to_numpy(dtype=bool)
            recap[idx] = flag
            if "num_episodes" in cat.columns and "average_episode_duration" in cat.columns:
                eps = pd.to_numeric(cat["num_episodes"], errors="coerce").to_numpy(dtype=np.float64)
                sec = pd.to_numeric(cat["average_episode_duration"], errors="coerce").to_numpy(dtype=np.float64)
                tot = eps * sec / 60.0
                tot[~((eps > 0) & (sec > 0))] = np.nan
                total_minutes[idx] = tot

        franchise = np.full(n, -1, dtype=np.int64)
        order = np.zeros(n, dtype=np.int64)
        edge_item = np.empty(0, dtype=np.int64)
        edge_prequel = np.empty(0, dtype=np.int64)
        n_codes = 0
        if franchises is not None and len(franchises):
            fr = franchises.merge(items[["anime_id", "item_idx"]], on="anime_id", how="inner")
            codes, uniques = pd.factorize(fr["franchise_id"], sort=True)
            n_codes = len(uniques)
            fidx = fr["item_idx"].to_numpy(dtype=np.int64)
            franchise[fidx] = codes
            if "order" in fr.columns:
                order[fidx] = fr["order"].fillna(0).to_numpy(dtype=np.int64)
            if "prequel_ids" in fr.columns:
                edges = fr[["item_idx", "prequel_ids"]].explode("prequel_ids").dropna(subset=["prequel_ids"])
                if len(edges):
                    to_idx = pd.Series(
                        items["item_idx"].to_numpy(dtype=np.int64), index=items["anime_id"].to_numpy(dtype=np.int64)
                    )
                    pre = edges["prequel_ids"].astype(np.int64).map(to_idx)
                    keep = pre.notna().to_numpy()
                    edge_item = edges["item_idx"].to_numpy(dtype=np.int64)[keep]
                    edge_prequel = pre.to_numpy()[keep].astype(np.int64)
        # Items without a franchise row are their own singleton franchise.
        missing = np.flatnonzero(franchise < 0)
        franchise[missing] = n_codes + np.arange(len(missing), dtype=np.int64)
        sizes = np.bincount(franchise, minlength=n_codes + len(missing)) if n else np.zeros(0, np.int64)
        has_franchise = sizes[franchise] > 1 if n else np.zeros(0, dtype=bool)
        return cls(
            n_items=n,
            anime_id=anime_id,
            recommendable=recommendable,
            nsfw=nsfw,
            unaired=unaired,
            franchise=franchise,
            order=order,
            has_franchise=has_franchise,
            recap=recap,
            total_minutes=total_minutes,
            media=media_arr,
            edge_item=edge_item,
            edge_prequel=edge_prequel,
        )

    def minor(self, cfg: RerankConfig) -> np.ndarray:
        """True for minor entries (recaps, short specials, very short entries); all False if disabled."""
        if not cfg.exclude_minor:
            return np.zeros(self.n_items, dtype=bool)
        tot = self.total_minutes
        known = np.isfinite(tot)
        short_special = np.isin(self.media, list(MINOR_MEDIA)) & known & (tot < float(cfg.minor_special_minutes))
        tiny = known & (tot < float(cfg.min_total_minutes))
        return self.recap | short_special | tiny

    def allowed(self, cfg: RerankConfig) -> np.ndarray:
        """Static content filter: True where an item may be shown at all (ignores the user's list)."""
        ok = self.recommendable & (self.anime_id >= 0)
        if cfg.exclude_nsfw:
            ok &= ~self.nsfw
        if cfg.exclude_unaired:
            ok &= ~self.unaired
        if cfg.exclude_minor:
            ok &= ~self.minor(cfg)
        return ok

    def gate_ok(self, completed: np.ndarray, optional: np.ndarray | None = None) -> np.ndarray:
        """True where every direct prequel of the item is completed (items without prequels pass).

        Prequels flagged in ``optional`` ([n_items] bool, e.g. minor entries) are not required.
        """
        blocked = np.zeros(self.n_items, dtype=bool)
        if len(self.edge_item):
            bad = ~completed[self.edge_prequel]
            if optional is not None:
                bad &= ~optional[self.edge_prequel]
            blocked[self.edge_item[bad]] = True
        return ~blocked


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def history_status(history: UserHistory, n_items: int) -> np.ndarray:
    """Dense [n_items] int8 array of the user's status per item (0 = not on the list)."""
    status = np.zeros(n_items, dtype=np.int8)
    idx = history.item_idx.astype(np.int64)
    ok = (idx >= 0) & (idx < n_items)
    status[idx[ok]] = history.status[ok]  # later duplicates win, as on MAL
    return status


def franchise_entry_points(lookup: ItemLookup, status: np.ndarray, skip: np.ndarray | None = None) -> np.ndarray:
    """Earliest unwatched entry of each franchise whose prequels are all completed.

    "Unwatched" means not on the user's list at all; only recommendable media count as
    entries. Items flagged in ``skip`` (e.g. minor entries) are neither entries nor
    required prequels. Returns ``entry[franchise_code] -> item_idx`` (-1 if none).
    """
    completed = status == int(Status.COMPLETED)
    cand = (status == 0) & lookup.recommendable & (lookup.anime_id >= 0) & lookup.gate_ok(completed, skip)
    if skip is not None:
        cand &= ~skip
    idx = np.flatnonzero(cand)
    entry = np.full(lookup.n_franchise_codes, -1, dtype=np.int64)
    if len(idx):
        fid = lookup.franchise[idx]
        srt = np.lexsort((idx, lookup.order[idx], fid))
        first_fid, first_pos = np.unique(fid[srt], return_index=True)
        entry[first_fid] = idx[srt][first_pos]
    return entry


def franchises_started(lookup: ItemLookup, status: np.ndarray) -> np.ndarray:
    """[n_franchise_codes] bool: the user has watched/completed/on-hold entries of the franchise."""
    started = np.zeros(lookup.n_franchise_codes, dtype=bool)
    on = np.isin(status, STARTED_STATUSES) & lookup.has_franchise
    started[lookup.franchise[on]] = True
    return started


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise rows (zero rows stay zero), as float32."""
    v = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, norms, out=np.zeros_like(v), where=norms > 0)


def mmr_select(scores: np.ndarray, vectors: np.ndarray | None, k: int, lam: float) -> np.ndarray:
    """Maximal Marginal Relevance: positions (into ``scores``) of the ``k`` selected items.

    Relevance is min-max normalised scores (non-finite -> 0); similarity is cosine clipped
    to [0, 1]. ``score_i = lam * rel_i - (1 - lam) * max_{j in selected} sim(i, j)``.
    Ties keep the input (best-first) order. Without vectors or with ``lam >= 1`` this is
    plain top-k in input order.
    """
    n = len(scores)
    k = min(int(k), n)
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if vectors is None or lam >= 1.0 or n <= 1:
        return np.arange(k, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(s)
    rel = np.zeros(n, dtype=np.float64)
    if finite.any():
        lo, hi = s[finite].min(), s[finite].max()
        rel[finite] = (s[finite] - lo) / (hi - lo) if hi > lo else 1.0
    v = normalize_rows(vectors)
    max_sim = np.zeros(n, dtype=np.float64)
    available = np.ones(n, dtype=bool)
    chosen = np.empty(k, dtype=np.int64)
    for step in range(k):
        objective = lam * rel - (1.0 - lam) * max_sim
        objective[~available] = -np.inf
        pick = int(np.argmax(objective))
        chosen[step] = pick
        available[pick] = False
        sim = np.clip(v @ v[pick], 0.0, 1.0)
        np.maximum(max_sim, sim, out=max_sim)
    return chosen


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------
def rerank(
    history: UserHistory,
    ranked: pd.DataFrame,
    items: pd.DataFrame,
    anime: pd.DataFrame | None,
    franchises: pd.DataFrame | None,
    item_vectors: np.ndarray | None,
    cfg: RerankConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the re-ranking rules. Returns ``(main, ptw_shelf)``.

    ``ranked`` has ``item_idx`` and ``score`` (plus optional source columns), best-first.
    ``main`` keeps those columns plus ``anime_id``, ``franchise_id`` (dense code),
    ``franchise_started``, ``replaced_from`` (original candidate's item_idx when the sequel
    gate swapped it, else -1) and ``rank``. ``ptw_shelf`` lists plan-to-watch items with
    ``item_idx``, ``score``, ``anime_id``, best first (unscored items last).
    """
    lookup = ItemLookup.build(items, anime, franchises)
    return rerank_with_lookup(history, ranked, lookup, item_vectors, cfg)


def rerank_with_lookup(
    history: UserHistory, ranked: pd.DataFrame, lookup: ItemLookup, item_vectors: np.ndarray | None, cfg: RerankConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``rerank`` with a prebuilt :class:`ItemLookup` (what the serving pipeline calls)."""
    n = lookup.n_items
    df = ranked.reset_index(drop=True)
    idx = df["item_idx"].to_numpy(dtype=np.int64)
    df = df[(idx >= 0) & (idx < n)].drop_duplicates("item_idx", keep="first").reset_index(drop=True)
    idx = df["item_idx"].to_numpy(dtype=np.int64)

    status = history_status(history, n)
    allowed = lookup.allowed(cfg)
    s = status[idx]

    # ---- PTW shelf: plan-to-watch items, scored ones first, then unscored by recency ----
    shelf = _ptw_shelf(df[(s == int(Status.PLAN_TO_WATCH)) & allowed[idx]], history, status, allowed, lookup, cfg)

    # ---- main list: drop everything on the list, then the content filters ----
    main = df[(s == 0) & allowed[idx]].reset_index(drop=True)
    midx = main["item_idx"].to_numpy(dtype=np.int64)

    # ---- sequel gate ----
    completed = status == int(Status.COMPLETED)
    minor = lookup.minor(cfg) if cfg.exclude_minor else None
    gate = lookup.gate_ok(completed, minor)[midx]
    replaced_from = np.full(len(main), -1, dtype=np.int64)
    if (~gate).any():
        entry = franchise_entry_points(lookup, status, minor)
        repl = entry[lookup.franchise[midx[~gate]]]
        valid = repl >= 0
        valid[valid] = allowed[repl[valid]]
        new_idx = midx.copy()
        rows = np.flatnonzero(~gate)
        new_idx[rows[valid]] = repl[valid]
        replaced_from[rows[valid]] = midx[rows[valid]]
        keep = np.ones(len(main), dtype=bool)
        keep[rows[~valid]] = False
        main = main.assign(item_idx=new_idx.astype(main["item_idx"].dtype, copy=False))
        main, replaced_from = main[keep], replaced_from[keep]
        logger.debug("sequel gate: %d replaced, %d dropped", int(valid.sum()), int((~valid).sum()))
    main = main.assign(replaced_from=replaced_from)
    main = main.drop_duplicates("item_idx", keep="first")

    # ---- one per franchise ----
    midx = main["item_idx"].to_numpy(dtype=np.int64)
    fcode = lookup.franchise[midx]
    main = main.assign(franchise_id=fcode)
    if cfg.one_per_franchise:
        main = main.drop_duplicates("franchise_id", keep="first")
    main = main.reset_index(drop=True)

    # ---- MMR ----
    midx = main["item_idx"].to_numpy(dtype=np.int64)
    vecs = None
    if item_vectors is not None and len(midx):
        if item_vectors.shape[0] < n:
            logger.warning("item_vectors has %d rows for %d items; MMR disabled", item_vectors.shape[0], n)
        else:
            vecs = item_vectors[midx]
    pick = mmr_select(main["score"].to_numpy(dtype=np.float64), vecs, cfg.top_n, cfg.mmr_lambda)
    main = main.iloc[pick].reset_index(drop=True)

    midx = main["item_idx"].to_numpy(dtype=np.int64)
    started = franchises_started(lookup, status)
    main["anime_id"] = lookup.anime_id[midx]
    main["franchise_started"] = started[lookup.franchise[midx]] & lookup.has_franchise[midx]
    main["rank"] = np.arange(len(main), dtype=np.int32)
    return main, shelf


def _ptw_shelf(
    scored: pd.DataFrame,
    history: UserHistory,
    status: np.ndarray,
    allowed: np.ndarray,
    lookup: ItemLookup,
    cfg: RerankConfig,
) -> pd.DataFrame:
    """PTW items from ``ranked`` (by score) followed by unscored PTW history items (most recent first)."""
    cols = ["item_idx", "score"]
    scored = scored[cols].copy()
    scored["score"] = scored["score"].astype(np.float64)
    hist_idx = history.item_idx.astype(np.int64)[::-1]  # most recently added first
    hist_idx = hist_idx[(hist_idx >= 0) & (hist_idx < lookup.n_items)]
    ptw = hist_idx[(status[hist_idx] == int(Status.PLAN_TO_WATCH)) & allowed[hist_idx]]
    extra = pd.unique(ptw[~np.isin(ptw, scored["item_idx"].to_numpy())])
    if len(extra):
        scored = pd.concat([scored, pd.DataFrame({"item_idx": extra, "score": np.nan})], ignore_index=True)
    shelf = scored.sort_values("score", ascending=False, kind="stable", na_position="last")
    shelf = shelf.head(max(int(cfg.ptw_shelf_size), 0)).reset_index(drop=True)
    shelf["item_idx"] = shelf["item_idx"].astype(np.int64)
    shelf["anime_id"] = lookup.anime_id[shelf["item_idx"].to_numpy(dtype=np.int64)]
    return shelf
