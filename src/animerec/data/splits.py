"""Train / ranker / test splits with a global temporal cutoff and held-out users.

Layout written to the split directory (see docs/DESIGN.md, "Data layout")::

    meta.json, item_index.parquet, item_stats.parquet, train.parquet,
    ranker_history.parquet, ranker_targets.parquet, test_history.parquet, test_targets.parquet

Leakage rules enforced here:

* users are hashed into three disjoint folds (train / ranker / test) from
  ``user_key`` and the split seed only;
* train rows are train users' rows strictly before the cutoff ``T`` (null
  timestamps count as before);
* ``item_index`` counts (``n_train``, ``is_warm``) and ``item_stats`` are computed
  from train rows only;
* targets are post-cutoff positives (``grade >= 1``) of items that had aired
  before ``T`` and are recommendable; eval-user eligibility never depends on
  anything a model trains on.

All heavy lifting is vectorised NumPy over the interaction arrays.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from animerec.config import Config
from animerec.data.schema import NON_RECOMMENDABLE_MEDIA, Status, grade, shrunk_user_mean
from animerec.models.base import TrainData, UserHistory

log = logging.getLogger(__name__)

__all__ = ["Split", "build_split", "load_split", "compute_item_stats", "FOLDS"]

FOLDS = ("ranker", "test")
ROW_COLS = ["user_key", "item_idx", "status", "score", "updated_at"]
TARGET_COLS = ["user_key", "item_idx", "status", "score", "grade"]
ITEM_STATS_SHRINK = 10.0
RECENT_DAYS = 180

_TRAIN, _RANKER, _TEST = 0, 1, 2
_NAT = np.iinfo(np.int64).min  # numpy's NaT as int64
_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
_SEASON_MONTH = {"winter": 1, "spring": 4, "summer": 7, "fall": 10}


# ---------------------------------------------------------------------------
# Split object
# ---------------------------------------------------------------------------


@dataclass
class Split:
    """A materialised split directory. Row tables are read lazily from parquet."""

    root: Path
    meta: dict
    items: pd.DataFrame
    item_stats: pd.DataFrame

    @property
    def n_items(self) -> int:
        return len(self.items)

    def train(self) -> pd.DataFrame:
        """Train users' pre-cutoff rows: user_key, item_idx, status, score, updated_at."""
        return pd.read_parquet(self.root / "train.parquet")

    def train_data(self) -> TrainData:
        return TrainData(
            interactions=self.train(),
            items=self.items,
            item_stats=self.item_stats,
            n_items=self.n_items,
            meta=dict(self.meta),
        )

    def history_frame(self, fold: str) -> pd.DataFrame:
        """The fold's history rows (sorted by user_key, then oldest -> newest)."""
        return pd.read_parquet(self.root / f"{_check_fold(fold)}_history.parquet")

    def histories(self, fold: str) -> list[UserHistory]:
        """One ``UserHistory`` per eval user of ``fold``, ordered by ``user_key``.

        Entries within a history are ordered oldest -> newest (null timestamps first),
        so "most recent N" is the tail.
        """
        return histories_from_frame(self.history_frame(fold))

    def targets(self, fold: str) -> pd.DataFrame:
        """user_key, item_idx, status, score, grade (grade >= 1), sorted by user_key."""
        return pd.read_parquet(self.root / f"{_check_fold(fold)}_targets.parquet")

    @property
    def cutoff(self) -> pd.Timestamp | None:
        c = self.meta.get("cutoff")
        return pd.Timestamp(c) if c else None


def _check_fold(fold: str) -> str:
    if fold not in FOLDS:
        raise ValueError(f"fold must be one of {FOLDS}, got {fold!r}")
    return fold


def histories_from_frame(df: pd.DataFrame) -> list[UserHistory]:
    """Group a row table (sorted by user_key) into ``UserHistory`` objects."""
    if df.empty:
        return []
    users = df["user_key"].to_numpy()
    if np.any(np.diff(users) < 0):
        order = np.argsort(users, kind="stable")
        df = df.iloc[order]
        users = users[order]
    item = df["item_idx"].to_numpy(np.int32)
    status = df["status"].to_numpy(np.int8)
    score = df["score"].to_numpy(np.int8)
    uniq, starts = np.unique(users, return_index=True)
    bounds = np.append(starts, len(users))
    return [
        UserHistory(item[a:b], status[a:b], score[a:b], user_key=int(u))
        for u, a, b in zip(uniq, bounds[:-1], bounds[1:], strict=True)
    ]


def load_split(split_dir: Path | str) -> Split:
    split_dir = Path(split_dir)
    meta_path = split_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"no split at {split_dir} (missing meta.json); run build-split first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    items = pd.read_parquet(split_dir / "item_index.parquet")
    item_stats = pd.read_parquet(split_dir / "item_stats.parquet")
    return Split(root=split_dir, meta=meta, items=items, item_stats=item_stats)


# ---------------------------------------------------------------------------
# Item statistics
# ---------------------------------------------------------------------------


def compute_item_stats(
    train: pd.DataFrame,
    n_items: int,
    ref_ts: pd.Timestamp | None,
    shrink: float = ITEM_STATS_SHRINK,
    recent_days: int = RECENT_DAYS,
    global_mean: float | None = None,
) -> pd.DataFrame:
    """Per-item statistics from ``train`` rows only (never from eval users or post-cutoff rows).

    Columns: item_idx, n_list, n_scored, mean_score (shrunk towards the global mean
    with pseudo-count ``shrink``), completion_rate, drop_rate, ptw_rate,
    log_pop = log1p(n_list), recent_pop = log1p(#rows in the ``recent_days`` before
    ``ref_ts``; 0 when ``ref_ts`` is None or timestamps are missing).
    """
    item = train["item_idx"].to_numpy(np.int64)
    status = train["status"].to_numpy(np.int8)
    score = train["score"].to_numpy(np.float64)
    scored = score > 0
    n_list = np.bincount(item, minlength=n_items).astype(np.float64)
    n_scored = np.bincount(item, weights=scored.astype(np.float64), minlength=n_items)
    sum_score = np.bincount(item, weights=np.where(scored, score, 0.0), minlength=n_items)
    if global_mean is None:
        global_mean = float(score[scored].mean()) if scored.any() else 0.0
    mean_score = (sum_score + shrink * global_mean) / (n_scored + shrink)
    denom = np.maximum(n_list, 1.0)

    def rate(code: Status) -> np.ndarray:
        return np.bincount(item, weights=(status == int(code)).astype(np.float64), minlength=n_items) / denom

    recent = np.zeros(n_items)
    if ref_ts is not None and "updated_at" in train and len(train):
        ts = _ts_us(train["updated_at"])
        hi = _to_us(ref_ts)
        lo = hi - recent_days * 86_400_000_000
        in_window = (ts != _NAT) & (ts >= lo) & (ts < hi)
        recent = np.bincount(item[in_window], minlength=n_items).astype(np.float64)

    return pd.DataFrame(
        {
            "item_idx": np.arange(n_items, dtype=np.int32),
            "n_list": n_list.astype(np.int32),
            "n_scored": n_scored.astype(np.int32),
            "mean_score": mean_score.astype(np.float32),
            "completion_rate": rate(Status.COMPLETED).astype(np.float32),
            "drop_rate": rate(Status.DROPPED).astype(np.float32),
            "ptw_rate": rate(Status.PLAN_TO_WATCH).astype(np.float32),
            "log_pop": np.log1p(n_list).astype(np.float32),
            "recent_pop": np.log1p(recent).astype(np.float32),
        }
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _to_us(ts) -> int:
    return int((_to_utc(ts) - _EPOCH) // pd.Timedelta(microseconds=1))


def _ts_us(s: pd.Series) -> np.ndarray:
    """A timestamp column as int64 microseconds since the epoch (NaT -> int64 min)."""
    if not isinstance(s.dtype, pd.DatetimeTZDtype):
        s = pd.to_datetime(s, utc=True)
    return s.dt.as_unit("us").array.asi8.astype(np.int64, copy=False)


def _us_to_series(us: np.ndarray) -> pd.Series:
    return pd.Series(pd.DatetimeIndex(us.view("datetime64[us]")).tz_localize("UTC"))


def _splitmix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def hash_unit(keys: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic, platform-independent hash of integer keys to [0, 1)."""
    mix = np.uint64((int(seed) * 0xD1B54A32D192ED03) % (1 << 64))
    with np.errstate(over="ignore"):
        z = _splitmix64(np.asarray(keys).astype(np.uint64) ^ mix)
    return (z >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def assign_folds(user_keys: np.ndarray, test_frac: float, ranker_frac: float, seed: int) -> np.ndarray:
    """Fold of each user key: 0 train, 1 ranker, 2 test (depends only on key and seed)."""
    if test_frac < 0 or ranker_frac < 0 or test_frac + ranker_frac >= 1:
        raise ValueError("need 0 <= test_frac, ranker_frac and test_frac + ranker_frac < 1")
    u = hash_unit(user_keys, seed)
    fold = np.full(len(u), _TRAIN, dtype=np.int8)
    fold[u < test_frac + ranker_frac] = _RANKER
    fold[u < test_frac] = _TEST
    return fold


def parse_start_ts(anime: pd.DataFrame) -> pd.Series:
    """Best-effort start timestamp (UTC, NaT if unknown) from start_date / start_year / start_season.

    Partial dates map to the start of the period ('2024' -> 2024-01-01,
    '2024-04' -> 2024-04-01); without a date, start_year + start_season is used.
    See :func:`parse_start_period` for the end of the period (needed to decide
    whether an imprecisely dated item had aired by a cutoff).
    """
    return parse_start_period(anime)[0]


def parse_start_period(anime: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """``(start, end)`` of the period an item's start date is known to lie in (UTC, NaT if unknown).

    A full date ``YYYY-MM-DD`` is precise: ``end == start``. Partial dates cover a
    period: ``'2024'`` -> ``[2024-01-01, 2025-01-01)``, ``'2024-04'`` ->
    ``[2024-04-01, 2024-05-01)``; the ``start_year`` + ``start_season`` fallback
    covers the season's three months, ``start_year`` alone the whole year. ``end``
    is exclusive for partial periods.
    """
    n = len(anime)
    start = pd.Series(pd.NaT, index=anime.index, dtype="datetime64[us, UTC]")
    end = start.copy()
    if "start_date" in anime:
        sd = anime["start_date"].astype("string").str.strip()
        length = sd.str.len()
        full = sd.mask(length == 4, sd + "-01-01").mask(length == 7, sd + "-01")
        start = pd.to_datetime(full, errors="coerce", utc=True, format="ISO8601").dt.as_unit("us")
        end = start.copy()
        is_year = (length == 4).fillna(False).to_numpy(bool)
        is_month = (length == 7).fillna(False).to_numpy(bool)
        if is_year.any():
            end.loc[is_year] = start.loc[is_year] + pd.DateOffset(years=1)
        if is_month.any():
            end.loc[is_month] = start.loc[is_month] + pd.DateOffset(months=1)
    if "start_year" in anime:
        year = pd.to_numeric(anime["start_year"], errors="coerce").fillna(-1).astype(np.int64)
        season = (
            anime["start_season"].astype("string").str.lower().map(_SEASON_MONTH)
            if "start_season" in anime
            else pd.Series(np.nan, index=anime.index)
        )
        has_season = pd.to_numeric(season, errors="coerce").notna()
        month = pd.to_numeric(season, errors="coerce").fillna(1).astype(np.int64)
        ok = (year >= 1900) & start.isna()
        if ok.any():
            fallback = pd.to_datetime(
                pd.DataFrame({"year": year[ok], "month": month[ok], "day": 1}), utc=True
            ).dt.as_unit("us")
            seasonal = has_season[ok].to_numpy(bool)
            fb_end = fallback + pd.DateOffset(years=1)
            fb_end[seasonal] = fallback[seasonal] + pd.DateOffset(months=3)
            start, end = start.copy(), end.copy()
            start.loc[ok] = fallback
            end.loc[ok] = fb_end
    assert len(start) == n and len(end) == n
    return start, end.astype("datetime64[us, UTC]")


def _item_index(anime: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """item_idx by ascending anime_id over the whole catalogue (duplicates dropped).

    Returns the index table and, aligned with it, the end of each item's start-date
    period (:func:`parse_start_period`; equal to ``start_ts`` for precise dates).
    """
    cat = anime.drop_duplicates("anime_id").sort_values("anime_id", kind="stable").reset_index(drop=True)
    media = (
        cat["media_type"].astype("string").str.lower()
        if "media_type" in cat
        else pd.Series(pd.NA, index=cat.index, dtype="string")
    )
    start, end = parse_start_period(cat)
    items = pd.DataFrame(
        {
            "item_idx": np.arange(len(cat), dtype=np.int32),
            "anime_id": cat["anime_id"].to_numpy(np.int32),
            "start_ts": start.reset_index(drop=True),
            "recommendable": (~media.fillna("unknown").isin(NON_RECOMMENDABLE_MEDIA)).to_numpy(bool),
        }
    )
    return items, end.reset_index(drop=True)


def _rows_frame(
    idx: np.ndarray, user: np.ndarray, item: np.ndarray, status: np.ndarray, score: np.ndarray, ts: np.ndarray
) -> pd.DataFrame:
    """Row table for ``idx`` sorted by user_key, then time (NaT first), then item_idx."""
    sel_u, sel_i, sel_t = user[idx], item[idx], ts[idx]
    order = np.lexsort((sel_i, sel_t, sel_u))
    idx = idx[order]
    return pd.DataFrame(
        {
            "user_key": user[idx].astype(np.int32),
            "item_idx": item[idx].astype(np.int32),
            "status": status[idx].astype(np.int8),
            "score": score[idx].astype(np.int8),
            "updated_at": _us_to_series(ts[idx]),
        }
    )


def _targets_frame(
    idx: np.ndarray, user: np.ndarray, item: np.ndarray, status: np.ndarray, score: np.ndarray, g: np.ndarray
) -> pd.DataFrame:
    order = np.lexsort((item[idx], user[idx]))
    idx = idx[order]
    return pd.DataFrame(
        {
            "user_key": user[idx].astype(np.int32),
            "item_idx": item[idx].astype(np.int32),
            "status": status[idx].astype(np.int8),
            "score": score[idx].astype(np.int8),
            "grade": g[idx].astype(np.int8),
        }
    )


def _holdout_ranks(user: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Rank (0-based) of each row within its user when ordered by ``key``."""
    order = np.lexsort((key, user))
    su = user[order]
    first = np.r_[True, su[1:] != su[:-1]]
    group_start = np.maximum.accumulate(np.where(first, np.arange(len(su)), 0))
    ranks = np.empty(len(user), dtype=np.int64)
    ranks[order] = np.arange(len(su)) - group_start
    return ranks


# ---------------------------------------------------------------------------
# build_split
# ---------------------------------------------------------------------------


def build_split(cfg: Config, cold_seasons: int = 0, out_dir: Path | None = None) -> Split:
    """Build and write a split from ``interactions.parquet`` + ``anime.parquet``.

    ``[split] mode``:
      * ``temporal``: cutoff ``T = [split] cutoff``. Train rows = train users' rows
        with ``updated_at < T`` or null. Eval users' history = rows ``< T`` (or null);
        targets = rows ``>= T`` with ``grade >= 1`` on aired-before-T, recommendable items.
      * ``random`` (dumps without timestamps): eval users' positives on
        aired/recommendable items are held out at ``random_holdout_frac`` per user
        (at least one); ``cutoff`` should then be the dump date (it is used for
        ``aired_before_cutoff`` and ``cold_seasons``).

    Eval users need ``>= min_history`` history rows and ``>= 1`` target; others are
    left out (never moved into train, so train never depends on post-cutoff data).

    ``cold_seasons=N`` removes all train rows of items whose start falls in the
    ``3N`` months before ``T`` (forced cold, listed in ``meta["cold_items"]``);
    the default output directory is then ``<split>/../split_cold{N}``.
    """
    sc = cfg.section("split")
    mode = str(sc.get("mode", "temporal")).lower()
    if mode not in {"temporal", "random"}:
        raise ValueError(f"[split] mode must be temporal or random, got {mode!r}")
    seed = int(sc.get("seed", 42))
    cutoff = _to_utc(sc.get("cutoff", "2025-07-01"))
    t_us = _to_us(cutoff)
    min_history = int(sc.get("min_history", 5))
    min_item_users = int(sc.get("min_item_users", 20))
    cold_seasons = int(cold_seasons)
    if out_dir is None:
        base = cfg.path("split")
        out_dir = base if cold_seasons == 0 else base.parent / f"split_cold{cold_seasons}"
    out_dir = Path(out_dir)
    if cold_seasons > 0 and out_dir.resolve() == cfg.path("split").resolve():
        raise ValueError(
            f"refusing to write a cold_seasons={cold_seasons} split over the main split "
            f"{out_dir}: every trained artifact is paired with it. Use another directory "
            f"(default {cfg.path('split').parent / f'split_cold{cold_seasons}'})."
        )

    processed = cfg.path("processed")
    inter = pd.read_parquet(processed / "interactions.parquet", columns=ROW_COLS[:1] + ["anime_id"] + ROW_COLS[2:])
    anime = pd.read_parquet(processed / "anime.parquet")
    items, start_end = _item_index(anime)
    n_items = len(items)
    catalogue_ids = items["anime_id"].to_numpy(np.int64)

    # --- map anime_id -> item_idx, drop unknown anime -------------------------------
    aid = inter["anime_id"].to_numpy(np.int64)
    pos = np.searchsorted(catalogue_ids, aid)
    pos_c = np.minimum(pos, max(n_items - 1, 0))
    known = (pos < n_items) & (catalogue_ids[pos_c] == aid) if n_items else np.zeros(len(aid), bool)
    n_unknown = int((~known).sum())
    if n_unknown:
        log.warning(
            "build_split: dropped %d interactions (%d distinct anime) not in the catalogue",
            n_unknown,
            len(np.unique(aid[~known])),
        )
    user = inter["user_key"].to_numpy(np.int64)[known]
    item = pos_c[known].astype(np.int64)
    status = inter["status"].to_numpy(np.int8)[known]
    score = inter["score"].to_numpy(np.int8)[known]
    ts = _ts_us(inter["updated_at"])[known]
    del inter, aid, pos, pos_c, known
    has_ts = bool((ts != _NAT).any())
    if mode == "temporal" and not has_ts:
        raise ValueError("temporal split needs updated_at timestamps; this dump has none. Set [split] mode = 'random'.")

    # --- folds ---------------------------------------------------------------------
    n_users = int(user.max()) + 1 if len(user) else 0
    user_fold = assign_folds(
        np.arange(n_users), float(sc.get("test_user_frac", 0.1)), float(sc.get("ranker_user_frac", 0.1)), seed
    )
    fold = user_fold[user]
    pre = (ts == _NAT) | (ts < t_us) if mode == "temporal" else np.ones(len(user), bool)

    # --- forced-cold items -----------------------------------------------------------
    # A partial start date ('2025', '2025-04', a season) only bounds the start to a period
    # [start_us, end_us): the item surely started before T iff the period ends by T, surely
    # not iff it begins at/after T; a period containing T is ambiguous (decided below).
    start_us = _ts_us(items["start_ts"])
    end_us = _ts_us(start_end)
    start_known = start_us != _NAT
    precise = start_known & (end_us == start_us)
    started_before = start_known & np.where(precise, start_us < t_us, end_us <= t_us)
    ambiguous = start_known & ~precise & (start_us < t_us) & (end_us > t_us)
    cold_item = np.zeros(n_items, bool)
    if cold_seasons > 0:
        lo = _to_us(cutoff - pd.DateOffset(months=3 * cold_seasons))
        cold_item = started_before & (start_us >= lo)
        log.info(
            "build_split: forcing %d items cold (start in the %d months before %s)",
            int(cold_item.sum()),
            3 * cold_seasons,
            cutoff.date(),
        )

    # --- train rows and item index -----------------------------------------------------
    train_mask = (fold == _TRAIN) & pre & ~cold_item[item]
    train_idx = np.flatnonzero(train_mask)
    train_scored = score[train_idx] > 0
    global_mean = float(score[train_idx][train_scored].mean()) if train_scored.any() else 0.0
    n_train = np.bincount(item[train_idx], minlength=n_items)
    # unknown or ambiguous (partial date whose period contains T) start: aired iff train users listed it
    aired = np.where(start_known & ~ambiguous, started_before, n_train > 0)
    recommendable = items["recommendable"].to_numpy(bool)
    items = items.assign(
        n_train=n_train.astype(np.int32),
        is_warm=(n_train >= min_item_users) & ~cold_item,
        aired_before_cutoff=aired,
    )[["item_idx", "anime_id", "n_train", "is_warm", "aired_before_cutoff", "recommendable", "start_ts"]]

    # --- eval folds ------------------------------------------------------------------
    # Labels use each user's shrunk mean over ALL their scored entries (a label, not a feature).
    scored_all = score > 0
    sum_s = np.bincount(user, weights=np.where(scored_all, score, 0).astype(np.float64), minlength=n_users)
    n_s = np.bincount(user, weights=scored_all.astype(np.float64), minlength=n_users)
    user_mean = shrunk_user_mean(sum_s, n_s, global_mean).astype(np.float32)
    eligible_item = aired & recommendable

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").unlink(missing_ok=True)  # an interrupted rebuild must not look complete
    counts: dict[str, int] = {}
    for name, code in (("ranker", _RANKER), ("test", _TEST)):
        rows = np.flatnonzero(fold == code)
        g = np.zeros(len(user), dtype=np.int8)
        g[rows] = grade(score[rows], status[rows], user_mean[user[rows]])
        candidate = np.zeros(len(user), bool)
        candidate[rows] = (g[rows] >= 1) & eligible_item[item[rows]]
        if mode == "temporal":
            tgt = candidate & ~pre
        else:
            cand_idx = np.flatnonzero(candidate)
            n_pos = np.bincount(user[cand_idx], minlength=n_users)
            n_hold = np.where(n_pos > 0, np.maximum(1, np.rint(n_pos * float(sc.get("random_holdout_frac", 0.2)))), 0)
            key = hash_unit(user[cand_idx] * np.int64(1 << 32) + item[cand_idx], seed + 1)
            ranks = _holdout_ranks(user[cand_idx], key)
            tgt = np.zeros(len(user), bool)
            tgt[cand_idx[ranks < n_hold[user[cand_idx]]]] = True
        hist = np.zeros(len(user), bool)
        hist[rows] = pre[rows] & ~tgt[rows]
        n_hist_u = np.bincount(user[hist], minlength=n_users)
        n_tgt_u = np.bincount(user[tgt], minlength=n_users)
        ok_user = (n_hist_u >= min_history) & (n_tgt_u >= 1)
        hist_idx = np.flatnonzero(hist & ok_user[user])
        tgt_idx = np.flatnonzero(tgt & ok_user[user])
        _rows_frame(hist_idx, user, item, status, score, ts).to_parquet(
            out_dir / f"{name}_history.parquet", index=False
        )
        _targets_frame(tgt_idx, user, item, status, score, g).to_parquet(
            out_dir / f"{name}_targets.parquet", index=False
        )
        counts[f"n_{name}_users"] = int(ok_user.sum())
        counts[f"n_{name}_users_ineligible"] = int(((user_fold == code) & ~ok_user).sum())
        counts[f"n_{name}_history_rows"] = len(hist_idx)
        counts[f"n_{name}_target_rows"] = len(tgt_idx)

    train_df = _rows_frame(train_idx, user, item, status, score, ts)
    train_df.to_parquet(out_dir / "train.parquet", index=False)
    ref_ts = cutoff if (mode == "temporal" or has_ts) else None
    item_stats = compute_item_stats(train_df, n_items, ref_ts, global_mean=global_mean)
    items.to_parquet(out_dir / "item_index.parquet", index=False)
    item_stats.to_parquet(out_dir / "item_stats.parquet", index=False)

    meta = {
        "mode": mode,
        "cutoff": cutoff.isoformat(),
        "seed": seed,
        "global_mean": global_mean,
        "n_items": n_items,
        "n_train_users": int(np.unique(user[train_idx]).size),
        "n_ranker_users": counts["n_ranker_users"],
        "n_test_users": counts["n_test_users"],
        "cold_seasons": cold_seasons,
        "cold_items": np.flatnonzero(cold_item).astype(int).tolist(),
        "created_at": datetime.now(UTC).isoformat(),
        "min_history": min_history,
        "min_item_users": min_item_users,
        "n_train_rows": len(train_idx),
        "n_warm_items": int(items["is_warm"].sum()),
        "n_unknown_anime_rows": n_unknown,
        **{k: v for k, v in counts.items() if k not in {"n_ranker_users", "n_test_users"}},
    }
    # meta.json is written last: its presence marks a complete split
    tmp = out_dir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp.replace(out_dir / "meta.json")
    log.info(
        "build_split (%s, cutoff %s, cold_seasons=%d): %d train rows, %d/%d/%d train/ranker/test users, "
        "%d items (%d warm)",
        mode,
        cutoff.date(),
        cold_seasons,
        meta["n_train_rows"],
        meta["n_train_users"],
        meta["n_ranker_users"],
        meta["n_test_users"],
        n_items,
        meta["n_warm_items"],
    )
    return Split(root=out_dir, meta=meta, items=items, item_stats=item_stats)
