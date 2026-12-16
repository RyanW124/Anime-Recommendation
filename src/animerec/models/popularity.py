"""Non-personalised popularity baselines.

* :class:`MostPopular` ranks every item by its pre-cutoff train list count (``item_stats.n_list``).
* :class:`SeasonalPopular` ranks recently started items by recent list activity: offline it
  uses train rows in the ``window_days`` before the cutoff T among items that started within
  ``max_age_days`` before T; at serving time :meth:`SeasonalPopular.from_live` uses the live
  catalogue's ``num_list_users`` and ``start_date``. Items outside the age window are ``-inf``,
  so it acts as a "what's airing now" candidate source.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from animerec.models.base import TrainData, UserHistory

log = logging.getLogger(__name__)

# weight of the all-time log popularity used to break ties between equally recent-popular items
_TIEBREAK = 1e-3


def _save_scores(path: str, scores: np.ndarray, params: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        np.savez(f, scores=scores.astype(np.float32), params=np.asarray(json.dumps(params)))


def _load_scores(path: str) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as z:
        return z["scores"].astype(np.float32), json.loads(str(z["params"]))


def _aligned(frame: pd.DataFrame, col: str, n_items: int, fill: float = 0.0) -> np.ndarray:
    """``frame[col]`` scattered into a dense float64 array indexed by ``frame.item_idx``."""
    out = np.full(n_items, fill, dtype=np.float64)
    if frame is not None and col in frame.columns:
        out[frame["item_idx"].to_numpy()] = frame[col].to_numpy(dtype=np.float64, na_value=fill)
    return out


def _to_utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


class _StaticScorer:
    """Base for models whose scores do not depend on the user."""

    name = "static"

    def __init__(self) -> None:
        self.item_scores: np.ndarray | None = None

    @property
    def n_items(self) -> int:
        return 0 if self.item_scores is None else len(self.item_scores)

    def score(self, histories: list[UserHistory]) -> np.ndarray:
        if self.item_scores is None:
            raise RuntimeError(f"{type(self).__name__} is not fitted")
        return np.repeat(self.item_scores[None, :], len(histories), axis=0)

    def _params(self) -> dict:
        return {"name": self.name}

    def save(self, path: str) -> None:
        if self.item_scores is None:
            raise RuntimeError(f"{type(self).__name__} is not fitted")
        _save_scores(path, self.item_scores, self._params())


class MostPopular(_StaticScorer):
    """All-time popularity: score = number of train list entries (``item_stats.n_list``).

    Items without any train entry carry no signal and score ``-inf`` (the
    ``Recommender`` contract), so they are never ranked by an arbitrary tie-break.
    """

    name = "most_popular"

    def fit(self, data: TrainData) -> MostPopular:
        n = int(data.n_items)
        if data.item_stats is not None and "n_list" in data.item_stats.columns:
            pop = _aligned(data.item_stats, "n_list", n)
        else:
            pop = np.bincount(data.interactions["item_idx"].to_numpy(), minlength=n).astype(np.float64)
        self.item_scores = np.where(pop > 0, pop, -np.inf).astype(np.float32)
        return self

    @classmethod
    def load(cls, path: str) -> MostPopular:
        model = cls()
        model.item_scores, _ = _load_scores(path)
        return model


class SeasonalPopular(_StaticScorer):
    """Recent popularity among recently started items.

    Parameters
    ----------
    window_days:
        Train rows with ``updated_at`` in ``[T - window_days, T)`` count as recent activity.
    max_age_days:
        Only items whose ``start_ts`` lies in ``[T - max_age_days, T]`` are scored; others are ``-inf``,
        as are items without any train activity.
    """

    name = "seasonal_popular"

    def __init__(self, window_days: int = 180, max_age_days: int = 400) -> None:
        super().__init__()
        self.window_days = int(window_days)
        self.max_age_days = int(max_age_days)
        self.ref_date: pd.Timestamp | None = None

    def _params(self) -> dict:
        return {
            "name": self.name,
            "window_days": self.window_days,
            "max_age_days": self.max_age_days,
            "ref_date": None if self.ref_date is None else self.ref_date.isoformat(),
        }

    def _eligible(self, start_ts: pd.Series | None, n_items: int, item_idx: np.ndarray) -> np.ndarray:
        if start_ts is None:
            log.warning("SeasonalPopular: no start dates; every item is eligible")
            return np.ones(n_items, dtype=bool)
        lo = self.ref_date - pd.Timedelta(days=self.max_age_days)
        ts = pd.to_datetime(start_ts, utc=True, errors="coerce")
        ok = (ts >= lo) & (ts <= self.ref_date)
        eligible = np.zeros(n_items, dtype=bool)
        eligible[item_idx] = ok.fillna(False).to_numpy(dtype=bool)
        return eligible

    def fit(self, data: TrainData) -> SeasonalPopular:
        n = int(data.n_items)
        inter = data.interactions
        has_ts = "updated_at" in inter.columns and inter["updated_at"].notna().any()
        cutoff = (data.meta or {}).get("cutoff")
        if cutoff is not None:
            self.ref_date = _to_utc(cutoff)
        elif has_ts:
            self.ref_date = _to_utc(inter["updated_at"].max())
        else:
            self.ref_date = pd.Timestamp.now(tz="UTC")

        log_pop = _aligned(data.item_stats, "log_pop", n)
        if has_ts:
            ts = pd.to_datetime(inter["updated_at"], utc=True)
            lo = self.ref_date - pd.Timedelta(days=self.window_days)
            recent = ((ts >= lo) & (ts < self.ref_date)).fillna(False).to_numpy(dtype=bool)
            recent_pop = np.log1p(np.bincount(inter["item_idx"].to_numpy()[recent], minlength=n))
        elif data.item_stats is not None and "recent_pop" in data.item_stats.columns:
            recent_pop = _aligned(data.item_stats, "recent_pop", n)
        else:
            recent_pop = log_pop

        items = data.items
        start = items["start_ts"] if "start_ts" in items.columns else None
        eligible = self._eligible(start, n, items["item_idx"].to_numpy())
        # no train activity at all (e.g. forced-cold items) = no signal: -inf, not a 0 that ties
        has_signal = (recent_pop > 0) | (log_pop > 0)
        scores = np.where(eligible & has_signal, recent_pop + _TIEBREAK * log_pop, -np.inf)
        self.item_scores = scores.astype(np.float32)
        log.info("SeasonalPopular fit: ref=%s, %d eligible items", self.ref_date.date(), int(eligible.sum()))
        return self

    @classmethod
    def from_split_stats(
        cls, items: pd.DataFrame, item_stats: pd.DataFrame, meta: dict, window_days: int = 180, max_age_days: int = 400
    ) -> SeasonalPopular:
        """The model :meth:`fit` builds from a split's train rows, rebuilt from ``item_stats`` alone.

        ``item_stats.recent_pop`` is ``log1p`` of the train rows in the 180 days before the
        cutoff -- exactly what :meth:`fit` counts with the default ``window_days`` -- so this
        reproduces the offline (ranker-training) source without reading ``train.parquet``.
        Serving uses it as the ranker's ``seasonal_popular`` source (no train/serve skew).
        """
        n = int(items["item_idx"].max()) + 1 if len(items) else 0
        empty = pd.DataFrame(
            {
                "user_key": np.zeros(0, np.int32),
                "item_idx": np.zeros(0, np.int64),
                "status": np.zeros(0, np.int8),
                "score": np.zeros(0, np.int8),
                "updated_at": pd.Series([], dtype="datetime64[us, UTC]"),
            }
        )
        data = TrainData(interactions=empty, items=items, item_stats=item_stats, n_items=n, meta=dict(meta))
        return cls(window_days=window_days, max_age_days=max_age_days).fit(data)

    @classmethod
    def from_live(
        cls, items: pd.DataFrame, anime: pd.DataFrame, ref_date=None, window_days: int = 180, max_age_days: int = 400
    ) -> SeasonalPopular:
        """Serving variant from the live catalogue (``num_list_users``, ``start_date``).

        ``items`` is the split's item index (``item_idx``, ``anime_id``); ``anime`` the catalogue.
        Live stats are allowed here because this is never used for training or offline evaluation.
        """
        model = cls(window_days=window_days, max_age_days=max_age_days)
        model.ref_date = _to_utc(ref_date) if ref_date is not None else pd.Timestamp.now(tz="UTC")
        merged = items[["item_idx", "anime_id"]].merge(
            anime[["anime_id", "num_list_users", "start_date"]], on="anime_id", how="left"
        )
        n = int(items["item_idx"].max()) + 1 if len(items) else 0
        start = pd.to_datetime(merged["start_date"], utc=True, errors="coerce", format="ISO8601")
        eligible = model._eligible(start, n, merged["item_idx"].to_numpy())
        pop = np.zeros(n)
        pop[merged["item_idx"].to_numpy()] = np.log1p(
            merged["num_list_users"].to_numpy(dtype=np.float64, na_value=0.0).clip(min=0)
        )
        model.item_scores = np.where(eligible, pop, -np.inf).astype(np.float32)
        return model

    @classmethod
    def load(cls, path: str) -> SeasonalPopular:
        scores, params = _load_scores(path)
        model = cls(window_days=params.get("window_days", 180), max_age_days=params.get("max_age_days", 400))
        model.item_scores = scores
        if params.get("ref_date"):
            model.ref_date = pd.Timestamp(params["ref_date"])
        return model
