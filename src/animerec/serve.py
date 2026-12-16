"""Online serving: MAL username -> list -> candidates -> ranker -> re-rank -> recommendations.

:class:`Pipeline` loads whatever offline artifacts exist (see the data layout in
``docs/DESIGN.md``) and skips missing stages with a warning, so it works at every
point of the build: catalogue only (seasonal popular), plus baselines, plus two-tower,
plus ranker.

Ranker features are built from the *training-time* ``item_stats`` (no train/serve
skew), and when the ranker is active every candidate source is built exactly as it
was for ranker training (``seasonal_popular`` from the split's ``item_stats`` as of the
cutoff, ``content`` from the item features, ``franchise_next`` with the split's global
mean). The live catalogue (``anime.parquet``) is used only for the non-ranker paths
(rank fusion and the cold-start fallback's seasonal popularity), filters and display.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from animerec.candidates import generate_candidates
from animerec.config import Config
from animerec.data.schema import API_STATUS, Status, grade, shrunk_user_mean
from animerec.models.base import Recommender, UserHistory
from animerec.rerank import ItemLookup, RerankConfig, normalize_rows, rerank_with_lookup

if TYPE_CHECKING:  # pragma: no cover
    from animerec.mal_api import MalClient

logger = logging.getLogger(__name__)

# Source names that are not personalised (used for reasons and the fallback).
POPULAR_SOURCES = frozenset({"seasonal_popular", "most_popular", "popular"})
FALLBACK_SOURCES = ("seasonal_popular", "popular", "content")
RRF_K = 60.0  # reciprocal-rank-fusion constant when no ranker is available
VALID_STATUSES = frozenset(int(s) for s in Status)

CandidateFn = Callable[..., pd.DataFrame]
FeatureFn = Callable[..., pd.DataFrame]  # same signature as ranker.build_features

# Fallback reasons stored in Recommendations.fallback
FALLBACK_PRIVATE = "private_list"
FALLBACK_NOT_FOUND = "user_not_found"
FALLBACK_FEW_RATINGS = "too_few_ratings"
FALLBACK_NO_MODEL = "no_personal_model"


@dataclass
class Recommendations:
    """Result of one request.

    ``items``: anime_id, title, score, sources (comma-separated candidate sources), reason,
    item_idx — best first. ``ptw_shelf``: anime_id, title, score, item_idx from the user's
    plan-to-watch. ``fallback`` names the cold-start fallback used, or None for the
    personalised path. ``stats`` holds history-mapping stats and pipeline diagnostics.
    """

    items: pd.DataFrame
    ptw_shelf: pd.DataFrame
    fallback: str | None = None
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """JSON-serialisable view."""

        def records(df: pd.DataFrame) -> list[dict]:
            out = df.astype(object).where(df.notna(), None)
            return out.to_dict(orient="records")

        return {
            "items": records(self.items),
            "ptw_shelf": records(self.ptw_shelf),
            "fallback": self.fallback,
            "stats": _jsonable(self.stats),
        }


# ---------------------------------------------------------------------------
# Score fusion and a catalogue popularity source
# ---------------------------------------------------------------------------
def rrf_score(cands: pd.DataFrame, source_names: Sequence[str]) -> np.ndarray:
    """Reciprocal-rank fusion over the sources that retrieved each candidate."""
    total = np.zeros(len(cands), dtype=np.float64)
    for s in source_names:
        col = f"{s}_score"
        if col not in cands.columns:
            continue
        hit = cands[col].notna().to_numpy()
        ranks = cands[f"{s}_rank"].to_numpy(dtype=np.float64)
        total += np.where(hit, 1.0 / (RRF_K + ranks), 0.0)
    return total


class CataloguePopular:
    """Popularity from the live catalogue (``num_list_users``): last-resort, display-only source.

    Used only when ``SeasonalPopular`` is unavailable; never a training feature.
    """

    name = "popular"

    def __init__(self, items: pd.DataFrame, anime: pd.DataFrame) -> None:
        n = int(items["item_idx"].max()) + 1 if len(items) else 0
        pop = items[["item_idx", "anime_id"]].merge(anime[["anime_id", "num_list_users"]], on="anime_id", how="left")
        self._scores = np.full(n, -np.inf, dtype=np.float32)
        vals = pop["num_list_users"].fillna(0).to_numpy(dtype=np.float64)
        self._scores[pop["item_idx"].to_numpy(dtype=np.int64)] = np.log1p(np.maximum(vals, 0)).astype(np.float32)

    def fit(self, data: Any) -> CataloguePopular:
        return self

    def score(self, histories: list[UserHistory]) -> np.ndarray:
        return np.tile(self._scores, (len(histories), 1))

    def save(self, path: str) -> None:  # pragma: no cover - built from the catalogue, nothing to save
        raise NotImplementedError

    @classmethod
    def load(cls, path: str) -> CataloguePopular:  # pragma: no cover
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class Pipeline:
    """Serving pipeline. Build with :meth:`load` (artifacts on disk) or directly (tests).

    Parameters
    ----------
    cfg: full config (``rerank``, ``serve``, ``candidates`` sections are read).
    items: item index table (``item_idx``, ``anime_id``, optionally ``recommendable``...).
    anime: live catalogue (titles, filters, live popularity).
    sources: personalised candidate sources by name (the set the ranker was trained on).
    fallback_sources: non-personal / content sources for the cold-start fallback
        (``seasonal_popular`` or ``popular``, and ``content``).
    ranker: object with ``predict(X)`` and ``feature_names``; optional.
    candidate_fn / feature_fn: injection points (tests); default to
        ``candidates.generate_candidates`` and ``ranker.build_features`` (with a cached ``FeatureContext``).
    """

    def __init__(
        self,
        cfg: Config | Mapping[str, Any],
        items: pd.DataFrame,
        anime: pd.DataFrame | None,
        *,
        item_stats: pd.DataFrame | None = None,
        meta: dict | None = None,
        franchises: pd.DataFrame | None = None,
        features: Any = None,
        item_vectors: np.ndarray | None = None,
        sources: Mapping[str, Recommender] | None = None,
        fallback_sources: Mapping[str, Recommender] | None = None,
        ranker: Any = None,
        rerank_cfg: RerankConfig | None = None,
        candidate_fn: CandidateFn | None = None,
        feature_fn: FeatureFn | None = None,
        ref_ts: pd.Timestamp | None = None,
        loaded: dict | None = None,
    ) -> None:
        self.cfg = cfg
        self.items = items.sort_values("item_idx").reset_index(drop=True)
        self.anime = anime
        self.item_stats = item_stats
        self.meta = dict(meta or {})
        self.franchises = franchises
        self.features = features
        self.sources: dict[str, Recommender] = dict(sources or {})
        self.fallback_sources: dict[str, Recommender] = dict(fallback_sources or {})
        self.ranker = ranker
        self.rerank_cfg = rerank_cfg or RerankConfig.from_config(cfg)
        self.ref_ts = ref_ts
        self.loaded = dict(loaded or {})
        self.lookup = ItemLookup.build(self.items, anime, franchises)
        self.n_items = self.lookup.n_items
        self.item_vectors = _validated_vectors(item_vectors, self.n_items)
        self._sim_vectors = self.item_vectors if self.item_vectors is not None else _content_vectors(features)
        self._candidate_fn = candidate_fn
        self._feature_fn = feature_fn
        self._feature_context: Any = None
        self.global_mean = float(self.meta.get("global_mean", 7.0))
        serve = cfg.get("serve", {}) if isinstance(cfg, Mapping) else {}
        cands = cfg.get("candidates", {}) if isinstance(cfg, Mapping) else {}
        self.min_rated = int(serve.get("min_rated_for_personal", 5))
        self.per_source = int(cands.get("per_source", 300))
        self._titles = self._title_array()
        self._by_anime_id = pd.Series(
            self.items["item_idx"].to_numpy(dtype=np.int64), index=self.items["anime_id"].to_numpy(dtype=np.int64)
        )
        self._by_anime_id = self._by_anime_id[~self._by_anime_id.index.duplicated()]

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, cfg: Config, *, device: str = "cpu") -> Pipeline:
        """Load every artifact that exists; missing stages are skipped with a warning.

        Needs at least the item index (``split/item_index.parquet``) or the catalogue
        (``anime.parquet``, from which the index is derived as the split would).
        """
        processed, artifacts, split_dir = cfg.path("processed"), cfg.path("artifacts"), cfg.path("split")
        loaded: dict[str, str] = {}

        anime = _read_parquet(processed / "anime.parquet")
        relations = _read_parquet(processed / "relations.parquet")
        if anime is not None and relations is not None and "relation_type" in relations.columns:
            # MAL lists the original under "full_story" on a recap's page
            recap_ids = relations.loc[relations["relation_type"] == "full_story", "anime_id"].unique()
            anime = anime.assign(is_recap=anime["anime_id"].isin(recap_ids))
        split = None
        if (split_dir / "item_index.parquet").exists():
            split = _try("split", loaded, lambda: _load_split(split_dir))
        if split is not None:
            items, item_stats, meta = split.items, split.item_stats, split.meta
        elif anime is not None:
            logger.warning("no split at %s: deriving the item index from anime.parquet (no ranker)", split_dir)
            ids = np.sort(anime["anime_id"].unique())
            items = pd.DataFrame({"item_idx": np.arange(len(ids), dtype=np.int32), "anime_id": ids.astype(np.int32)})
            item_stats, meta = None, {}
        else:
            raise FileNotFoundError(
                f"Neither {split_dir / 'item_index.parquet'} nor {processed / 'anime.parquet'} "
                "exists; run `animerec sweep-catalogue` and `animerec build-split` first."
            )
        if anime is None:
            logger.warning("anime.parquet missing: no titles, filters or seasonal source")

        franchises = None
        if (processed / "franchises.parquet").exists():
            franchises = _try("franchises", loaded, lambda: _load_franchises(processed))
        else:
            _skip("franchises", loaded, "franchises.parquet missing (run build-franchises)")

        features = None
        if (artifacts / "item_features.npz").exists():
            features = _try("item_features", loaded, lambda: _load_item_features(artifacts / "item_features.npz"))
        else:
            _skip("item_features", loaded, "item_features.npz missing (run build-features)")

        sources: dict[str, Recommender] = {}
        wanted = list(
            cfg.section("candidates").get("sources", ["ease", "two_tower", "seasonal_popular", "franchise_next"])
        )
        now = pd.Timestamp.now(tz="UTC")
        live_pop: Recommender | None = None
        if anime is not None:
            live_pop = _try("seasonal_popular", loaded, lambda: _seasonal_from_live(items, anime, now))
        # The ranker was trained on SeasonalPopular fitted on the split (train rows as of the
        # cutoff); the live variant (log1p num_list_users, window anchored at now) has another
        # scale and item set, so it must not feed the ranker's seasonal_popular_* features.
        split_pop: Recommender | None = None
        if split is not None and "seasonal_popular" in wanted:
            split_pop = _try("seasonal_popular_asof_cutoff", loaded, lambda: _seasonal_from_split(split))
        global_mean = float(meta.get("global_mean", 7.0))
        for name in wanted:
            src: Recommender | None = None
            if name == "ease":
                src = _try_path("ease", loaded, artifacts / "ease.npz", _load_ease)
            elif name == "itemknn":
                src = _try_path("itemknn", loaded, artifacts / "itemknn.npz", _load_itemknn)
            elif name == "two_tower":
                if features is None:
                    _skip("two_tower", loaded, "needs item_features")
                else:
                    src = _try_path(
                        "two_tower", loaded, artifacts / "two_tower", lambda p: _load_two_tower(p, features, device)
                    )
            elif name == "seasonal_popular":
                src = split_pop if split_pop is not None else live_pop
            elif name == "franchise_next":
                if franchises is None:
                    _skip("franchise_next", loaded, "needs franchises")
                else:
                    src = _try("franchise_next", loaded, lambda: _franchise_next(franchises, items, global_mean))
            elif name == "content":
                pass  # built below, once the item vectors are known
            else:
                _skip(name, loaded, "unknown source name")
            if src is not None:
                sources[name] = src

        item_vectors = None
        if (artifacts / "item_vectors.npy").exists():
            item_vectors = _try("item_vectors", loaded, lambda: np.load(artifacts / "item_vectors.npy"))
        elif "two_tower" in sources:
            item_vectors = _try("item_vectors", loaded, lambda: sources["two_tower"].item_vectors())  # type: ignore[attr-defined]
        content = None
        if features is not None or item_vectors is not None:
            content = _try("content", loaded, lambda: _content_similarity(features, item_vectors, global_mean))
        if "content" in wanted:
            # as a ranker source, content must be built as in training (build_offline_models: item
            # features only); the two-tower item-vector variant is kept for the fallback
            personal_content = content
            if features is not None and item_vectors is not None:
                personal_content = _try(
                    "content_source", loaded, lambda: _content_similarity(features, None, global_mean)
                )
            if personal_content is not None:
                sources["content"] = personal_content

        fallback: dict[str, Recommender] = {}
        if live_pop is not None:
            fallback["seasonal_popular"] = live_pop
        elif anime is not None and "num_list_users" in anime.columns:
            fallback["popular"] = CataloguePopular(items, anime)
        if content is not None:
            fallback["content"] = content

        ranker = None
        if (artifacts / "ranker").exists():
            if split is None or features is None:
                _skip("ranker", loaded, "needs the split's item_stats and item_features")
            else:
                ranker = _try("ranker", loaded, lambda: _load_ranker(artifacts / "ranker"))
        else:
            _skip("ranker", loaded, "artifacts/ranker missing (run train-ranker); using rank fusion")
        if ranker is not None:
            missing = [s for s in wanted if s not in sources]
            if "seasonal_popular" in sources and sources["seasonal_popular"] is not split_pop:
                missing.append("seasonal_popular (as of the cutoff)")
            if missing:
                logger.warning("ranker disabled: it was trained with sources %s that are not loaded", missing)
                loaded["ranker"] = f"skipped: sources {missing} missing"
                ranker = None

        if ranker is None and live_pop is not None and "seasonal_popular" in sources:
            sources["seasonal_popular"] = live_pop  # rank fusion only: the fresh live variant is better
        logger.info(
            "pipeline loaded: sources=%s fallback=%s ranker=%s", list(sources), list(fallback), ranker is not None
        )
        return cls(
            cfg,
            items,
            anime,
            item_stats=item_stats,
            meta=meta,
            franchises=franchises,
            features=features,
            item_vectors=item_vectors,
            sources=sources,
            fallback_sources=fallback,
            ranker=ranker,
            loaded=loaded,
        )

    def titles(self, item_idx: np.ndarray | Sequence[int]) -> list[str]:
        """Display titles for item indices."""
        return [str(t) for t in self._titles[np.asarray(item_idx, dtype=np.int64)]]

    # ------------------------------------------------------------------ input mapping
    def history_from_api_list(self, entries: list[dict]) -> tuple[UserHistory, dict]:
        """Map a MAL API list (``MalClient.get_user_animelist``) to a :class:`UserHistory`.

        Entries are ordered by ``updated_at`` (oldest first, unknown first), duplicates keep
        the most recent. Anime missing from the item index are skipped and counted.
        """
        stats: dict[str, Any] = {
            "n_entries": len(entries),
            "n_mapped": 0,
            "n_unknown": 0,
            "unknown_anime_ids": [],
            "n_bad_status": 0,
            "n_rated": 0,
            "n_ptw": 0,
        }
        if not entries:
            return UserHistory(np.empty(0, np.int32), np.empty(0, np.int8), np.empty(0, np.int8)), stats
        df = pd.DataFrame(entries)
        for col, default in (("score", 0), ("updated_at", None)):
            if col not in df.columns:
                df[col] = default
        df["status"] = df["status"].map(_status_code)
        bad = df["status"].isna()
        stats["n_bad_status"] = int(bad.sum())
        df = df[~bad]
        df["anime_id"] = pd.to_numeric(df["anime_id"], errors="coerce")
        df = df.dropna(subset=["anime_id"])
        df["updated_at"] = pd.to_datetime(df["updated_at"], utc=True, errors="coerce")
        df = df.sort_values("updated_at", kind="stable", na_position="first")
        df = df.drop_duplicates("anime_id", keep="last")
        item = df["anime_id"].astype(np.int64).map(self._by_anime_id)
        unknown = item.isna().to_numpy()
        stats["n_unknown"] = int(unknown.sum())
        stats["unknown_anime_ids"] = df.loc[unknown, "anime_id"].astype(int).head(20).tolist()
        df, item = df[~unknown], item[~unknown]
        score = pd.to_numeric(df["score"], errors="coerce").fillna(0).clip(0, 10).to_numpy(dtype=np.int8)
        status = df["status"].to_numpy(dtype=np.int8)
        history = UserHistory(item.to_numpy(dtype=np.int32), status, score)
        stats["n_mapped"] = len(history)
        stats["n_rated"] = int((score > 0).sum())
        stats["n_ptw"] = int((status == int(Status.PLAN_TO_WATCH)).sum())
        if stats["n_unknown"]:
            logger.info(
                "%d list entries are not in the item index (e.g. %s)",
                stats["n_unknown"],
                stats["unknown_anime_ids"][:5],
            )
        return history, stats

    # ------------------------------------------------------------------ recommending
    def recommend(self, history: UserHistory, top_n: int | None = None) -> Recommendations:
        """Personalised recommendations (falls back only if no personal source is loaded)."""
        personal = {k: v for k, v in self.sources.items() if k not in POPULAR_SOURCES}
        if not personal:
            return self.recommend_fallback(history, FALLBACK_NO_MODEL, top_n=top_n)
        t0 = time.perf_counter()
        cfg = self.rerank_cfg.with_top_n(top_n)
        mask = ~self.lookup.allowed(cfg)
        cands = self._candidates(history, self.sources, mask)
        used_ranker = False
        scores = None
        if self.ranker is not None and len(cands):
            scores = self._ranker_scores(cands, history)
            used_ranker = scores is not None
        if scores is None:
            scores = rrf_score(cands, list(self.sources))
        result = self._finish(history, cands, scores, list(self.sources), cfg, fallback=None)
        result.stats.update(
            n_candidates=int(len(cands)),
            ranker=used_ranker,
            sources=list(self.sources),
            seconds=round(time.perf_counter() - t0, 4),
        )
        return result

    def recommend_fallback(self, history: UserHistory, reason: str, top_n: int | None = None) -> Recommendations:
        """Cold-start path: seasonal popular + content similarity, fused by rank."""
        t0 = time.perf_counter()
        cfg = self.rerank_cfg.with_top_n(top_n)
        sources = {
            k: v
            for k, v in self.fallback_sources.items()
            if k != "content" or (history is not None and len(history) > 0)
        }
        if not sources and self.anime is not None and "num_list_users" in self.anime.columns:
            sources = {"popular": CataloguePopular(self.items, self.anime)}
        mask = ~self.lookup.allowed(cfg)
        cands = self._candidates(history, sources, mask)
        scores = rrf_score(cands, list(sources))
        result = self._finish(history, cands, scores, list(sources), cfg, fallback=reason)
        result.stats.update(
            n_candidates=int(len(cands)),
            ranker=False,
            sources=list(sources),
            seconds=round(time.perf_counter() - t0, 4),
        )
        return result

    def recommend_username(
        self, username: str, client: MalClient | None = None, top_n: int | None = None
    ) -> Recommendations:
        """Fetch a public MAL list and recommend; private/unknown/sparse lists use the fallback.

        ``Throttled`` and other API errors propagate to the caller.
        """
        from animerec.mal_api import MalClient, PrivateList, UserNotFound

        if client is None:
            client = MalClient.from_config(self.cfg)  # type: ignore[arg-type]
        empty = UserHistory(np.empty(0, np.int32), np.empty(0, np.int8), np.empty(0, np.int8))
        try:
            entries = client.get_user_animelist(username)
        except PrivateList:
            logger.info("list of %r is private: using the fallback", username)
            rec = self.recommend_fallback(empty, FALLBACK_PRIVATE, top_n=top_n)
            rec.stats["username"] = username
            return rec
        except UserNotFound:
            logger.info("user %r not found: using the fallback", username)
            rec = self.recommend_fallback(empty, FALLBACK_NOT_FOUND, top_n=top_n)
            rec.stats["username"] = username
            return rec
        history, hstats = self.history_from_api_list(entries)
        if hstats["n_rated"] < self.min_rated:
            rec = self.recommend_fallback(history, FALLBACK_FEW_RATINGS, top_n=top_n)
        else:
            rec = self.recommend(history, top_n=top_n)
        rec.stats["history"] = hstats
        rec.stats["username"] = username
        return rec

    # ------------------------------------------------------------------ internals
    def _candidates(self, history: UserHistory, sources: Mapping[str, Recommender], mask: np.ndarray) -> pd.DataFrame:
        fn = self._candidate_fn or generate_candidates
        return fn([history], dict(sources), self.per_source, mask=mask)

    def _ranker_scores(self, cands: pd.DataFrame, history: UserHistory) -> np.ndarray | None:
        ref_ts = self.ref_ts or pd.Timestamp.now(tz="UTC")
        try:
            if self._feature_fn is not None:
                X = self._feature_fn(
                    cands,
                    [history],
                    self.items,
                    self.item_stats,
                    self.features,
                    self.franchises,
                    self.global_mean,
                    ref_ts,
                )
            else:
                from animerec.ranker import FeatureContext, build_features

                if self._feature_context is None:  # item-side arrays: built once per process
                    self._feature_context = FeatureContext.build(
                        self.items, self.item_stats, self.features, self.franchises, ref_ts
                    )
                X = build_features(
                    cands,
                    [history],
                    self.items,
                    self.item_stats,
                    self.features,
                    self.franchises,
                    self.global_mean,
                    ref_ts,
                    context=self._feature_context,
                )
        except Exception:  # noqa: BLE001 - serving degrades to rank fusion rather than failing
            logger.exception("ranker feature build failed; using rank fusion")
            return None
        if len(X) != len(cands):
            logger.warning("feature frame has %d rows for %d candidates; using rank fusion", len(X), len(cands))
            return None
        names = list(getattr(self.ranker, "feature_names", []) or [])
        missing = [c for c in names if c not in X.columns]
        if missing:
            logger.warning("ranker features missing at serving time %s; using rank fusion", missing[:10])
            return None
        return np.asarray(self.ranker.predict(X[names] if names else X), dtype=np.float64)

    def _ptw_scores(self, history: UserHistory, ptw: np.ndarray, sources: Sequence[str]) -> np.ndarray:
        """Scores for plan-to-watch items (they are masked out of candidate generation)."""
        out = np.full(len(ptw), np.nan)
        pool = {**self.fallback_sources, **self.sources}
        for name in ("two_tower", "ease", "itemknn", "content", *sources):
            src = pool.get(name)
            if src is None or name in POPULAR_SOURCES or name == "franchise_next":
                continue
            row = np.asarray(src.score([history]), dtype=np.float64)[0, ptw]
            return np.where(np.isfinite(row), row, np.nan)
        return out

    def _finish(
        self,
        history: UserHistory,
        cands: pd.DataFrame,
        scores: np.ndarray,
        source_names: list[str],
        cfg: RerankConfig,
        fallback: str | None,
    ) -> Recommendations:
        ranked = pd.DataFrame(
            {"item_idx": cands["item_idx"].to_numpy(dtype=np.int64), "score": np.asarray(scores, dtype=np.float64)}
        )
        ranked["sources"] = _source_labels(cands, source_names)
        ranked = ranked.sort_values("score", ascending=False, kind="stable")
        hist_idx = history.item_idx.astype(np.int64)
        ptw = np.unique(hist_idx[history.status == int(Status.PLAN_TO_WATCH)])
        if len(ptw):
            ranked = pd.concat(
                [
                    ranked,
                    pd.DataFrame(
                        {
                            "item_idx": ptw,
                            "score": self._ptw_scores(history, ptw, source_names),
                            "sources": "plan_to_watch",
                        }
                    ),
                ],
                ignore_index=True,
            )
        main, shelf = rerank_with_lookup(history, ranked, self.lookup, self.item_vectors, cfg)
        items = main.assign(title=self._titles[main["item_idx"].to_numpy(dtype=np.int64)])
        items["reason"] = self._reasons(history, main)
        items = items[["anime_id", "title", "score", "sources", "reason", "item_idx"]].reset_index(drop=True)
        shelf = shelf.assign(title=self._titles[shelf["item_idx"].to_numpy(dtype=np.int64)])
        shelf = shelf[["anime_id", "title", "score", "item_idx"]].reset_index(drop=True)
        n_rated = int((history.score > 0).sum()) if history is not None else 0
        stats = {
            "n_history": len(history),
            "n_rated": n_rated,
            "loaded": dict(self.loaded),
            "n_replaced_by_sequel_gate": int((main["replaced_from"] >= 0).sum()),
        }
        return Recommendations(items=items, ptw_shelf=shelf, fallback=fallback, stats=stats)

    def _reasons(self, history: UserHistory, main: pd.DataFrame) -> list[str]:
        """One human-readable reason per recommended item.

        Precedence: franchise reasons ("next in franchise (after X)", "earlier entry in the
        franchise of X", "start of the franchise of X" for a sequel-gate swap), then
        "popular this season" for items only popular sources retrieved, then
        "because you liked X" (most similar liked history item), then generic.
        """
        n = len(main)
        if n == 0:
            return []
        idx = main["item_idx"].to_numpy(dtype=np.int64)
        replaced_from = main["replaced_from"].to_numpy(dtype=np.int64)
        started = main["franchise_started"].to_numpy(dtype=bool)
        srcs = main["sources"].fillna("").astype(str).str.split(",")
        from_franchise_src = srcs.map(lambda s: "franchise_next" in s).to_numpy(dtype=bool)
        popular_only = srcs.map(lambda s: bool(s) and all(x in POPULAR_SOURCES for x in s if x)).to_numpy(dtype=bool)
        popular_any = srcs.map(lambda s: any(x in POPULAR_SOURCES for x in s)).to_numpy(dtype=bool)
        liked_title = self._because_liked(history, idx)
        anchor = self._franchise_anchor(history, idx)
        reasons: list[str] = []
        for i in range(n):
            if started[i] and anchor[i] is not None:
                title, anchor_order = anchor[i]
                if self.lookup.order[idx[i]] > anchor_order:
                    reasons.append(f"next in franchise (after {title})")
                else:
                    reasons.append(f"earlier entry in the franchise of {title}")
            elif replaced_from[i] >= 0:
                reasons.append(f"start of the franchise of {self._titles[replaced_from[i]]}")
            elif started[i] or from_franchise_src[i]:
                reasons.append("next in franchise")
            elif popular_only[i]:
                reasons.append("popular this season")
            elif liked_title[i]:
                reasons.append(f"because you liked {liked_title[i]}")
            elif popular_any[i]:
                reasons.append("popular this season")
            else:
                reasons.append("matches your list")
        return reasons

    def _because_liked(self, history: UserHistory, rec_idx: np.ndarray) -> list[str | None]:
        """Title of the liked history item most similar to each recommendation (None if unknown)."""
        out: list[str | None] = [None] * len(rec_idx)
        if self._sim_vectors is None or history is None or len(history) == 0:
            return out
        liked = _liked_items(history, self.global_mean)
        liked = liked[(liked >= 0) & (liked < self._sim_vectors.shape[0])]
        if not len(liked):
            return out
        sims = self._sim_vectors[rec_idx] @ self._sim_vectors[liked].T  # [n_rec, n_liked], small
        best = sims.argmax(axis=1)
        ok = sims[np.arange(len(rec_idx)), best] > 0
        titles = self._titles[liked[best]]
        return [str(t) if o else None for t, o in zip(titles, ok, strict=True)]

    def _franchise_anchor(self, history: UserHistory, rec_idx: np.ndarray) -> list[tuple[str, int] | None]:
        """(title, order) of the latest-ordered entry the user watched in each recommendation's franchise."""
        out: list[tuple[str, int] | None] = [None] * len(rec_idx)
        if history is None or len(history) == 0:
            return out
        h = history.item_idx.astype(np.int64)
        seen = h[np.isin(history.status, [int(Status.COMPLETED), int(Status.WATCHING)]) & (h >= 0) & (h < self.n_items)]
        seen = seen[self.lookup.has_franchise[seen]]
        if not len(seen):
            return out
        fr, order = self.lookup.franchise, self.lookup.order
        df = pd.DataFrame({"f": fr[seen], "order": order[seen], "item": seen})
        df = df.sort_values(["f", "order"], kind="stable").drop_duplicates("f", keep="last")
        anchor = dict(zip(df["f"].tolist(), df["item"].tolist(), strict=True))
        for i, f in enumerate(fr[rec_idx].tolist()):
            item = anchor.get(f)
            if item is not None:
                out[i] = (str(self._titles[item]), int(order[item]))
        return out

    def _title_array(self) -> np.ndarray:
        titles = np.array([f"anime {a}" for a in self.lookup.anime_id], dtype=object)
        if self.anime is not None and "title" in self.anime.columns:
            t = self.items[["item_idx", "anime_id"]].merge(
                self.anime[["anime_id", "title"]].drop_duplicates("anime_id"), on="anime_id", how="left"
            )
            ok = t["title"].notna().to_numpy()
            titles[t["item_idx"].to_numpy(dtype=np.int64)[ok]] = t["title"].to_numpy(dtype=object)[ok]
        return titles


# ---------------------------------------------------------------------------
# Module helpers
# ---------------------------------------------------------------------------
def _status_code(value: Any) -> float:
    """Canonical status code from an int code or an API string; NaN if unknown."""
    if isinstance(value, str):
        code = API_STATUS.get(value.strip().lower())
        if code is None and value.strip().isdigit():
            code = int(value.strip())
        return float(int(code)) if code is not None and int(code) in VALID_STATUSES else np.nan
    try:
        code = int(value)
    except (TypeError, ValueError):
        return np.nan
    return float(code) if code in VALID_STATUSES else np.nan


def _liked_items(history: UserHistory, global_mean: float) -> np.ndarray:
    """History items the user liked (grade >= 2), else weak positives (grade >= 1), most recent first."""
    scored = history.score > 0
    mean = shrunk_user_mean(
        np.array([history.score[scored].astype(np.float64).sum()]), np.array([float(scored.sum())]), global_mean
    )[0]
    g = grade(history.score, history.status, np.full(len(history), mean, dtype=np.float32))
    for threshold in (2, 1):
        sel = history.item_idx[g >= threshold].astype(np.int64)[::-1]
        if len(sel):
            return sel[:500]
    return np.empty(0, dtype=np.int64)


def _source_labels(cands: pd.DataFrame, source_names: Sequence[str]) -> np.ndarray:
    """Comma-separated names of the sources that retrieved each candidate."""
    labels = np.full(len(cands), "", dtype=object)
    for s in source_names:
        col = f"{s}_score"
        if col not in cands.columns:
            continue
        hit = cands[col].notna().to_numpy()
        labels[hit] = np.where(labels[hit] == "", s, labels[hit] + "," + s)
    return labels


def _validated_vectors(vectors: np.ndarray | None, n_items: int) -> np.ndarray | None:
    if vectors is None:
        return None
    v = np.asarray(vectors, dtype=np.float32)
    if v.ndim != 2 or v.shape[0] != n_items:
        logger.warning("item_vectors shape %s does not match %d items; ignored", v.shape, n_items)
        return None
    return normalize_rows(v)


def _content_vectors(features: Any) -> np.ndarray | None:
    """Dense genre multi-hot + text embedding vectors (L2-normalised) from ItemFeatures, for reasons."""
    if features is None:
        return None
    try:
        genre_idx = np.asarray(features.genre_idx, dtype=np.int64)
        n = genre_idx.shape[0]
        n_genres = int(genre_idx.max()) + 1 if genre_idx.size else 1
        multi = np.zeros((n, n_genres), dtype=np.float32)
        rows = np.repeat(np.arange(n), genre_idx.shape[1])
        multi[rows, genre_idx.ravel()] = 1.0
        multi[:, 0] = 0.0  # padding
        parts = [multi]
        text = getattr(features, "text", None)
        if text is not None and np.any(text):
            parts.append(normalize_rows(np.asarray(text, dtype=np.float32)))
        return normalize_rows(np.hstack(parts))
    except Exception:  # noqa: BLE001 - reasons are best-effort
        logger.warning("could not build content vectors from item features", exc_info=True)
        return None


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (pd.Timestamp, Path)):
        return str(obj)
    return obj


def _skip(name: str, loaded: dict, why: str) -> None:
    logger.warning("serving without %s: %s", name, why)
    loaded[name] = f"skipped: {why}"


def _try(name: str, loaded: dict, fn: Callable[[], Any]) -> Any:
    """Run a loader; on failure log a warning and return None (serving degrades, never crashes on load)."""
    try:
        out = fn()
    except Exception as exc:  # noqa: BLE001
        _skip(name, loaded, f"{type(exc).__name__}: {exc}")
        return None
    loaded[name] = "ok"
    return out


def _try_path(name: str, loaded: dict, path: Path, fn: Callable[[Path], Any]) -> Any:
    if not path.exists():
        _skip(name, loaded, f"{path.name} missing")
        return None
    return _try(name, loaded, lambda: fn(path))


def _read_parquet(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


# Lazy imports of other owners' modules (keeps this module importable while they are built).
def _load_split(split_dir: Path) -> Any:
    from animerec.data.splits import load_split

    return load_split(split_dir)


def _load_franchises(processed: Path) -> pd.DataFrame:
    from animerec.data.franchise import load_franchises

    return load_franchises(processed)


def _load_item_features(path: Path) -> Any:
    from animerec.data.features import ItemFeatures

    return ItemFeatures.load(path)


def _load_ease(path: Path) -> Recommender:
    from animerec.models.ease import EASE

    return EASE.load(str(path))


def _load_itemknn(path: Path) -> Recommender:
    from animerec.models.itemknn import ItemKNN

    return ItemKNN.load(str(path))


def _load_two_tower(path: Path, features: Any, device: str) -> Recommender:
    from animerec.models.two_tower import TwoTowerRecommender

    return TwoTowerRecommender.load(str(path), features, device=device)


def _seasonal_from_live(items: pd.DataFrame, anime: pd.DataFrame, ref: pd.Timestamp) -> Recommender:
    from animerec.models.popularity import SeasonalPopular

    return SeasonalPopular.from_live(items, anime, ref)


def _seasonal_from_split(split: Any) -> Recommender:
    from animerec.models.popularity import SeasonalPopular

    return SeasonalPopular.from_split_stats(split.items, split.item_stats, split.meta)


def _franchise_next(franchises: pd.DataFrame, items: pd.DataFrame, global_mean: float) -> Recommender:
    """FranchiseNext with the split's global mean, as ``FranchiseNext(...).fit(train_data)`` sets it offline."""
    from animerec.candidates import FranchiseNext

    return FranchiseNext(franchises, items, global_mean=global_mean)


def _content_similarity(features: Any, item_vectors: np.ndarray | None, global_mean: float) -> Recommender:
    from animerec.candidates import ContentSimilarity

    return ContentSimilarity(features, item_vectors=item_vectors, global_mean=global_mean)


def _load_ranker(path: Path) -> Any:
    from animerec.ranker import Ranker

    return Ranker.load(str(path))
