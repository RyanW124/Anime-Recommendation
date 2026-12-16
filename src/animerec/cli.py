"""``animerec`` command line: every pipeline stage, plus ``recommend`` and an offline ``demo``.

Each command is a thin wrapper that delegates to the module owning that stage. The
``run_*`` functions are importable so the demo (and notebooks) can chain them.

Typical order for the real dump::

    animerec inspect-raw data/raw/<dump>.parquet     # then fill in [ingest] in your config
    animerec ingest
    animerec sweep-catalogue --ids-from-interactions  # long, resumable, rate-limited
    animerec build-franchises
    animerec build-split
    animerec embed-text                               # optional (sentence-transformers)
    animerec build-features
    animerec train-baselines
    animerec train-two-tower
    animerec train-ranker
    animerec evaluate
    animerec recommend <username>
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from animerec.config import Config, load_config
from animerec.data.synthetic import SYNTHETIC_INGEST

logger = logging.getLogger("animerec.cli")

# Everything the evaluate command knows how to build, in display order.
ALL_MODELS = ("most_popular", "seasonal_popular", "itemknn", "ease", "two_tower", "content", "franchise_next", "ranked")
# Default models for the cold-start evaluation (each is refitted on the cold split).
COLD_MODELS = ("most_popular", "seasonal_popular", "ease", "two_tower", "content", "ranked")
DEFAULT_TEXT_DIM = 384
DEMO_COLD_SEASONS = 4
DEMO_CONFIG_NAME = "demo.toml"

# Fast settings for the synthetic demo (based on tests/conftest.py TINY_OVERRIDES; CPU only). The
# two-tower gets more epochs, a higher learning rate and a smaller validation k than the tests: with
# ~10 optimizer steps per epoch on the tiny data it sits on a popularity-only plateau (all user vectors
# nearly identical) for the first ~100 steps, and recall@100 of a 300-item catalogue is too coarse a
# signal for early stopping.
DEMO_OVERRIDES: dict[str, Any] = {
    "ingest": dict(SYNTHETIC_INGEST),
    "split": {"min_item_users": 5, "min_history": 3},
    "ease": {"l2": 50.0, "topk_prune": 50, "max_items": 1000, "device": "cpu"},
    "itemknn": {"neighbours": 50},
    "two_tower": {
        "dim": 16,
        "id_dim": 8,
        "text_dim": 8,
        "epochs": 30,
        "lr": 0.005,
        "patience": 10,
        "val_k": 20,
        "batch_users": 128,
        "max_history": 50,
        "cold_min_interactions": 5,
        "device": "cpu",
    },
    "candidates": {"per_source": 50},
    "ranker": {"n_estimators": 30, "num_leaves": 15, "early_stopping_rounds": 10, "candidates_per_user": 50},
    "rerank": {"top_n": 10},
    "eval": {"ks": [10, 50]},
}


class NoColdItems(RuntimeError):
    """The cold-start window holds no evaluable item."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def resolve_device(device: str | None) -> str:
    """``auto`` -> ``cuda`` when available, else ``cpu``."""
    if device in (None, "", "auto"):
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:  # pragma: no cover - torch is a dependency
            return "cpu"
    return str(device)


def _load_split(cfg: Config, split_dir: str | Path | None = None):
    from animerec.data.splits import load_split

    return load_split(Path(split_dir) if split_dir else cfg.path("split"))


def _load_anime(cfg: Config) -> pd.DataFrame:
    path = cfg.path("processed") / "anime.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `animerec sweep-catalogue` first")
    return pd.read_parquet(path)


def _load_franchises(cfg: Config) -> pd.DataFrame | None:
    from animerec.data.franchise import load_franchises

    if not (cfg.path("processed") / "franchises.parquet").exists():
        logger.warning("franchises.parquet missing: franchise features and sources are disabled")
        return None
    return load_franchises(cfg.path("processed"))


def _load_features(cfg: Config):
    from animerec.data.features import ItemFeatures

    path = cfg.path("artifacts") / "item_features.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `animerec build-features` first")
    return ItemFeatures.load(path)


def _franchise_of(items: pd.DataFrame, franchises: pd.DataFrame | None) -> np.ndarray | None:
    """item_idx -> franchise code (singletons get their own code), for franchise-collapsed recall."""
    if franchises is None:
        return None
    from animerec.rerank import ItemLookup

    return ItemLookup.build(items, None, franchises).franchise


def build_offline_models(
    cfg: Config,
    split,
    names: Sequence[str],
    *,
    device: str = "cpu",
    features=None,
    franchises: pd.DataFrame | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Fitted/loaded recommenders as of the split's cutoff (no live stats), by name.

    Popularity, content and franchise models are refitted from the split (cheap); the
    others load from ``artifacts/``. With ``strict=False`` unavailable models are skipped
    with a warning.

    The refitted models only need the split's ``item_stats``, items and meta (``n_list``,
    ``recent_pop`` -- the train rows in the 180 days before the cutoff -- and
    ``global_mean``), so ``train.parquet`` (tens of millions of rows at full scale) is not
    read: they get a train-data view without interaction rows, which yields the same fit.
    """
    from animerec.models.base import TrainData

    art = cfg.path("artifacts")
    out: dict[str, Any] = {}
    data = None

    def train_data():
        nonlocal data
        if data is None:
            empty = pd.DataFrame(
                {
                    "user_key": np.zeros(0, np.int32),
                    "item_idx": np.zeros(0, np.int64),
                    "status": np.zeros(0, np.int8),
                    "score": np.zeros(0, np.int8),
                    "updated_at": pd.Series([], dtype="datetime64[us, UTC]"),
                }
            )
            data = TrainData(
                interactions=empty,
                items=split.items,
                item_stats=split.item_stats,
                n_items=split.n_items,
                meta=dict(split.meta),
            )
        return data

    for name in names:
        try:
            if name == "most_popular":
                from animerec.models.popularity import MostPopular

                out[name] = MostPopular().fit(train_data())
            elif name == "seasonal_popular":
                from animerec.models.popularity import SeasonalPopular

                out[name] = SeasonalPopular().fit(train_data())
            elif name == "itemknn":
                from animerec.models.itemknn import ItemKNN

                out[name] = ItemKNN.load(str(_need(art / "itemknn.npz", "train-baselines")))
            elif name == "ease":
                from animerec.models.ease import EASE

                out[name] = EASE.load(str(_need(art / "ease.npz", "train-baselines")))
            elif name == "two_tower":
                from animerec.models.two_tower import TwoTowerRecommender

                feats = features if features is not None else _load_features(cfg)
                out[name] = TwoTowerRecommender.load(
                    str(_need(art / "two_tower", "train-two-tower")), feats, device=device
                )
            elif name == "content":
                from animerec.candidates import ContentSimilarity

                feats = features if features is not None else _load_features(cfg)
                out[name] = ContentSimilarity(feats).fit(train_data())
            elif name == "franchise_next":
                from animerec.candidates import FranchiseNext

                fr = franchises if franchises is not None else _load_franchises(cfg)
                if fr is None:
                    raise FileNotFoundError("franchises.parquet missing: run `animerec build-franchises`")
                out[name] = FranchiseNext(fr, split.items).fit(train_data())
            else:
                raise ValueError(f"unknown model {name!r}; known: {', '.join(ALL_MODELS)}")
        except (FileNotFoundError, ImportError) as exc:
            if strict:
                raise
            logger.warning("skipping %s: %s", name, exc)
    return out


# ---------------------------------------------------------------------------
# Artifact provenance: which split each trained artifact was built from
# ---------------------------------------------------------------------------
PROVENANCE_FILE = "provenance.json"
# split meta that identifies the training data (created_at is excluded: a deterministic
# rebuild with the same settings yields the same train rows)
FINGERPRINT_KEYS = ("mode", "cutoff", "seed", "cold_seasons", "n_items", "n_train_rows", "n_train_users")
# artifacts each evaluable model loads from artifacts/ (models not listed are refitted from the split)
MODEL_ARTIFACTS: dict[str, tuple[str, ...]] = {
    "itemknn": ("itemknn",),
    "ease": ("ease",),
    "two_tower": ("two_tower", "item_features"),
    "content": ("item_features",),
    "ranked": ("ranker", "item_features"),
}


def split_fingerprint(split) -> dict[str, Any]:
    """The split meta values that identify the train data an artifact was fitted on."""
    return {k: split.meta.get(k) for k in FINGERPRINT_KEYS}


def _read_provenance(cfg: Config) -> dict[str, dict]:
    path = cfg.path("artifacts") / PROVENANCE_FILE
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("unreadable %s; artifact provenance unknown", path)
        return {}


def record_provenance(cfg: Config, names: Sequence[str], split) -> None:
    """Record that artifacts ``names`` were just trained on ``split`` (``artifacts/provenance.json``)."""
    path = cfg.path("artifacts") / PROVENANCE_FILE
    prov = _read_provenance(cfg)
    entry = {
        **split_fingerprint(split),
        "split_dir": str(split.root),
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    prov.update({name: entry for name in names})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(prov, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def check_provenance(cfg: Config, artifact_names: Sequence[str], split) -> None:
    """Refuse to pair artifacts with a split other than the one they were trained on.

    Evaluating (or training the ranker on) a split whose train rows differ from an
    artifact's leaks: e.g. models trained on the regular split have seen the forced-cold
    items' rows of ``split_cold{N}``, and a later cutoff leaks post-cutoff rows. Artifacts
    without a provenance record (trained before it existed) only get a warning, unless the
    split is a forced-cold one, which no regular artifact can match.
    """
    prov = _read_provenance(cfg)
    want = split_fingerprint(split)
    for name in dict.fromkeys(artifact_names):
        entry = prov.get(name)
        if entry is None:
            if int(split.meta.get("cold_seasons") or 0) > 0:
                raise ValueError(
                    f"{split.root} is a forced-cold split (cold_seasons={split.meta['cold_seasons']}) but artifact "
                    f"{name!r} has no provenance record, so it was presumably trained on the regular split "
                    "and has seen the cold items. Use `animerec evaluate --cold-seasons N`, which refits "
                    "every model on the cold split."
                )
            logger.warning("artifact %r has no provenance record; cannot verify it was trained on %s", name, split.root)
            continue
        diff = {k: (entry.get(k), v) for k, v in want.items() if entry.get(k) != v}
        if diff:
            details = ", ".join(f"{k}: trained {a!r} vs split {b!r}" for k, (a, b) in diff.items())
            hint = (
                " For cold-start evaluation use `animerec evaluate --cold-seasons N`, which refits the "
                "models on the cold split."
                if int(split.meta.get("cold_seasons") or 0) > 0
                else " Retrain the artifact on this split (or evaluate the split it was trained on)."
            )
            raise ValueError(
                f"artifact {name!r} was trained on split {entry.get('split_dir')} which differs "
                f"from {split.root} ({details}).{hint}"
            )


def _artifacts_for(cfg: Config, names: Sequence[str]) -> list[str]:
    """Artifacts that evaluating ``names`` loads (the ranked pipeline also loads its sources)."""
    out: list[str] = []
    for name in names:
        out.extend(MODEL_ARTIFACTS.get(name, ()))
        if name == "ranked":
            for src in cfg.section("candidates").get("sources", []):
                out.extend(MODEL_ARTIFACTS.get(src, ()))
    return list(dict.fromkeys(out))


def _need(path: Path, command: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `animerec {command}` first")
    return path


# ---------------------------------------------------------------------------
# Stage runners (one per command)
# ---------------------------------------------------------------------------
def run_inspect_raw(path: str | Path, n: int = 5) -> str:
    from animerec.data.ingest import inspect_raw

    return inspect_raw(path, n=n)


def run_ingest(cfg: Config) -> dict:
    from animerec.data.ingest import ingest

    return ingest(cfg)


def run_sweep_catalogue(
    cfg: Config,
    *,
    max_items: int | None = None,
    details: bool = True,
    ids_from_interactions: bool = False,
    refresh_older_than_days: float | None = None,
) -> dict:
    from animerec.data.catalogue import sweep_catalogue
    from animerec.mal_api import MalClient

    anime_ids = None
    if ids_from_interactions:
        import duckdb

        path = cfg.path("processed") / "interactions.parquet"
        _need(path, "ingest")
        # most-listed first, so a partial sweep already covers most of the interactions
        anime_ids = (
            duckdb.sql(
                "SELECT anime_id FROM read_parquet(?) GROUP BY anime_id ORDER BY count(*) DESC, anime_id",
                params=[str(path)],
            )
            .fetchnumpy()["anime_id"]
            .astype(int)
            .tolist()
        )
        logger.info("sweeping %d anime ids from interactions.parquet", len(anime_ids))
    with MalClient.from_config(cfg) as client:
        max_age = None if refresh_older_than_days is None else float(refresh_older_than_days) * 86_400.0
        return sweep_catalogue(
            client,
            cfg.path("processed"),
            anime_ids=anime_ids,
            max_items=max_items,
            details=details,
            max_age_seconds=max_age,
        )


def run_build_franchises(cfg: Config) -> Path:
    from animerec.data.franchise import build_franchises, save_franchises

    processed = cfg.path("processed")
    relations = pd.read_parquet(_need(processed / "relations.parquet", "sweep-catalogue"))
    franchises = build_franchises(relations, _load_anime(cfg))
    path = save_franchises(franchises, processed)
    sizes = franchises.groupby("franchise_id").size()
    logger.info(
        "franchises: %d anime in %d franchises (%d with >1 entry)", len(franchises), len(sizes), int((sizes > 1).sum())
    )
    return path


def run_build_split(cfg: Config, cold_seasons: int = 0):
    from animerec.data.splits import build_split

    return build_split(cfg, cold_seasons=cold_seasons)


def run_embed_text(cfg: Config, device: str | None = None) -> Path:
    from animerec.data.features import embed_synopses

    split = _load_split(cfg)
    tt = cfg.section("two_tower")
    path = cfg.path("artifacts") / "text_emb.npy"
    emb = embed_synopses(
        split.items,
        _load_anime(cfg),
        tt.get("text_model", "sentence-transformers/all-MiniLM-L6-v2"),
        path,
        device=resolve_device(device or tt.get("device", "auto")),
    )
    if not path.exists():
        np.save(path, emb)
    logger.info("text embeddings: %s -> %s", emb.shape, path)
    return path


def _build_item_features(cfg: Config, split):
    """Item features for ``split`` (its own train-only ``item_stats``), with text embeddings if present."""
    from animerec.data.features import build_item_features

    text_path = cfg.path("artifacts") / "text_emb.npy"
    text = None
    if text_path.exists():
        text = np.load(text_path)
        if text.shape[0] != split.n_items:
            logger.warning(
                "text_emb.npy has %d rows for %d items; ignored (re-run embed-text)", text.shape[0], split.n_items
            )
            text = None
    text_dim = (
        int(text.shape[1]) if text is not None else int(cfg.section("two_tower").get("text_dim", DEFAULT_TEXT_DIM))
    )
    feats = build_item_features(split.items, _load_anime(cfg), split.item_stats, text=text, text_dim=text_dim)
    logger.info("item features for %d items (text: %s)", feats.n_items, text is not None)
    return feats


def run_build_features(cfg: Config) -> Path:
    split = _load_split(cfg)
    feats = _build_item_features(cfg, split)
    path = cfg.path("artifacts") / "item_features.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    feats.save(path)
    record_provenance(cfg, ["item_features"], split)
    logger.info("item features -> %s", path)
    return path


def _fit_itemknn(cfg: Config, data):
    from animerec.models.itemknn import ItemKNN

    kcfg = cfg.section("itemknn")
    return ItemKNN(neighbours=kcfg.get("neighbours", 200), shrink=kcfg.get("shrink", 10.0)).fit(data)


def _fit_ease(cfg: Config, data):
    from animerec.models.ease import EASE

    ecfg = cfg.section("ease")
    return EASE(
        l2=ecfg.get("l2", 500.0),
        topk_prune=ecfg.get("topk_prune", 200),
        max_items=ecfg.get("max_items", 25000),
        device=ecfg.get("device", "auto"),
    ).fit(data)


def run_train_baselines(cfg: Config) -> dict[str, Path]:
    """Fit item-kNN and EASE on the split's train data and save them.

    Popularity baselines are O(n_items) and are refitted wherever they are needed.
    """
    split = _load_split(cfg)
    data = split.train_data()
    art = cfg.path("artifacts")
    art.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}

    t0 = time.perf_counter()
    _fit_itemknn(cfg, data).save(str(art / "itemknn.npz"))
    out["itemknn"] = art / "itemknn.npz"
    logger.info("item-kNN trained in %.1fs", time.perf_counter() - t0)

    t0 = time.perf_counter()
    _fit_ease(cfg, data).save(str(art / "ease.npz"))
    out["ease"] = art / "ease.npz"
    logger.info("EASE trained in %.1fs", time.perf_counter() - t0)
    record_provenance(cfg, ["itemknn", "ease"], split)
    return out


def two_tower_validation(cfg: Config, split) -> tuple[list, pd.DataFrame | None]:
    """Histories and targets of the ranker-fold users held out for validation.

    These are the ranker's own validation users (:func:`animerec.ranker.validation_users`):
    the ranker never trains on them, so selecting the two-tower checkpoint on their
    labels does not bias the ``two_tower_*`` features of the rows the ranker learns from.
    Returns ``([], None)`` when the fold has no such user (no early stopping then).
    """
    from animerec.ranker import validation_users

    histories = split.histories("ranker")
    if not histories:
        return [], None
    keys = np.fromiter((h.user_key for h in histories), dtype=np.int64, count=len(histories))
    held = validation_users(keys, cfg)
    if not held.any():
        return [], None
    targets = split.targets("ranker")
    val_targets = targets[targets["user_key"].isin(keys[held])].reset_index(drop=True)
    return [h for h, v in zip(histories, held, strict=True) if v], val_targets


def _fit_two_tower(cfg: Config, split, features, device: str | None = None, epochs: int | None = None):
    """Train the two-tower on ``split``'s train data.

    Early stopping uses only the ranker fold's validation users (never test, and never
    the users the ranker trains on): see :func:`two_tower_validation`.
    """
    from animerec.models.two_tower import TwoTowerRecommender

    tcfg = dict(cfg.section("two_tower"))
    if epochs is not None:
        tcfg["epochs"] = int(epochs)
    dev = resolve_device(device or tcfg.get("device", "auto"))
    tcfg["device"] = dev
    model = TwoTowerRecommender(tcfg, features, device=dev)
    val_histories, val_targets = two_tower_validation(cfg, split)
    if not val_histories:
        logger.warning("no ranker-fold validation users: training the two-tower without early stopping")
    logger.info("two-tower early stopping on %d held-out ranker-fold users", len(val_histories))
    model.fit(split.train_data(), val_histories=val_histories or None, val_targets=val_targets)
    return model


def run_train_two_tower(cfg: Config, device: str | None = None, epochs: int | None = None) -> Path:
    split = _load_split(cfg)
    check_provenance(cfg, ["item_features"], split)
    model = _fit_two_tower(cfg, split, _load_features(cfg), device=device, epochs=epochs)
    path = cfg.path("artifacts") / "two_tower"
    model.save(str(path))
    vec_path = cfg.path("artifacts") / "item_vectors.npy"
    np.save(vec_path, np.asarray(model.item_vectors(), dtype=np.float32))
    record_provenance(cfg, ["two_tower", "item_vectors"], split)
    logger.info("two-tower saved to %s, item vectors to %s", path, vec_path)
    return path


def run_train_ranker(cfg: Config, device: str = "cpu") -> Path:
    from animerec.ranker import train_ranker

    split = _load_split(cfg)
    features = _load_features(cfg)
    franchises = _load_franchises(cfg)
    names = list(cfg.section("candidates").get("sources", []))
    check_provenance(cfg, ["item_features", *_artifacts_for(cfg, names)], split)
    sources = build_offline_models(cfg, split, names, device=device, features=features, franchises=franchises)
    ranker = train_ranker(split, sources, features, franchises, cfg)
    path = cfg.path("artifacts") / "ranker"
    ranker.save(str(path))
    record_provenance(cfg, ["ranker"], split)
    report = getattr(ranker, "report", {}) or {}
    logger.info("ranker saved to %s; report: %s", path, json.dumps(report, default=str))
    return path


def run_evaluate(
    cfg: Config,
    models: Sequence[str] | None = None,
    fold: str = "test",
    split_dir: str | Path | None = None,
    device: str = "cpu",
    ks: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Compare models on a split fold; writes ``artifacts/eval_report.json``. Returns the table."""
    from animerec.eval.harness import compare

    split = _load_split(cfg, split_dir)
    franchises = _load_franchises(cfg)
    features = None
    if (cfg.path("artifacts") / "item_features.npz").exists():
        features = _load_features(cfg)
    explicit = models is not None
    names = list(models) if explicit else list(ALL_MODELS)
    art = cfg.path("artifacts")
    present = {
        "itemknn": art / "itemknn.npz",
        "ease": art / "ease.npz",
        "two_tower": art / "two_tower",
        "ranker": art / "ranker",
        "item_features": art / "item_features.npz",
    }
    # only artifacts that will actually be loaded (missing ones are skipped or fail later)
    check_provenance(cfg, [a for a in _artifacts_for(cfg, names) if present[a].exists()], split)
    base_names = [n for n in names if n != "ranked"]
    built = build_offline_models(
        cfg, split, base_names, device=device, features=features, franchises=franchises, strict=explicit
    )
    if "ranked" in names:
        ranked = _ranked_pipeline(cfg, split, features, franchises, device, strict=explicit)
        if ranked is not None:
            built["ranked"] = ranked
    if not built:
        raise RuntimeError("no models to evaluate: train some first")
    ecfg = cfg.section("eval")
    table = compare(
        [built[n] for n in names if n in built],
        split,
        fold=fold,
        ks=list(ks) if ks else ecfg.get("ks", [20, 100, 300]),
        franchise_of=_franchise_of(split.items, franchises),
        niche_buckets=ecfg.get("niche_buckets", 3),
    )
    _write_report(cfg.path("artifacts") / "eval_report.json", table, fold=fold, split=split)
    return table


def _write_report(path: Path, table: pd.DataFrame, **extra: Any) -> None:
    split = extra.pop("split")
    report = {
        "fold": extra.pop("fold"),
        "split": str(split.root),
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        **extra,
        "results": json.loads(table.to_json(orient="index")),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("evaluation written to %s", path)


def run_evaluate_cold(
    cfg: Config,
    cold_seasons: int = 4,
    models: Sequence[str] | None = None,
    fold: str = "test",
    ks: Sequence[int] | None = None,
    device: str = "cpu",
    split_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Cold-start evaluation on a ``cold_seasons`` split; writes ``artifacts/eval_report_cold{N}.json``.

    ``build_split(cold_seasons=N)`` removes every train row of the items that started in
    the ``3N`` months before the cutoff. Artifacts trained on the regular split have seen
    those items, so every requested model (and the ranker, for ``ranked``) is refitted here on
    the cold split's train data, with item features from its train-only ``item_stats``.
    Scoring and targets are restricted to the cold items (``item_subset``).

    ``ks`` defaults to the ``[eval] ks`` smaller than the number of evaluable cold items.
    Returns ``(table, info)`` with the number of cold / evaluable items and the ks used.
    """
    from animerec.data.splits import build_split
    from animerec.eval.harness import compare

    n = int(cold_seasons)
    if n <= 0:
        raise ValueError("cold_seasons must be >= 1")
    out_dir = Path(split_dir) if split_dir else None
    if out_dir is not None:
        _check_cold_out_dir(cfg, out_dir, n)
    split = build_split(cfg, cold_seasons=n, out_dir=out_dir)
    cold = np.asarray(split.meta.get("cold_items", []), dtype=np.int64)
    flags = np.ones(split.n_items, dtype=bool)
    for col in ("aired_before_cutoff", "recommendable"):
        flags[split.items["item_idx"].to_numpy(np.int64)] &= split.items[col].to_numpy(bool)
    n_eval = int(flags[cold].sum()) if cold.size else 0
    if n_eval == 0:
        raise NoColdItems(f"no recommendable items started in the {3 * n} months before the cutoff")
    if ks:
        ks = sorted({int(k) for k in ks})
    else:
        cfg_ks = [int(k) for k in cfg.section("eval").get("ks", [20, 100, 300])]
        ks = sorted({k for k in cfg_ks if k < n_eval}) or [max(1, n_eval // 2)]

    features = _build_item_features(cfg, split)
    franchises = _load_franchises(cfg)
    names = list(models) if models else list(COLD_MODELS)
    fitted: dict[str, Any] = {}

    def get(name: str):
        if name not in fitted:
            if name == "itemknn":
                fitted[name] = _fit_itemknn(cfg, split.train_data())
            elif name == "ease":
                fitted[name] = _fit_ease(cfg, split.train_data())
            elif name == "two_tower":
                fitted[name] = _fit_two_tower(cfg, split, features, device=device)
            elif name == "ranked":
                from animerec.ranker import RankedPipeline, train_ranker

                srcs = {s: get(s) for s in cfg.section("candidates").get("sources", [])}
                ranker = train_ranker(split, srcs, features, franchises, cfg)
                per_source = int(cfg.section("candidates").get("per_source", 300))
                fitted[name] = RankedPipeline.from_split(split, srcs, ranker, features, franchises, per_source)
            else:  # popularity, content, franchise_next: cheap fits from train data
                fitted.update(
                    build_offline_models(cfg, split, [name], device=device, features=features, franchises=franchises)
                )
        return fitted[name]

    built = [get(name) for name in names]
    ecfg = cfg.section("eval")
    table = compare(
        built,
        split,
        fold=fold,
        ks=ks,
        item_subset=cold,
        franchise_of=_franchise_of(split.items, franchises),
        niche_buckets=ecfg.get("niche_buckets", 3),
    )
    info = {"cold_seasons": n, "n_cold_items": int(cold.size), "n_cold_evaluable": n_eval, "ks": ks}
    _write_report(cfg.path("artifacts") / f"eval_report_cold{n}.json", table, fold=fold, split=split, **info)
    return table, info


def _check_cold_out_dir(cfg: Config, out_dir: Path, cold_seasons: int) -> None:
    """``evaluate --split DIR --cold-seasons N`` writes the cold split to DIR: never over another split."""
    if out_dir.resolve() == cfg.path("split").resolve():
        raise ValueError(
            f"--split {out_dir} is the main split; with --cold-seasons it names where the cold "
            f"split is written, which would overwrite it. Omit --split (default "
            f"{cfg.path('split').parent / f'split_cold{cold_seasons}'}) or pick another directory."
        )
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        try:
            existing = int(json.loads(meta_path.read_text(encoding="utf-8")).get("cold_seasons") or 0)
        except (OSError, ValueError):
            existing = None
        if existing != cold_seasons:
            raise ValueError(
                f"{out_dir} holds a split with cold_seasons={existing}; refusing to overwrite it "
                f"with a cold_seasons={cold_seasons} split. Pick another --split directory."
            )


def _ranked_pipeline(cfg: Config, split, features, franchises, device: str, strict: bool):
    from animerec.ranker import RankedPipeline, Ranker

    path = cfg.path("artifacts") / "ranker"
    try:
        _need(path, "train-ranker")
        if features is None:
            raise FileNotFoundError("item_features.npz missing: run `animerec build-features`")
        names = list(cfg.section("candidates").get("sources", []))
        sources = build_offline_models(cfg, split, names, device=device, features=features, franchises=franchises)
        per_source = int(cfg.section("candidates").get("per_source", 300))
        return RankedPipeline.from_split(split, sources, Ranker.load(str(path)), features, franchises, per_source)
    except (FileNotFoundError, ImportError) as exc:
        if strict:
            raise
        logger.warning("skipping ranked: %s", exc)
        return None


def run_recommend(cfg: Config, username: str, top_n: int | None = None, device: str = "cpu"):
    from animerec.serve import Pipeline

    return Pipeline.load(cfg, device=device).recommend_username(username, top_n=top_n)


def run_auth(cfg: Config) -> Path:
    from animerec.auth import interactive_login

    return interactive_login(cfg)


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------
def to_toml(data: dict[str, Any]) -> str:
    """Serialize ``{section: {key: scalar | list of scalars}}`` as TOML (enough for config overrides)."""

    def value(v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        if isinstance(v, str):
            return json.dumps(v)  # a JSON string is a valid TOML basic string
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(value(x) for x in v) + "]"
        raise TypeError(f"cannot write {type(v).__name__} to TOML")

    lines: list[str] = []
    for section, body in data.items():
        lines.append(f"[{section}]")
        lines.extend(f"{key} = {value(v)}" for key, v in body.items())
        lines.append("")
    return "\n".join(lines)


def format_eval_table(table: pd.DataFrame) -> str:
    """Compact view: recall / ndcg / franchise recall / coverage / popularity per k."""
    metrics = ("recall@", "ndcg@", "franchise_recall@", "coverage@", "pop@")
    cols = [c for c in table.columns if c.startswith(metrics) and "niche" not in c]
    view = table[cols] if cols else table
    return view.to_string(float_format=lambda v: f"{v:.4f}")


def format_recommendations(rec, *, title: str | None = None) -> str:
    lines: list[str] = []
    if title:
        lines.append(title)
    if rec.fallback:
        lines.append(f"(fallback: {rec.fallback.replace('_', ' ')} -> non-personalised recommendations)")
    if rec.items.empty:
        lines.append("No recommendations.")
    else:
        for i, row in enumerate(rec.items.itertuples(index=False), start=1):
            lines.append(f"{i:>3}. {row.title}  [id {row.anime_id}]  - {row.reason}")
    if len(rec.ptw_shelf):
        lines.append("")
        lines.append("From your plan-to-watch:")
        for i, row in enumerate(rec.ptw_shelf.itertuples(index=False), start=1):
            lines.append(f"{i:>3}. {row.title}  [id {row.anime_id}]")
    hist = rec.stats.get("history")
    if hist and hist.get("n_unknown"):
        lines.append("")
        lines.append(f"({hist['n_unknown']} list entries are not in the catalogue and were ignored)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
def run_demo(
    workdir: str | Path,
    *,
    n_users: int = 1500,
    n_anime: int = 300,
    seed: int = 0,
    cold_seasons: int = DEMO_COLD_SEASONS,
    echo: Callable[[str], None] = print,
) -> dict:
    """End-to-end run on synthetic data in ``workdir`` (CPU only, no network). Returns a summary.

    After the main evaluation, ``cold_seasons > 0`` adds a cold-start evaluation on a
    ``split_cold{N}`` split (see :func:`run_evaluate_cold`).
    """
    from animerec.data.synthetic import write_synthetic
    from animerec.serve import Pipeline

    workdir = Path(workdir).resolve()
    t_start = time.perf_counter()
    echo(f"Writing synthetic data ({n_users} users, {n_anime} anime) to {workdir}")
    write_synthetic(workdir, n_users=n_users, n_anime=n_anime, seed=seed)
    # persist the demo settings so later commands on this workdir match what was trained
    # (e.g. the ranker's candidate depth): animerec --root W --config W/demo.toml <command>
    config_path = workdir / DEMO_CONFIG_NAME
    config_path.write_text(to_toml(DEMO_OVERRIDES), encoding="utf-8")
    cfg = load_config(config_path, root=workdir)

    steps: list[tuple[str, Callable[[], Any]]] = [
        ("ingest", lambda: run_ingest(cfg)),
        ("build-franchises", lambda: run_build_franchises(cfg)),
        ("build-split", lambda: run_build_split(cfg)),
        ("build-features", lambda: run_build_features(cfg)),
        ("train-baselines", lambda: run_train_baselines(cfg)),
        ("train-two-tower", lambda: run_train_two_tower(cfg, device="cpu")),
        ("train-ranker", lambda: run_train_ranker(cfg, device="cpu")),
    ]
    timings: dict[str, float] = {}
    for name, fn in steps:
        t0 = time.perf_counter()
        fn()
        timings[name] = round(time.perf_counter() - t0, 2)
        echo(f"  {name:<16} done in {timings[name]:.1f}s")

    t0 = time.perf_counter()
    table = run_evaluate(cfg, fold="test", device="cpu")
    timings["evaluate"] = round(time.perf_counter() - t0, 2)
    echo("\nEvaluation (test fold):")
    echo(format_eval_table(table))

    cold_table = None
    if cold_seasons > 0:
        t0 = time.perf_counter()
        try:
            cold_table, info = run_evaluate_cold(cfg, cold_seasons=cold_seasons, ks=(5, 10), device="cpu")
        except NoColdItems as exc:
            echo(f"\nCold-start evaluation skipped: {exc}")
        timings["evaluate-cold"] = round(time.perf_counter() - t0, 2)
    if cold_table is not None:
        echo(
            f"\nCold-start evaluation (test fold, split_cold{cold_seasons}: the {info['n_cold_items']} items that "
            f"started in the {3 * cold_seasons} months before the cutoff have no train rows; "
            f"{info['n_cold_evaluable']} evaluable, models refitted):"
        )
        echo(format_eval_table(cold_table))

    split = _load_split(cfg)
    histories = split.histories("test")
    if not histories:
        raise RuntimeError("the synthetic split has no test users")
    history = histories[0]
    pipe = Pipeline.load(cfg, device="cpu")
    rec = pipe.recommend(history)
    liked = np.argsort(-history.score.astype(np.int64), kind="stable")[:5]
    liked_titles = pipe.titles(history.item_idx[liked[history.score[liked] > 0]])
    echo(f"\nTest user {history.user_key}: {len(history)} list entries; top rated: {', '.join(liked_titles)}")
    echo(format_recommendations(rec, title="Recommendations:"))
    echo(
        f"\nDemo finished in {time.perf_counter() - t_start:.1f}s. Run further commands on it with:\n"
        f"  animerec --root {workdir} --config {config_path} <command>"
    )
    return {"workdir": str(workdir), "eval": table, "eval_cold": cold_table, "recommendations": rec, "timings": timings}


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="animerec", description="Multi-stage MyAnimeList recommender")
    p.add_argument("--config", help="TOML file merged over configs/default.toml")
    p.add_argument("--root", help="project root that relative [paths] resolve against (default: repo root)")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    p.add_argument("-q", "--quiet", action="store_true", help="warnings and errors only")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    s = sub.add_parser("inspect-raw", help="describe a raw dump (schema, counts, value distributions)")
    s.add_argument("path")
    s.add_argument("-n", type=int, default=5, help="sample rows to show")

    sub.add_parser("ingest", help="raw dump -> data/processed/interactions.parquet")

    s = sub.add_parser("sweep-catalogue", help="fetch the anime catalogue from the MAL API (resumable)")
    s.add_argument("--max-items", type=int, default=None)
    s.add_argument("--no-details", action="store_true", help="list fields only (no relations / MAL recs)")
    s.add_argument(
        "--ids-from-interactions",
        action="store_true",
        help="sweep the anime ids found in interactions.parquet (most listed first)",
    )
    s.add_argument(
        "--refresh-older-than",
        type=float,
        default=None,
        metavar="DAYS",
        help="re-fetch cached details older than DAYS (shows not finished airing are always re-fetched after a day)",
    )

    sub.add_parser("build-franchises", help="relations -> franchises.parquet")

    s = sub.add_parser("build-split", help="interactions -> train / ranker / test split")
    s.add_argument("--cold-seasons", type=int, default=0, help="force the last N seasons cold (cold-start eval)")

    s = sub.add_parser("embed-text", help="synopsis embeddings (needs the [text] extra)")
    s.add_argument("--device", default=None, help="auto | cpu | cuda")

    sub.add_parser("build-features", help="item features for the two-tower and the ranker")
    sub.add_parser("train-baselines", help="fit item-kNN and EASE (popularity is refitted on demand)")

    s = sub.add_parser("train-two-tower", help="train the two-tower retrieval model")
    s.add_argument("--device", default=None, help="auto | cpu | cuda")
    s.add_argument("--epochs", type=int, default=None)

    s = sub.add_parser("train-ranker", help="train the LightGBM ranker on the ranker fold")
    s.add_argument("--device", default="cpu", help="device for loading the two-tower source")

    s = sub.add_parser("evaluate", help="compare models on a held-out fold")
    s.add_argument("--models", default=None, help=f"comma-separated subset of: {','.join(ALL_MODELS)}")
    s.add_argument("--fold", default="test", choices=["test", "ranker"])
    s.add_argument(
        "--split",
        default=None,
        help="split directory (default: [paths] split; must be the split the "
        "artifacts were trained on). With --cold-seasons N: where the cold split is written "
        "(default <split>/../split_cold{N}; never the main split)",
    )
    s.add_argument("--device", default="cpu")
    s.add_argument("--ks", default=None, help="comma-separated cutoffs (default: [eval] ks)")
    s.add_argument(
        "--cold-seasons",
        type=int,
        default=0,
        help="cold-start eval: build a split with the last N seasons forced cold, refit the models "
        "on it and score the cold items only",
    )

    s = sub.add_parser("recommend", help="recommend for a MAL username (public list)")
    s.add_argument("username", help="MAL username, or @me after `animerec auth`")
    s.add_argument("--top-n", type=int, default=None)
    s.add_argument("--json", action="store_true", help="print JSON instead of a table")
    s.add_argument("--device", default="cpu")

    sub.add_parser("auth", help="OAuth login (needed only for @me)")

    s = sub.add_parser("demo", help="end-to-end run on synthetic data (no network, CPU)")
    s.add_argument("--workdir", default=None, help="directory for the synthetic project (default: a temp dir)")
    s.add_argument("--n-users", type=int, default=1500)
    s.add_argument("--n-anime", type=int, default=300)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument(
        "--cold-seasons",
        type=int,
        default=DEMO_COLD_SEASONS,
        help="seasons forced cold for the cold-start evaluation (0 skips it)",
    )
    return p


def _setup_logging(verbose: bool, quiet: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING if quiet else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose, args.quiet)
    try:
        return _dispatch(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        logger.debug("command failed", exc_info=True)
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _dispatch(args: argparse.Namespace) -> int:
    cmd = args.command
    if cmd == "demo":
        workdir = args.workdir
        if workdir is None:
            import tempfile

            workdir = tempfile.mkdtemp(prefix="animerec-demo-")
        run_demo(workdir, n_users=args.n_users, n_anime=args.n_anime, seed=args.seed, cold_seasons=args.cold_seasons)
        return 0
    if cmd == "inspect-raw":
        print(run_inspect_raw(args.path, n=args.n))
        return 0

    cfg = load_config(args.config, root=Path(args.root) if args.root else None)
    if cmd == "ingest":
        print(json.dumps(run_ingest(cfg), indent=2, default=str))
    elif cmd == "sweep-catalogue":
        print(
            json.dumps(
                run_sweep_catalogue(
                    cfg,
                    max_items=args.max_items,
                    details=not args.no_details,
                    ids_from_interactions=args.ids_from_interactions,
                    refresh_older_than_days=args.refresh_older_than,
                ),
                indent=2,
                default=str,
            )
        )
    elif cmd == "build-franchises":
        print(f"wrote {run_build_franchises(cfg)}")
    elif cmd == "build-split":
        split = run_build_split(cfg, cold_seasons=args.cold_seasons)
        print(json.dumps(split.meta, indent=2, default=str))
    elif cmd == "embed-text":
        print(f"wrote {run_embed_text(cfg, device=args.device)}")
    elif cmd == "build-features":
        print(f"wrote {run_build_features(cfg)}")
    elif cmd == "train-baselines":
        for name, path in run_train_baselines(cfg).items():
            print(f"{name}: {path}")
    elif cmd == "train-two-tower":
        print(f"wrote {run_train_two_tower(cfg, device=args.device, epochs=args.epochs)}")
    elif cmd == "train-ranker":
        print(f"wrote {run_train_ranker(cfg, device=args.device)}")
    elif cmd == "evaluate":
        models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
        ks = [int(k) for k in args.ks.split(",") if k.strip()] if args.ks else None
        if args.cold_seasons > 0:
            table, info = run_evaluate_cold(
                cfg,
                cold_seasons=args.cold_seasons,
                models=models,
                fold=args.fold,
                ks=ks,
                device=args.device,
                split_dir=args.split,
            )
            print(
                f"cold-start: {info['n_cold_evaluable']} evaluable cold items "
                f"(last {args.cold_seasons} seasons before the cutoff)"
            )
        else:
            table = run_evaluate(cfg, models=models, fold=args.fold, split_dir=args.split, device=args.device, ks=ks)
        print(format_eval_table(table))
    elif cmd == "recommend":
        from animerec.mal_api import MalApiError

        try:
            rec = run_recommend(cfg, args.username, top_n=args.top_n, device=args.device)
        except MalApiError as exc:
            print(f"error: MAL API: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(rec.to_dict(), indent=2, default=str))
        else:
            print(format_recommendations(rec, title=f"Recommendations for {args.username}:"))
    elif cmd == "auth":
        print(f"token saved to {run_auth(cfg)}")
    else:  # pragma: no cover - argparse enforces the choices
        raise ValueError(f"unknown command {cmd}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
