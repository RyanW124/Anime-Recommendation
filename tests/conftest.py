"""Shared fixtures. Tests never touch the GPU or the network."""

from __future__ import annotations

import os

# hide the GPU before torch is imported anywhere ("-1", not "": on Windows an empty value
# unsets the variable and CUDA stays visible)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("MAL_CLIENT_ID", "test-client-id")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from animerec.config import load_config  # noqa: E402
from animerec.data.synthetic import SYNTHETIC_INGEST, generate, write_synthetic  # noqa: E402

TINY = dict(n_users=600, n_anime=150, seed=0)

# Config overrides that make every stage fast on tiny data
TINY_OVERRIDES = {
    "ingest": dict(SYNTHETIC_INGEST),
    "split": {"min_item_users": 5, "min_history": 3, "ranker_user_frac": 0.10, "test_user_frac": 0.10},
    "ease": {"l2": 50.0, "topk_prune": 50, "max_items": 1000},
    "itemknn": {"neighbours": 50},
    "two_tower": {
        "dim": 16,
        "id_dim": 8,
        "text_dim": 8,
        "epochs": 2,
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


@pytest.fixture(scope="session")
def synthetic():
    """In-memory tiny synthetic dataset (SyntheticData)."""
    return generate(**TINY)


@pytest.fixture()
def tiny_root(tmp_path: Path):
    """A project root in a temp dir with the tiny synthetic dump + catalogue written to it."""
    write_synthetic(tmp_path, **TINY)
    return tmp_path


@pytest.fixture()
def tiny_cfg(tiny_root: Path):
    """Config rooted at the tiny synthetic project root, with fast settings."""
    return load_config(TINY_OVERRIDES, root=tiny_root)
