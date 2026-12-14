"""Smoke tests for the frozen shared contracts."""
import numpy as np

from animerec.config import load_config
from animerec.data.schema import Status, grade, score_emb_index, shrunk_user_mean, status_emb_index
from animerec.models.base import UserHistory


def test_config_loads_and_merges(tiny_cfg):
    assert tiny_cfg["two_tower"]["dim"] == 16
    assert tiny_cfg["two_tower"]["temperature"] == 0.05      # default kept
    assert tiny_cfg.path("processed").is_absolute()
    assert load_config()["split"]["mode"] == "temporal"


def test_grade():
    status = np.array([2, 2, 2, 2, 1, 4, 6, 2], dtype=np.int8)
    score = np.array([9, 7, 6, 3, 0, 9, 0, 0], dtype=np.int8)
    g = grade(score, status, np.full(8, 7.0, dtype=np.float32))
    assert g.tolist() == [3, 2, 1, 0, 1, 0, 0, 1]


def test_shrunk_mean_pulls_to_global():
    m = shrunk_user_mean(np.array([10.0]), np.array([1.0]), 7.0)
    assert 7.0 < m[0] < 10.0


def test_embedding_indices():
    assert status_emb_index(np.array([Status.WATCHING, Status.PLAN_TO_WATCH, 5])).tolist() == [1, 5, 0]
    assert score_emb_index(np.array([0, 1, 10])).tolist() == [1, 2, 11]


def test_user_history_validates():
    h = UserHistory([1, 2], [2, 2], [8, 0])
    assert len(h) == 2 and h.item_idx.dtype == np.int32


def test_synthetic_files(tiny_root):
    assert (tiny_root / "data/raw/ulist_anime.parquet").exists()
    assert (tiny_root / "data/processed/anime.parquet").exists()
