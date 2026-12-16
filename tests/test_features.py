"""Tests for animerec.data.features (item features and synopsis embeddings, no model downloads)."""

from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest

from animerec.data.features import (
    CAT_FIELDS,
    NUMERIC_FIELDS,
    PAD,
    UNK,
    ItemFeatures,
    build_item_features,
    embed_synopses,
)
from animerec.data.splits import compute_item_stats


def _items_for(anime: pd.DataFrame) -> pd.DataFrame:
    ids = np.sort(anime["anime_id"].to_numpy())
    return pd.DataFrame({"item_idx": np.arange(len(ids), dtype=np.int32), "anime_id": ids.astype(np.int32)})


@pytest.fixture(scope="module")
def catalogue(synthetic):
    """Synthetic catalogue + item index + simple train-only stats (two extra uncatalogued gaps)."""
    anime = synthetic.anime.copy()
    items = _items_for(anime)
    lookup = pd.Series(items["item_idx"].to_numpy(), index=items["anime_id"].to_numpy())
    raw = synthetic.raw
    train = pd.DataFrame(
        {
            "user_key": raw["user_id"].to_numpy(np.int32),
            "item_idx": lookup.loc[raw["anime_id"]].to_numpy(np.int32),
            "status": raw["status"].to_numpy(np.int8),
            "score": raw["score"].to_numpy(np.int8),
            "updated_at": raw["updated_at"],
        }
    )
    stats = compute_item_stats(train, len(items), pd.Timestamp("2025-07-01", tz="UTC"))
    return anime, items, stats


def test_build_item_features_shapes_and_vocab(catalogue):
    anime, items, stats = catalogue
    f = build_item_features(items, anime, stats, text_dim=8)
    n = len(items)
    assert f.n_items == n
    assert f.genre_idx.dtype == np.int64 and f.genre_idx.shape[0] == n
    assert f.genre_idx.shape[1] == anime["genres"].map(len).max()
    assert f.studio_idx.dtype == np.int64 and f.studio_idx.shape == (n, 1)
    assert set(f.cat) == set(CAT_FIELDS)
    for name, codes in f.cat.items():
        assert codes.dtype == np.int64 and codes.shape == (n,)
        assert codes.min() >= 0 and codes.max() < len(f.vocab[name])
        assert f.vocab[name][0] == UNK
    assert f.vocab["genres"][0] == PAD and f.vocab["studios"][0] == PAD
    assert f.numeric.dtype == np.float32 and f.numeric.shape == (n, len(NUMERIC_FIELDS))
    assert f.numeric_names == list(NUMERIC_FIELDS)
    assert f.text.shape == (n, 8) and not f.text.any() and f.meta["has_text"] is False


def test_genre_and_studio_indices_decode_to_catalogue(catalogue):
    anime, items, stats = catalogue
    f = build_item_features(items, anime, stats)
    by_id = anime.set_index("anime_id")
    for i in [0, 3, 17, len(items) - 1]:
        row = by_id.loc[items.loc[i, "anime_id"]]
        genres = [f.vocab["genres"][j] for j in f.genre_idx[i] if j != 0]
        assert sorted(genres) == sorted(row["genres"])
        # padding only at the end of a row
        nz = f.genre_idx[i] != 0
        assert (nz[: nz.sum()]).all() and not nz[nz.sum() :].any()
        studios = [f.vocab["studios"][j] for j in f.studio_idx[i] if j != 0]
        assert studios == list(row["studios"])
        assert f.vocab["media_type"][f.cat["media_type"][i]] == row["media_type"]
        assert f.vocab["season"][f.cat["season"][i]] == row["start_season"]


def test_numeric_standardized_and_aligned(catalogue):
    anime, items, stats = catalogue
    f = build_item_features(items, anime, stats)
    assert np.allclose(f.numeric.mean(0), 0, atol=1e-5)
    assert np.allclose(f.numeric.std(0), 1, atol=1e-4)
    # standardization is monotone: the most popular item keeps the largest log_pop feature
    col = f.numeric_names.index("log_pop")
    assert np.argmax(f.numeric[:, col]) == np.argmax(stats["log_pop"].to_numpy())
    mean, std = np.array(f.meta["numeric_mean"]), np.array(f.meta["numeric_std"])
    assert np.allclose(f.numeric[:, col] * std[col] + mean[col], stats["log_pop"], atol=1e-4)


def test_missing_catalogue_rows_and_buckets():
    anime = pd.DataFrame(
        {
            "anime_id": [1, 2, 3],
            "title": ["A", "B", "C"],
            "media_type": ["tv", "movie", None],
            "num_episodes": [12, 1, 0],
            "start_date": ["2015-04-03", None, "1987"],
            "start_year": [2015, -1, 1987],
            "start_season": ["spring", None, None],
            "source": ["manga", "original", None],
            "rating": ["pg_13", "r", None],
            "genres": [["Action", "Drama"], [], None],
            "studios": [["S1"], ["S2", "S1"], []],
        }
    )
    items = pd.DataFrame({"item_idx": [0, 1, 2, 3], "anime_id": [1, 2, 3, 99]})  # 99 not in catalogue
    stats = pd.DataFrame(
        {
            "item_idx": [0, 1, 2, 3],
            "log_pop": [1.0, 2.0, 0.0, 0.0],
            "mean_score": [7.0, 8.0, 7.5, 7.5],
            "completion_rate": [0.5, 0.9, 0.0, 0.0],
            "drop_rate": [0.1, 0.0, 0.0, 0.0],
            "recent_pop": [0.0, 1.0, 0.0, 0.0],
        }
    )
    f = build_item_features(items, anime, stats, text_dim=4)
    assert f.n_items == 4
    assert (f.genre_idx[2] == 0).all() and (f.genre_idx[3] == 0).all()
    assert f.vocab["studios"][1] == "S1"  # most frequent first
    assert f.studio_idx[1].tolist() == [2, 1]
    for name in CAT_FIELDS:
        assert f.cat[name][3] == 0  # unknown item -> unknown everywhere
    vy = f.vocab["year_bucket"]
    assert vy[f.cat["year_bucket"][0]] == "2015" and vy[f.cat["year_bucket"][2]] == "1980s"
    assert f.cat["year_bucket"][1] == 0
    ve = f.vocab["episodes_bucket"]
    assert ve[f.cat["episodes_bucket"][0]] == "7-13" and ve[f.cat["episodes_bucket"][1]] == "1"
    assert f.cat["episodes_bucket"][2] == 0
    assert np.isfinite(f.numeric).all()


def test_text_validation(catalogue):
    anime, items, stats = catalogue
    text = np.random.default_rng(0).normal(size=(len(items), 5))
    f = build_item_features(items, anime, stats, text=text)
    assert f.text.dtype == np.float32 and f.text.shape == (len(items), 5) and f.meta["has_text"]
    with pytest.raises(ValueError):
        build_item_features(items, anime, stats, text=text[:-1])


def test_save_load_roundtrip(catalogue, tmp_path):
    anime, items, stats = catalogue
    text = np.random.default_rng(1).normal(size=(len(items), 6)).astype(np.float32)
    f = build_item_features(items, anime, stats, text=text)
    path = tmp_path / "artifacts" / "item_features.npz"
    f.save(path)
    assert path.exists() and path.with_suffix(".json").exists()
    g = ItemFeatures.load(path)
    assert np.array_equal(g.genre_idx, f.genre_idx) and np.array_equal(g.studio_idx, f.studio_idx)
    assert np.array_equal(g.numeric, f.numeric) and np.array_equal(g.text, f.text)
    assert g.cat.keys() == f.cat.keys() and all(np.array_equal(g.cat[k], f.cat[k]) for k in f.cat)
    assert g.vocab == f.vocab and g.numeric_names == f.numeric_names and g.meta == f.meta
    assert g.genre_idx.dtype == np.int64 and g.numeric.dtype == np.float32


# ---------------------------------------------------------------------------
# embed_synopses with a fake sentence-transformers module (never downloads a model)
# ---------------------------------------------------------------------------


class _FakeST:
    calls: list[dict] = []

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name, self.device = model_name, device

    def get_sentence_embedding_dimension(self) -> int:
        return 3

    def encode(self, sentences, batch_size=32, **kwargs):
        _FakeST.calls.append(
            {
                "sentences": list(sentences),
                "batch_size": batch_size,
                "device": self.device,
                "model": self.model_name,
                **kwargs,
            }
        )
        lengths = np.array([len(s) for s in sentences], dtype=np.float32)
        out = np.stack([lengths, np.ones_like(lengths), np.arange(len(sentences), dtype=np.float32)], axis=1)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture()
def fake_st(monkeypatch):
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = _FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    _FakeST.calls = []
    return _FakeST


def test_embed_synopses_uses_cache(fake_st, tmp_path):
    anime = pd.DataFrame(
        {"anime_id": [5, 2, 9], "title": ["Five", "Two", None], "synopsis": ["About five.", None, None]}
    )
    items = _items_for(anime)
    cache = tmp_path / "artifacts" / "text_emb.npy"
    emb = embed_synopses(items, anime, "fake-model", cache, device="cpu", batch_size=7)
    assert emb.shape == (3, 3) and emb.dtype == np.float32
    assert len(fake_st.calls) == 1
    call = fake_st.calls[0]
    assert call["sentences"] == ["Two", "Five. About five."]  # item_idx order; empty text skipped
    assert call["batch_size"] == 7 and call["model"] == "fake-model" and call["device"] == "cpu"
    assert not emb[2].any()  # anime 9 has no text -> zeros
    assert np.allclose(np.linalg.norm(emb[:2], axis=1), 1)
    assert cache.exists()

    again = embed_synopses(items, anime, "fake-model", cache)
    assert len(fake_st.calls) == 1 and np.array_equal(again, emb)  # served from cache
    embed_synopses(items, anime, "other-model", cache)
    assert len(fake_st.calls) == 2  # model change invalidates the cache
    anime2 = anime.assign(synopsis=["Changed.", None, None])
    embed_synopses(items, anime2, "other-model", cache)
    assert len(fake_st.calls) == 3  # text change invalidates the cache


def test_embed_synopses_missing_dependency(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # makes the import fail
    anime = pd.DataFrame({"anime_id": [1], "title": ["A"], "synopsis": ["x"]})
    with pytest.raises(ImportError, match="sentence-transformers"):
        embed_synopses(_items_for(anime), anime, "m", tmp_path / "e.npy")
