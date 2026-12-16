"""Tests for the serving pipeline (animerec.serve). No network: the MAL client is a fake."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from animerec.config import load_config
from animerec.data.schema import Status
from animerec.mal_api import PrivateList, Throttled, UserNotFound
from animerec.models.base import UserHistory
from animerec.serve import (
    FALLBACK_FEW_RATINGS,
    FALLBACK_NO_MODEL,
    FALLBACK_NOT_FOUND,
    FALLBACK_PRIVATE,
    CataloguePopular,
    Pipeline,
    Recommendations,
    rrf_score,
)

C, W, D, P = int(Status.COMPLETED), int(Status.WATCHING), int(Status.DROPPED), int(Status.PLAN_TO_WATCH)
N = 14


# ---------------------------------------------------------------------------
# fakes and fixtures
# ---------------------------------------------------------------------------
class FakeSource:
    """Recommender returning a fixed score vector for every user."""

    def __init__(self, name: str, scores: np.ndarray) -> None:
        self.name = name
        self.scores = np.asarray(scores, dtype=np.float32)
        self.calls = 0

    def fit(self, data):
        return self

    def score(self, histories):
        self.calls += 1
        return np.tile(self.scores, (len(histories), 1))

    def save(self, path):  # pragma: no cover
        raise NotImplementedError

    @classmethod
    def load(cls, path):  # pragma: no cover
        raise NotImplementedError


class FakeClient:
    """Stands in for animerec.mal_api.MalClient."""

    def __init__(self, entries=None, exc: Exception | None = None) -> None:
        self.entries, self.exc, self.requested = entries or [], exc, []

    def get_user_animelist(self, username: str, nsfw: bool = True) -> list[dict]:
        self.requested.append((username, nsfw))
        if self.exc is not None:
            raise self.exc
        return list(self.entries)


class FakeRanker:
    feature_names = ["f_idx"]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["f_idx"].to_numpy(dtype=np.float64)


def fake_features(cands, histories, items, item_stats, features, franchises, global_mean, ref_ts):
    return pd.DataFrame({"f_idx": cands["item_idx"].to_numpy(dtype=np.float64)})


def _items() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_idx": np.arange(N, dtype=np.int32),
            "anime_id": (100 + np.arange(N)).astype(np.int32),
            "recommendable": True,
        }
    )


def _anime() -> pd.DataFrame:
    rows = []
    for i in range(N):
        rows.append(
            {
                "anime_id": 100 + i,
                "title": f"Show {i}",
                "media_type": "music" if i == 7 else "tv",
                "rating": "rx" if i == 8 else "pg_13",
                "nsfw": "black" if i == 8 else "white",
                "airing_status": "not_yet_aired" if i == 9 else "finished_airing",
                "num_list_users": 1000 - i,
            }
        )
    return pd.DataFrame(rows)


def _franchises() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "anime_id": [100, 101, 102, 110, 111],
            "franchise_id": [1, 1, 1, 2, 2],
            "order": [0, 1, 2, 0, 1],
            "prequel_ids": [[], [100], [101], [], []],
        }
    )


def _vectors() -> np.ndarray:
    v = np.eye(N, dtype=np.float32)
    v[10] = v[6] * 0.9 + v[10] * 0.1  # item 10 is most like item 6
    return v


def _seasonal() -> FakeSource:
    s = np.full(N, -np.inf, dtype=np.float32)
    s[[10, 11, 13]] = [3.0, 2.0, 1.0]
    return FakeSource("seasonal_popular", s)


def _pipeline(*, ranker=None, sources=None, feature_fn=None) -> Pipeline:
    cfg = load_config({"rerank": {"mmr_lambda": 1.0, "top_n": 10}, "candidates": {"per_source": 50}})
    ease = FakeSource("ease", np.arange(N, 0, -1, dtype=np.float32))  # prefers low item_idx
    srcs = {"ease": ease} if sources is None else sources
    return Pipeline(
        cfg,
        _items(),
        _anime(),
        meta={"global_mean": 7.0},
        franchises=_franchises(),
        item_vectors=_vectors(),
        sources=srcs,
        fallback_sources={"seasonal_popular": _seasonal(), "content": FakeSource("content", np.linspace(0.5, 0.1, N))},
        ranker=ranker,
        feature_fn=feature_fn,
    )


def _entries() -> list[dict]:
    t = pd.Timestamp("2024-01-01", tz="UTC")
    spec = [(100, C, 9), (103, C, 8), (104, C, 7), (105, C, 8), (106, C, 10), (112, P, 0), (113, D, 3)]
    return [
        {
            "anime_id": a,
            "title": f"Show {a - 100}",
            "status": s,
            "score": sc,
            "num_watched": 0,
            "updated_at": t + pd.Timedelta(days=i),
        }
        for i, (a, s, sc) in enumerate(spec)
    ]


# ---------------------------------------------------------------------------
# history mapping
# ---------------------------------------------------------------------------
def test_history_from_api_list_maps_and_counts():
    pipe = _pipeline()
    t = pd.Timestamp("2024-01-01", tz="UTC")
    entries = [
        {"anime_id": 105, "status": C, "score": 8, "updated_at": t + pd.Timedelta(days=2)},
        {"anime_id": 103, "status": "plan_to_watch", "score": 0, "updated_at": t},
        {"anime_id": 999, "status": C, "score": 9, "updated_at": t},  # not in index
        {"anime_id": 104, "status": "watching", "score": 11, "updated_at": None},  # score clipped
        {"anime_id": 106, "status": 5, "score": 7, "updated_at": t},  # invalid status
        {"anime_id": 105, "status": D, "score": 2, "updated_at": t + pd.Timedelta(days=1)},  # older duplicate
    ]
    history, stats = pipe.history_from_api_list(entries)
    assert history.item_idx.tolist() == [4, 3, 5]  # unknown time first, then chronological
    assert history.status.tolist() == [W, P, C]
    assert history.score.tolist() == [10, 0, 8]
    assert history.user_key == -1
    assert stats["n_entries"] == 6 and stats["n_unknown"] == 1 and stats["unknown_anime_ids"] == [999]
    assert stats["n_bad_status"] == 1 and stats["n_mapped"] == 3 and stats["n_rated"] == 2 and stats["n_ptw"] == 1


def test_history_from_empty_list():
    history, stats = _pipeline().history_from_api_list([])
    assert len(history) == 0 and stats["n_entries"] == 0


# ---------------------------------------------------------------------------
# personalised path
# ---------------------------------------------------------------------------
def test_recommend_personal_with_reasons_and_shelf():
    pipe = _pipeline()
    history, _ = pipe.history_from_api_list(_entries())
    rec = pipe.recommend(history)
    assert isinstance(rec, Recommendations) and rec.fallback is None
    # history excluded; 2 gated -> replaced by 1 (dup); 10/11 same franchise; 7/8/9 filtered
    assert rec.items["item_idx"].tolist() == [1, 10]
    assert list(rec.items.columns[:5]) == ["anime_id", "title", "score", "sources", "reason"]
    assert rec.items["anime_id"].tolist() == [101, 110]
    assert rec.items["title"].tolist() == ["Show 1", "Show 10"]
    assert rec.items["reason"].iloc[0] == "next in franchise (after Show 0)"
    assert rec.items["reason"].iloc[1] == "because you liked Show 6"
    assert rec.items["sources"].tolist() == ["ease", "ease"]
    assert rec.ptw_shelf["anime_id"].tolist() == [112]
    assert np.isfinite(rec.ptw_shelf["score"].iloc[0])  # PTW items are scored by a personal source
    assert rec.stats["ranker"] is False and rec.stats["n_candidates"] > 0


def _prefers(*order: int) -> FakeSource:
    s = np.zeros(N, dtype=np.float32)
    s[list(order)] = np.arange(len(order), 0, -1) + 10
    return FakeSource("ease", s)


def test_reason_for_sequel_gate_swap_and_earlier_entry():
    entries = [e for e in _entries() if e["anime_id"] != 100]  # never watched Show 0
    pipe = _pipeline(sources={"ease": _prefers(2, 13)})
    history, _ = pipe.history_from_api_list(entries)
    rec = pipe.recommend(history)
    assert rec.items["item_idx"].tolist()[0] == 0  # Show 2 swapped for Show 0
    assert rec.items["reason"].iloc[0] == "start of the franchise of Show 2"

    t = pd.Timestamp("2024-02-01", tz="UTC")
    entries.append({"anime_id": 102, "status": C, "score": 9, "updated_at": t})  # watched only the 3rd entry
    history, _ = pipe.history_from_api_list(entries)
    rec = _pipeline(sources={"ease": _prefers(0, 13)}).recommend(history)
    assert rec.items["item_idx"].tolist()[0] == 0
    assert rec.items["reason"].iloc[0] == "earlier entry in the franchise of Show 2"


def test_recommend_top_n_override():
    pipe = _pipeline()
    history, _ = pipe.history_from_api_list(_entries())
    assert len(pipe.recommend(history, top_n=1).items) == 1


def test_ranker_reorders_candidates():
    pipe = _pipeline(ranker=FakeRanker(), feature_fn=fake_features)
    history, _ = pipe.history_from_api_list(_entries())
    rec = pipe.recommend(history)
    assert rec.stats["ranker"] is True
    assert rec.items["item_idx"].tolist() == [11, 1]  # ranker prefers high item_idx


def test_ranker_missing_features_falls_back_to_rank_fusion():
    bad = lambda *a: pd.DataFrame({"other": np.zeros(len(a[0]))})  # noqa: E731
    pipe = _pipeline(ranker=FakeRanker(), feature_fn=bad)
    history, _ = pipe.history_from_api_list(_entries())
    rec = pipe.recommend(history)
    assert rec.stats["ranker"] is False
    assert rec.items["item_idx"].tolist() == [1, 10]


def test_no_personal_sources_uses_fallback():
    pipe = _pipeline(sources={})
    history, _ = pipe.history_from_api_list(_entries())
    rec = pipe.recommend(history)
    assert rec.fallback == FALLBACK_NO_MODEL
    assert not set(rec.items["item_idx"]) & set(history.item_idx.tolist())


def test_rrf_score():
    cands = pd.DataFrame(
        {"item_idx": [1, 2], "a_score": [1.0, np.nan], "a_rank": [1, 51], "b_score": [0.5, 0.4], "b_rank": [2, 1]}
    )
    s = rrf_score(cands, ["a", "b", "missing"])
    assert s[0] == pytest.approx(1 / 61 + 1 / 62) and s[1] == pytest.approx(1 / 61)


# ---------------------------------------------------------------------------
# username path and fallbacks
# ---------------------------------------------------------------------------
def test_recommend_username_personal():
    pipe = _pipeline()
    client = FakeClient(_entries())
    rec = pipe.recommend_username("someone", client=client)
    assert client.requested == [("someone", True)]
    assert rec.fallback is None
    assert rec.stats["history"]["n_rated"] == 6 and rec.stats["username"] == "someone"


@pytest.mark.parametrize(
    "exc, reason", [(PrivateList("private"), FALLBACK_PRIVATE), (UserNotFound("nope"), FALLBACK_NOT_FOUND)]
)
def test_recommend_username_private_or_missing(exc, reason):
    rec = _pipeline().recommend_username("someone", client=FakeClient(exc=exc))
    assert rec.fallback == reason
    assert rec.items["item_idx"].tolist() == [10, 13]  # seasonal, one per franchise
    assert set(rec.items["reason"]) == {"popular this season"}
    assert rec.ptw_shelf.empty


def test_recommend_username_too_few_ratings():
    entries = [e for e in _entries() if e["anime_id"] in (100, 103, 112)]
    rec = _pipeline().recommend_username("someone", client=FakeClient(entries))
    assert rec.fallback == FALLBACK_FEW_RATINGS
    assert set(rec.stats["sources"]) == {"seasonal_popular", "content"}
    assert not {0, 3, 12} & set(rec.items["item_idx"])  # on-list items still excluded
    assert rec.ptw_shelf["anime_id"].tolist() == [112]


def test_throttled_propagates():
    with pytest.raises(Throttled):
        _pipeline().recommend_username("someone", client=FakeClient(exc=Throttled("slow down")))


def test_recommendations_to_dict_is_json():
    rec = _pipeline().recommend_username("someone", client=FakeClient(_entries()))
    payload = json.loads(json.dumps(rec.to_dict()))
    assert payload["fallback"] is None and payload["items"][0]["anime_id"] == 101


def test_catalogue_popular():
    pop = CataloguePopular(_items(), _anime())
    s = pop.score([UserHistory([], [], [])])
    assert s.shape == (1, N) and np.argmax(s[0]) == 0


# ---------------------------------------------------------------------------
# loading from disk
# ---------------------------------------------------------------------------
def test_load_with_catalogue_and_franchises_only(tiny_cfg, synthetic):
    from animerec.data.franchise import build_franchises, save_franchises

    processed = tiny_cfg.path("processed")
    save_franchises(build_franchises(synthetic.relations, synthetic.anime), processed)
    pipe = Pipeline.load(tiny_cfg)
    assert pipe.n_items == len(synthetic.anime)
    assert "seasonal_popular" in pipe.fallback_sources
    assert pipe.ranker is None
    assert pipe.loaded["ease"].startswith("skipped")

    user = synthetic.raw[synthetic.raw.user_id == synthetic.raw.user_id.iloc[0]]
    entries = [
        {"anime_id": int(r.anime_id), "status": int(r.status), "score": int(r.score), "updated_at": r.updated_at}
        for r in user.itertuples()
    ]
    rec = pipe.recommend_username("synthetic", client=FakeClient(entries))
    assert len(rec.items) > 0
    on_list = set(user.anime_id)
    assert not on_list & set(rec.items["anime_id"])
    assert rec.items["title"].str.startswith("Synthetic Anime").all()
    assert rec.items["reason"].str.len().gt(0).all()


def test_load_without_anything_raises(tmp_path):
    cfg = load_config({}, root=tmp_path)
    with pytest.raises(FileNotFoundError):
        Pipeline.load(cfg)
