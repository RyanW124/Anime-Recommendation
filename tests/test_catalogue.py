"""Catalogue mapping and the resumable sweep, against realistic MAL API v2 JSON."""

from __future__ import annotations

import copy
import math

import httpx
import pandas as pd
import pyarrow.parquet as pq
import pytest

from animerec.data.catalogue import (
    DETAIL_FIELDS,
    LIST_FIELDS,
    SWEEP_STATE_FILE,
    anime_row_from_api,
    arrow_schema,
    load_catalogue,
    mal_recs_from_api,
    relations_from_api,
    sweep_catalogue,
)
from animerec.data.schema import ANIME_COLS, MAL_REC_COLS, RELATION_COLS
from animerec.mal_api import MalClient, Throttled

FMA_B = {
    "id": 5114,
    "title": "Fullmetal Alchemist: Brotherhood",
    "main_picture": {
        "medium": "https://cdn.myanimelist.net/images/anime/1208/94745.jpg",
        "large": "https://cdn.myanimelist.net/images/anime/1208/94745l.jpg",
    },
    "alternative_titles": {
        "synonyms": ["Hagane no Renkinjutsushi: Fullmetal Alchemist"],
        "en": "Fullmetal Alchemist: Brotherhood",
        "ja": "鋼の錬金術師 FULLMETAL ALCHEMIST",
    },
    "start_date": "2009-04-05",
    "end_date": "2010-07-04",
    "synopsis": "After a horrific alchemy experiment goes wrong in the Elric household...",
    "mean": 9.1,
    "rank": 1,
    "popularity": 3,
    "num_list_users": 3500000,
    "num_scoring_users": 2200000,
    "nsfw": "white",
    "genres": [
        {"id": 1, "name": "Action"},
        {"id": 2, "name": "Adventure"},
        {"id": 8, "name": "Drama"},
        {"id": 10, "name": "Fantasy"},
        {"id": 38, "name": "Military"},
        {"id": 27, "name": "Shounen"},
    ],
    "created_at": "2008-11-24T07:37:31+00:00",
    "updated_at": "2024-01-01T00:00:00+00:00",
    "media_type": "tv",
    "status": "finished_airing",
    "num_episodes": 64,
    "start_season": {"year": 2009, "season": "spring"},
    "broadcast": {"day_of_the_week": "sunday", "start_time": "17:00"},
    "source": "manga",
    "average_episode_duration": 1420,
    "rating": "r",
    "studios": [{"id": 4, "name": "Bones"}],
    "related_anime": [
        {
            "node": {"id": 121, "title": "Fullmetal Alchemist"},
            "relation_type": "alternative_version",
            "relation_type_formatted": "Alternative version",
        },
        {
            "node": {"id": 6421, "title": "Fullmetal Alchemist: Brotherhood Specials"},
            "relation_type": "side_story",
            "relation_type_formatted": "Side story",
        },
        {
            "node": {"id": 9135, "title": "Fullmetal Alchemist: The Sacred Star of Milos"},
            "relation_type": "side_story",
            "relation_type_formatted": "Side story",
        },
        {
            "node": {"id": 5114, "title": "self link (bad data)"},
            "relation_type": "other",
            "relation_type_formatted": "Other",
        },
    ],
    "recommendations": [
        {"node": {"id": 1535, "title": "Death Note"}, "num_recommendations": 120},
        {"node": {"id": 11061, "title": "Hunter x Hunter (2011)"}, "num_recommendations": 95},
    ],
    "statistics": {
        "status": {
            "watching": "160000",
            "completed": "2900000",
            "on_hold": "60000",
            "dropped": "40000",
            "plan_to_watch": "340000",
        },
        "num_list_users": 3500000,
    },
}

# A sparse entry as MAL returns it for an announced show: many fields absent.
UPCOMING = {
    "id": 59999,
    "title": "Some Upcoming Show",
    "main_picture": {"medium": "https://cdn.myanimelist.net/images/anime/1/1.jpg"},
    "alternative_titles": {"synonyms": [], "en": "", "ja": ""},
    "start_date": "2027-01",
    "synopsis": "",
    "popularity": 9000,
    "num_list_users": 1500,
    "num_scoring_users": 0,
    "nsfw": "white",
    "genres": [],
    "media_type": "tv",
    "status": "not_yet_aired",
    "num_episodes": 0,
    "source": "light_novel",
    "average_episode_duration": 0,
    "studios": [],
    "related_anime": [],
    "recommendations": [],
    "statistics": {
        "status": {"watching": "0", "completed": "0", "on_hold": "0", "dropped": "0", "plan_to_watch": "1500"},
        "num_list_users": 1500,
    },
}


def _detail(anime_id: int, sequel_of: int | None = None) -> dict:
    node = copy.deepcopy(FMA_B)
    node.update(id=anime_id, title=f"Show {anime_id}", popularity=anime_id)
    node["related_anime"] = (
        [{"node": {"id": sequel_of, "title": "x"}, "relation_type": "prequel", "relation_type_formatted": "Prequel"}]
        if sequel_of
        else []
    )
    node["recommendations"] = [{"node": {"id": anime_id + 1, "title": "y"}, "num_recommendations": 3}]
    return node


def _list_node(detail: dict) -> dict:
    return {k: v for k, v in detail.items() if k in LIST_FIELDS}


class FakeMal:
    """Routes /anime/ranking and /anime/{id}; can start failing after N detail calls."""

    def __init__(self, details: dict[int, dict], fail_after: int | None = None):
        self.details = details
        self.order = list(details)
        self.fail_after = fail_after
        self.detail_calls: list[int] = []
        self.ranking_calls = 0

    def __call__(self, req: httpx.Request) -> httpx.Response:
        path = req.url.path.removeprefix("/v2")
        if path == "/anime/ranking":
            self.ranking_calls += 1
            q = req.url.params
            offset, limit = int(q["offset"]), int(q["limit"])
            ids = self.order[offset : offset + limit]
            body = {
                "data": [
                    {"node": _list_node(self.details[i]), "ranking": {"rank": offset + k + 1}}
                    for k, i in enumerate(ids)
                ],
                "paging": {},
            }
            if offset + limit < len(self.order):
                body["paging"]["next"] = (
                    f"https://api.myanimelist.net/v2/anime/ranking?offset="
                    f"{offset + limit}&limit={limit}&ranking_type=bypopularity"
                )
            return httpx.Response(200, json=body)
        anime_id = int(path.rsplit("/", 1)[1])
        if self.fail_after is not None and len(self.detail_calls) >= self.fail_after:
            return httpx.Response(504)
        self.detail_calls.append(anime_id)
        if anime_id not in self.details:
            return httpx.Response(404, json={"error": "not_found"})
        return httpx.Response(200, json=self.details[anime_id])


def _client(fake: FakeMal, cache) -> MalClient:
    return MalClient(
        "cid",
        transport=httpx.MockTransport(fake),
        sleep=lambda s: None,
        requests_per_second=1e9,
        max_retries=1,
        cache_path=cache,
    )


# ------------------------------------------------------------------- mapping
def test_anime_row_from_api_full():
    row = anime_row_from_api(FMA_B)
    assert set(row) == set(ANIME_COLS)
    assert row["anime_id"] == 5114 and row["title"] == "Fullmetal Alchemist: Brotherhood"
    assert row["media_type"] == "tv" and row["airing_status"] == "finished_airing"
    assert row["num_episodes"] == 64 and row["start_date"] == "2009-04-05"
    assert row["start_year"] == 2009 and row["start_season"] == "spring"
    assert row["source"] == "manga" and row["rating"] == "r" and row["nsfw"] == "white"
    assert row["genres"] == ["Action", "Adventure", "Drama", "Fantasy", "Military", "Shounen"]
    assert row["studios"] == ["Bones"]
    assert row["mean"] == pytest.approx(9.1) and row["num_list_users"] == 3500000
    assert row["popularity"] == 3 and row["average_episode_duration"] == 1420
    # ranking/list nodes, possibly still wrapped in {"node": ...}, map the same way
    assert anime_row_from_api({"node": _list_node(FMA_B)}) == row


def test_anime_row_from_api_sparse():
    row = anime_row_from_api(UPCOMING)
    assert row["start_year"] == 2027 and row["start_season"] == "winter"  # derived from '2027-01'
    assert math.isnan(row["mean"]) and row["rating"] is None
    assert row["genres"] == [] and row["studios"] == [] and row["synopsis"] is None
    minimal = anime_row_from_api({"id": 3, "title": "t"})
    assert minimal["media_type"] == "unknown" and minimal["start_year"] == -1
    assert minimal["start_season"] is None and minimal["num_episodes"] == 0


def test_relations_and_recs():
    assert relations_from_api(FMA_B) == [
        (5114, 121, "alternative_version"),
        (5114, 6421, "side_story"),
        (5114, 9135, "side_story"),
    ]
    assert mal_recs_from_api(FMA_B) == [(5114, 1535, 120), (5114, 11061, 95)]
    assert relations_from_api(UPCOMING) == [] and mal_recs_from_api({"id": 1}) == []


def test_field_lists():
    assert DETAIL_FIELDS[: len(LIST_FIELDS)] == LIST_FIELDS
    for f in ("related_anime", "recommendations", "statistics"):
        assert f in DETAIL_FIELDS and f not in LIST_FIELDS
    for f in ("genres", "studios", "synopsis", "start_season", "media_type", "nsfw", "num_list_users"):
        assert f in LIST_FIELDS


# --------------------------------------------------------------------- sweep
def _check_schema(out_dir):
    for name, cols in (("anime", ANIME_COLS), ("relations", RELATION_COLS), ("mal_recs", MAL_REC_COLS)):
        assert pq.read_schema(out_dir / f"{name}.parquet").equals(arrow_schema(cols), check_metadata=False)


def test_sweep_from_ranking(tmp_path):
    details = {10: _detail(10), 20: _detail(20, sequel_of=10), 30: _detail(30), 40: copy.deepcopy(UPCOMING)}
    details[40]["id"] = 40
    fake = FakeMal(details)
    out = tmp_path / "processed"
    with _client(fake, tmp_path / "cache.sqlite") as client:
        res = sweep_catalogue(client, out, progress=False)
    assert res["n_listed"] == 4 and res["n_anime"] == 4 and res["n_missing"] == 0
    assert res["n_relations"] == 1 and res["n_mal_recs"] == 3  # UPCOMING has no recs
    assert fake.detail_calls == [10, 20, 30, 40]
    _check_schema(out)
    anime, rel, recs = load_catalogue(out)
    assert anime["anime_id"].tolist() == [10, 20, 30, 40]
    assert list(anime.loc[0, "genres"])[:2] == ["Action", "Adventure"]
    assert rel.to_dict("records") == [{"anime_id": 20, "related_id": 10, "relation_type": "prequel"}]
    assert not (out / SWEEP_STATE_FILE).exists()


def test_sweep_resumes_and_flushes_partial_output(tmp_path):
    details = {i: _detail(i) for i in range(1, 8)}
    out, cache = tmp_path / "processed", tmp_path / "cache.sqlite"

    fake = FakeMal(details, fail_after=5)  # the API starts throttling after 5 detail calls
    with _client(fake, cache) as client, pytest.raises(Throttled):
        sweep_catalogue(client, out, progress=False, flush_every=2)
    partial = pd.read_parquet(out / "anime.parquet")
    assert partial["anime_id"].tolist() == [1, 2, 3, 4, 5]  # written before re-raising
    assert (out / SWEEP_STATE_FILE).exists()

    fake2 = FakeMal(details)
    with _client(fake2, cache) as client:
        res = sweep_catalogue(client, out, progress=False, flush_every=2)
    assert fake2.ranking_calls == 0  # id list came from the checkpoint
    assert fake2.detail_calls == [6, 7]  # everything else came from the cache
    assert res["n_anime"] == 7 and res["n_cache_hits"] == 5 and res["n_requests"] == 2
    assert pd.read_parquet(out / "anime.parquet")["anime_id"].tolist() == list(range(1, 8))
    assert not (out / SWEEP_STATE_FILE).exists()


def test_periodic_flush_is_readable_mid_sweep(tmp_path):
    details = {i: _detail(i) for i in range(1, 6)}
    out = tmp_path / "processed"
    snapshots = []

    class Spy(FakeMal):
        def __call__(self, req):
            if (out / "anime.parquet").exists():
                snapshots.append(len(pd.read_parquet(out / "anime.parquet")))
            return super().__call__(req)

    with _client(Spy(details), None) as client:
        sweep_catalogue(client, out, anime_ids=[1, 2, 3, 4, 5], progress=False, flush_every=2)
    assert snapshots == [2, 2, 4]  # flushed after items 2 and 4, before the final write


def test_sweep_explicit_ids_dedup_missing_and_max_items(tmp_path):
    details = {1: _detail(1), 2: _detail(2)}
    fake = FakeMal(details)
    out = tmp_path / "p"
    with _client(fake, tmp_path / "c.sqlite") as client:
        res = sweep_catalogue(client, out, anime_ids=[2, 1, 2, 404, 3], max_items=3, progress=False)
    assert fake.ranking_calls == 0
    assert fake.detail_calls == [2, 1, 404]
    assert res["n_listed"] == 3 and res["n_anime"] == 2 and res["n_missing"] == 1


def test_sweep_without_details_uses_ranking_nodes(tmp_path):
    details = {i: _detail(i) for i in (5, 6, 7)}
    fake = FakeMal(details)
    out = tmp_path / "p"
    with _client(fake, None) as client:
        res = sweep_catalogue(client, out, details=False, max_items=2, progress=False)
    assert fake.detail_calls == [] and fake.ranking_calls == 1
    assert res["n_anime"] == 2 and res["n_relations"] == 0
    _check_schema(out)
    assert pd.read_parquet(out / "anime.parquet")["anime_id"].tolist() == [5, 6]


def test_sweep_without_details_keeps_existing_relations(tmp_path):
    """Regression: a --no-details sweep replaced relations.parquet / mal_recs.parquet with empty tables."""
    details = {i: _detail(i, sequel_of=i - 1 if i > 1 else None) for i in range(1, 8)}
    out = tmp_path / "p"
    with _client(FakeMal(details), tmp_path / "c.sqlite") as client:
        full = sweep_catalogue(client, out, progress=False)
    assert full["n_relations"] > 0
    rel_before = pd.read_parquet(out / "relations.parquet")
    recs_before = pd.read_parquet(out / "mal_recs.parquet")
    with _client(FakeMal(details), None) as client:
        res = sweep_catalogue(client, out, details=False, progress=False)
    assert res["n_anime"] == 7 and res["n_relations"] is None and res["n_mal_recs"] is None
    pd.testing.assert_frame_equal(pd.read_parquet(out / "relations.parquet"), rel_before)
    pd.testing.assert_frame_equal(pd.read_parquet(out / "mal_recs.parquet"), recs_before)
    # explicit ids without details (list fields only) also keep them
    with _client(FakeMal(details), None) as client:
        sweep_catalogue(client, out, anime_ids=[1, 2], details=False, progress=False)
    pd.testing.assert_frame_equal(pd.read_parquet(out / "relations.parquet"), rel_before)
