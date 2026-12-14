"""MalClient and OAuth helpers against httpx.MockTransport (no network, no real sleeping)."""
from __future__ import annotations

import json
import logging
from collections.abc import Callable

import httpx
import pandas as pd
import pytest

from animerec import auth
from animerec.config import load_config
from animerec.data.schema import Status
from animerec.mal_api import (AnimeNotFound, MalApiError, MalClient, PrivateList, Throttled,
                              UserNotFound)

CID = "secret-client-id-1234"
TOKEN = "secret-bearer-token-5678"


class FakeSleep:
    def __init__(self) -> None:
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)

    @property
    def backoffs(self) -> list[float]:
        """Sleeps longer than a second (rate-limiter sleeps are ~0 with a huge rps)."""
        return [s for s in self.calls if s > 1.0]


def make_client(handler: Callable[[httpx.Request], httpx.Response], *, sleep=None,
                **kw) -> tuple[MalClient, list[httpx.Request], FakeSleep]:
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    sleep = sleep or FakeSleep()
    kw.setdefault("requests_per_second", 1e9)
    kw.setdefault("backoff_seconds", 30.0)
    kw.setdefault("cooldown_seconds", 600.0)
    client = MalClient(CID, transport=httpx.MockTransport(wrapped), sleep=sleep, **kw)
    return client, seen, sleep


def list_entry(anime_id: int, status: str = "completed", score: int = 8,
               updated: str | None = "2024-03-01T12:00:00+09:00") -> dict:
    ls = {"status": status, "score": score, "num_episodes_watched": 12, "is_rewatching": False}
    if updated is not None:
        ls["updated_at"] = updated
    return {"node": {"id": anime_id, "title": f"Anime {anime_id}",
                     "main_picture": {"medium": "https://cdn.myanimelist.net/x.jpg"}},
            "list_status": ls}


ANIME_1 = {"id": 1, "title": "Cowboy Bebop"}


# ------------------------------------------------------------------- user lists
def test_user_list_pages_and_parses():
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v2/users/some_user/animelist"
        assert req.headers["X-MAL-CLIENT-ID"] == CID
        assert "authorization" not in req.headers
        q = req.url.params
        assert q["nsfw"] == "true" and q["fields"] == "list_status" and q["limit"] == "1000"
        offset = int(q["offset"])
        if offset == 0:
            data = [list_entry(1), list_entry(5, "plan_to_watch", 0, None)]
            nxt = "https://api.myanimelist.net/v2/users/some_user/animelist?offset=1000&limit=1000"
            return httpx.Response(200, json={"data": data, "paging": {"next": nxt}})
        assert offset == 1000
        return httpx.Response(200, json={"data": [list_entry(30, "dropped", 3)], "paging": {}})

    client, seen, _ = make_client(handler)
    entries = client.get_user_animelist("some_user")
    client.close()
    assert len(seen) == 2
    assert [e["anime_id"] for e in entries] == [1, 5, 30]
    assert [e["status"] for e in entries] == [Status.COMPLETED, Status.PLAN_TO_WATCH, Status.DROPPED]
    assert entries[0]["score"] == 8 and entries[0]["num_watched"] == 12
    assert entries[0]["updated_at"] == pd.Timestamp("2024-03-01T03:00:00", tz="UTC")
    assert entries[1]["updated_at"] is None
    assert entries[0]["title"] == "Anime 1"


def test_me_uses_bearer_token():
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v2/users/@me/animelist"
        assert req.headers["Authorization"] == f"Bearer {TOKEN}"
        assert "x-mal-client-id" not in req.headers
        return httpx.Response(200, json={"data": [list_entry(7)], "paging": {}})

    client, _, _ = make_client(handler, access_token=TOKEN)
    assert [e["anime_id"] for e in client.get_user_animelist("@me")] == [7]
    client.close()


def test_me_token_provider_is_lazy_and_required():
    calls = []

    def provider():
        calls.append(1)
        return TOKEN

    client, _, _ = make_client(lambda r: httpx.Response(200, json={"data": [], "paging": {}}),
                               token_provider=provider)
    assert calls == []
    client.get_user_animelist("@me")
    client.get_user_animelist("@me")
    assert calls == [1]
    client.close()

    client, seen, _ = make_client(lambda r: httpx.Response(200, json={}))
    with pytest.raises(MalApiError, match="animerec auth"):
        client.get_user_animelist("@me")
    assert seen == []
    client.close()


def test_username_is_path_quoted():
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.raw_path.startswith(b"/v2/users/..%2Fanime%2F1/animelist")
        return httpx.Response(404, json={"error": "not_found"})

    client, _, _ = make_client(handler)
    with pytest.raises(UserNotFound):
        client.get_user_animelist("../anime/1")
    client.close()


def test_404_is_user_not_found():
    client, seen, sleep = make_client(lambda r: httpx.Response(404, json={"error": "not_found"}))
    with pytest.raises(UserNotFound):
        client.get_user_animelist("ghost")
    assert len(seen) == 1 and sleep.backoffs == []
    client.close()


def test_403_with_public_probe_ok_is_private_list():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v2/anime/1":
            assert req.url.params["fields"] == "id"
            return httpx.Response(200, json={"id": 1})
        return httpx.Response(403, json={"error": "forbidden"})

    client, seen, sleep = make_client(handler)
    with pytest.raises(PrivateList):
        client.get_user_animelist("hidden")
    assert [r.url.path for r in seen] == ["/v2/users/hidden/animelist", "/v2/anime/1"]
    assert sleep.backoffs == []
    client.close()


def test_403_with_failing_probe_backs_off_then_succeeds():
    state = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v2/anime/1":
            return httpx.Response(403)
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(403)
        return httpx.Response(200, json={"data": [list_entry(2)], "paging": {}})

    client, _, sleep = make_client(handler)
    assert [e["anime_id"] for e in client.get_user_animelist("busy")] == [2]
    assert sleep.backoffs == [30.0]
    client.close()


# --------------------------------------------------------------- retries/limits
def test_429_and_504_back_off_then_succeed():
    responses = iter([httpx.Response(429), httpx.Response(504), httpx.Response(200, json=ANIME_1)])
    client, seen, sleep = make_client(lambda r: next(responses))
    assert client.get_anime(1)["title"] == "Cowboy Bebop"
    assert len(seen) == 3
    assert sleep.backoffs == [30.0, 60.0]
    assert client.stats["retries"] == 2
    client.close()


def test_retry_after_header_and_transport_errors():
    state = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        state["n"] += 1
        if state["n"] == 1:
            raise httpx.ConnectTimeout("timed out", request=req)
        if state["n"] == 2:
            return httpx.Response(429, headers={"Retry-After": "120"})
        return httpx.Response(200, json=ANIME_1)

    client, _, sleep = make_client(handler)
    client.get_anime(1)
    assert sleep.backoffs == [30.0, 120.0]
    client.close()


def test_throttled_after_max_retries_with_capped_backoff():
    client, seen, sleep = make_client(lambda r: httpx.Response(429), max_retries=3,
                                      backoff_seconds=30.0, cooldown_seconds=100.0)
    with pytest.raises(Throttled):
        client.get_anime(1)
    assert len(seen) == 4
    assert sleep.backoffs == [30.0, 60.0, 100.0]
    client.close()


def test_rate_limit_interval_between_requests():
    client, _, sleep = make_client(lambda r: httpx.Response(200, json=ANIME_1),
                                   requests_per_second=0.5)
    client.get_anime(1, use_cache=False)
    assert sleep.calls == []
    client.get_anime(1, use_cache=False)
    assert len(sleep.calls) == 1 and 1.9 < sleep.calls[0] <= 2.0
    client.close()


def test_other_4xx_raise_without_retry():
    client, seen, sleep = make_client(lambda r: httpx.Response(400, json={"error": "bad_request"}))
    with pytest.raises(MalApiError) as info:
        client.get_anime(1)
    assert not isinstance(info.value, Throttled)
    assert len(seen) == 1 and sleep.backoffs == []
    client.close()


# --------------------------------------------------------------------- caching
def test_get_anime_sqlite_cache(tmp_path):
    cache = tmp_path / "cache" / "mal_api.sqlite"

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v2/anime/1"
        assert "related_anime" in req.url.params["fields"]
        return httpx.Response(200, json=ANIME_1)

    client, seen, _ = make_client(handler, cache_path=cache)
    assert client.get_anime(1) == ANIME_1
    assert client.get_anime(1) == ANIME_1
    assert len(seen) == 1 and client.stats["cache_hits"] == 1
    client.close()

    client2, seen2, _ = make_client(handler, cache_path=cache)
    assert client2.get_anime(1) == ANIME_1
    assert seen2 == []
    client2.get_anime(1, use_cache=False)
    assert len(seen2) == 1
    client2.close()


def _age_cache(path, key_like: str, days: float) -> None:
    """Backdate cache entries (fetched_at) to simulate an old sweep."""
    import sqlite3
    from datetime import datetime, timedelta, timezone

    old = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE cache SET fetched_at = ? WHERE key LIKE ?", (old, key_like))


def test_get_anime_cache_refreshes_unfinished_and_old_entries(tmp_path):
    """Regression: the cache never expired, freezing airing_status / num_list_users at the first fetch
    (a show cached as not_yet_aired stayed excluded from recommendations forever)."""
    cache = tmp_path / "c.sqlite"
    state = {"status": "not_yet_aired", "num_list_users": 10}

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": 1, "title": "A", **state})

    client, seen, _ = make_client(handler, cache_path=cache)
    assert client.get_anime(1)["status"] == "not_yet_aired"
    state.update(status="finished_airing", num_list_users=99999)
    assert client.get_anime(1)["status"] == "not_yet_aired" and len(seen) == 1   # fresh: cache hit
    _age_cache(cache, "anime/1?%", days=2)
    got = client.get_anime(1)                                                   # stale unfinished: refetch
    assert got["status"] == "finished_airing" and got["num_list_users"] == 99999 and len(seen) == 2
    _age_cache(cache, "anime/1?%", days=30)
    client.get_anime(1)                                                         # finished: kept
    assert len(seen) == 2
    client.get_anime(1, max_age=7 * 86400)                                      # explicit max age
    assert len(seen) == 3
    client.close()


def test_anime_tombstone_only_expires_with_max_age(tmp_path):
    cache = tmp_path / "c.sqlite"
    client, seen, _ = make_client(lambda r: httpx.Response(404, json={"error": "not_found"}), cache_path=cache)
    with pytest.raises(AnimeNotFound):
        client.get_anime(5)
    _age_cache(cache, "anime/5?%", days=400)
    with pytest.raises(AnimeNotFound):
        client.get_anime(5)
    assert len(seen) == 1
    with pytest.raises(AnimeNotFound):
        client.get_anime(5, max_age=86400)
    assert len(seen) == 2
    client.close()


def test_anime_404_is_cached_tombstone(tmp_path):
    client, seen, _ = make_client(lambda r: httpx.Response(404, json={"error": "not_found"}),
                                  cache_path=tmp_path / "c.sqlite")
    for _ in range(2):
        with pytest.raises(AnimeNotFound):
            client.get_anime(99999)
    assert len(seen) == 1
    client.close()


def test_user_lists_are_never_cached(tmp_path):
    cache = tmp_path / "c.sqlite"
    client, seen, _ = make_client(
        lambda r: httpx.Response(200, json={"data": [list_entry(1)], "paging": {}}), cache_path=cache)
    client.get_user_animelist("u")
    client.get_user_animelist("u")
    assert len(seen) == 2
    client.close()
    import sqlite3
    with sqlite3.connect(cache) as conn:
        assert conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0] == 0


# --------------------------------------------------------------- list endpoints
def _ranking_handler(total: int):
    def handler(req: httpx.Request) -> httpx.Response:
        q = req.url.params
        offset, limit = int(q["offset"]), int(q["limit"])
        ids = list(range(offset + 1, min(offset + limit, total) + 1))
        body = {"data": [{"node": {"id": i, "title": f"A{i}"}, "ranking": {"rank": i}} for i in ids],
                "paging": {}}
        if offset + limit < total:
            body["paging"]["next"] = (f"https://api.myanimelist.net/v2{req.url.path[3:]}"
                                      f"?offset={offset + limit}&limit={limit}")
        return httpx.Response(200, json=body)
    return handler


def test_iter_ranking_pages_and_max_items():
    client, seen, _ = make_client(_ranking_handler(7))
    nodes = list(client.iter_ranking(page_size=3))
    assert [n["id"] for n in nodes] == list(range(1, 8))
    assert [int(r.url.params["offset"]) for r in seen] == [0, 3, 6]
    assert seen[0].url.params["ranking_type"] == "bypopularity"
    seen.clear()
    assert [n["id"] for n in client.iter_ranking(page_size=3, max_items=4)] == [1, 2, 3, 4]
    assert [int(r.url.params["limit"]) for r in seen] == [3, 1]
    client.close()


def test_get_season_all_pages():
    client, seen, _ = make_client(_ranking_handler(5))
    nodes = client.get_season(2024, "Spring", limit=2)
    assert [n["id"] for n in nodes] == [1, 2, 3, 4, 5]
    assert seen[0].url.path == "/v2/anime/season/2024/spring"
    assert seen[0].url.params["sort"] == "anime_num_list_users"
    with pytest.raises(ValueError):
        client.get_season(2024, "monsoon")
    client.close()


def test_paging_next_host_is_never_followed():
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.host == "api.myanimelist.net"
        if int(req.url.params["offset"]) == 0:
            return httpx.Response(200, json={"data": [list_entry(1)],
                                             "paging": {"next": "https://evil.example/x?offset=1000"}})
        return httpx.Response(200, json={"data": [list_entry(2)], "paging": {}})

    client, seen, _ = make_client(handler)
    assert [e["anime_id"] for e in client.get_user_animelist("u")] == [1, 2]
    client.close()


# --------------------------------------------------------------------- secrets
def test_client_id_never_in_logs_or_errors(caplog):
    caplog.set_level(logging.DEBUG)
    bodies = iter([
        httpx.Response(429), httpx.Response(503),                      # retried, logged
        httpx.Response(400, text=f"bad client {CID} token {TOKEN}"),   # error echoing secrets
    ])
    client, _, _ = make_client(lambda r: next(bodies), access_token=TOKEN)
    with pytest.raises(MalApiError) as info:
        client.get_anime(1)
    client2, _, _ = make_client(lambda r: httpx.Response(429), max_retries=1)
    with pytest.raises(Throttled) as info2:
        client2.get_user_animelist("x")
    texts = [str(info.value), repr(info.value), str(info2.value), repr(client), caplog.text]
    assert "***" in str(info.value)
    for text in texts:
        assert CID not in text and TOKEN not in text
    client.close()
    client2.close()


def test_from_config(tmp_path, monkeypatch):
    monkeypatch.setenv("MAL_CLIENT_ID", CID)
    cfg = load_config({"mal_api": {"requests_per_second": 2.0, "max_retries": 1}}, root=tmp_path)
    client = MalClient.from_config(cfg, transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json=ANIME_1)), sleep=FakeSleep())
    assert client.max_retries == 1
    client.get_anime(1)
    assert (tmp_path / "data" / "cache" / "mal_api.sqlite").exists()
    client.close()


# ------------------------------------------------------------------------ auth
def test_authorize_url_uses_plain_pkce():
    verifier = auth.new_code_verifier()
    assert 43 <= len(verifier) <= 128
    url = httpx.URL(auth.authorize_url("cid", verifier, state="st"))
    assert url.host == "myanimelist.net"
    assert url.params["code_challenge"] == verifier
    assert url.params["code_challenge_method"] == "plain"
    assert url.params["response_type"] == "code" and url.params["state"] == "st"


def test_exchange_code_and_parse_code():
    def handler(req: httpx.Request) -> httpx.Response:
        form = dict(httpx.QueryParams(req.content.decode()))
        assert form == {"client_id": "cid", "client_secret": "sec", "grant_type": "authorization_code",
                        "code": "abc", "code_verifier": "v" * 50}
        return httpx.Response(200, json={"access_token": "a", "refresh_token": "r", "expires_in": 3600})

    tok = auth.exchange_code("cid", "sec", "abc", "v" * 50, transport=httpx.MockTransport(handler))
    assert tok["access_token"] == "a" and tok["expires_at"] > 0
    assert auth.parse_code("https://localhost/cb?code=abc&state=s") == "abc"
    assert auth.parse_code("  abc ") == "abc"

    bad = httpx.MockTransport(lambda r: httpx.Response(400, json={"error": "invalid_grant"}))
    with pytest.raises(auth.AuthError, match="invalid_grant") as info:
        auth.exchange_code("cid", "sec", "abc", "v" * 50, transport=bad)
    assert "abc" not in str(info.value) and "v" * 50 not in str(info.value)


def test_load_token_refreshes_when_expired(tmp_path, monkeypatch):
    monkeypatch.setenv("MAL_CLIENT_ID", "cid")
    monkeypatch.setenv("MAL_CLIENT_SECRET", "sec")
    cfg = load_config(root=tmp_path)
    assert auth.load_token(cfg) is None

    auth.save_token(cfg, {"access_token": "fresh", "refresh_token": "r1", "expires_in": 3600})
    assert auth.load_token(cfg) == "fresh"

    auth.save_token(cfg, {"access_token": "old", "refresh_token": "r1", "expires_at": 0})

    def handler(req: httpx.Request) -> httpx.Response:
        form = dict(httpx.QueryParams(req.content.decode()))
        assert form["grant_type"] == "refresh_token" and form["refresh_token"] == "r1"
        return httpx.Response(200, json={"access_token": "new", "refresh_token": "r2",
                                         "expires_in": 3600})

    assert auth.load_token(cfg, transport=httpx.MockTransport(handler)) == "new"
    saved = json.loads(auth.token_path(cfg).read_text())
    assert saved["refresh_token"] == "r2" and saved["expires_at"] > 0
    assert auth.load_token(cfg) == "new"


def test_interactive_login(tmp_path, monkeypatch):
    monkeypatch.setenv("MAL_CLIENT_ID", "cid")
    monkeypatch.delenv("MAL_CLIENT_SECRET", raising=False)
    cfg = load_config(root=tmp_path)
    shown = []

    def prompt(msg: str) -> str:
        shown.append(msg)
        return "https://localhost/cb?code=the-code&state=x"

    def handler(req: httpx.Request) -> httpx.Response:
        form = dict(httpx.QueryParams(req.content.decode()))
        assert form["code"] == "the-code" and "client_secret" not in form
        return httpx.Response(200, json={"access_token": "a", "refresh_token": "r", "expires_in": 60})

    path = auth.interactive_login(cfg, prompt=prompt, transport=httpx.MockTransport(handler))
    assert path == auth.token_path(cfg) and path.exists()
    assert "code_challenge_method=plain" in shown[0]
