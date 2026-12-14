"""MyAnimeList API v2 client: rate limited, retrying, with a SQLite response cache.

Design notes
------------
* **Auth.** Public endpoints only need the ``X-MAL-CLIENT-ID`` header. The
  special username ``@me`` reads the authenticated user's own list (private
  lists included) with an OAuth bearer token instead (see :mod:`animerec.auth`).
* **Rate limiting.** A minimum interval of ``1 / requests_per_second`` is kept
  between requests. ``sleep`` is injectable so tests run instantly.
* **Retries.** 403/429/5xx and transport errors back off
  ``backoff_seconds * 2**attempt`` (capped at ``cooldown_seconds``; a larger
  ``Retry-After`` header wins, also capped) up to ``max_retries`` times, then
  :class:`Throttled` is raised. A 403 is ambiguous on MAL (private list, bad
  client id, or throttling), so a 403 on a *user list* first probes a public
  endpoint: if the probe succeeds the list is private and :class:`PrivateList`
  is raised immediately.
* **Paging.** ``paging.next`` is only used to read the next ``offset``; the
  request itself is always rebuilt against ``base_url`` so credentials are never
  sent to a host taken from a response body.
* **Cache.** ``get_anime`` responses live in a SQLite table
  ``cache(key TEXT PRIMARY KEY, json TEXT, fetched_at TEXT)``; 404s are cached
  as tombstones so a resumed sweep does not re-request deleted ids. Entries
  expire: anything older than ``max_age`` (default: never) is re-fetched, and so
  is an entry for a show that was not ``finished_airing`` when fetched once it is
  older than ``unfinished_max_age`` (default 1 day), because its airing status,
  list counts, dates and relations still change. User lists are never cached
  (privacy, freshness).
* **Secrets.** The client id and tokens never appear in logs, exception
  messages or ``repr``; response bodies quoted in errors are redacted.
"""
from __future__ import annotations

import json
import logging
import math
import sqlite3
import time
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, quote, urlparse

import httpx
import pandas as pd

from animerec.data.catalogue import DETAIL_FIELDS, LIST_FIELDS
from animerec.data.schema import API_STATUS

if TYPE_CHECKING:  # pragma: no cover
    from animerec.config import Config

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.myanimelist.net/v2"
USER_LIST_PAGE_SIZE = 1000          # MAL maximum for /users/{u}/animelist
RANKING_MAX_PAGE_SIZE = 500         # MAL maximum for /anime/ranking and /anime/season
SEASONS = ("winter", "spring", "summer", "fall")
_RETRY_STATUSES = frozenset({403, 429})
_PROBE_PATH = "/anime/1"
_TOMBSTONE = {"__error__": 404}
FINISHED_AIRING = "finished_airing"
UNFINISHED_MAX_AGE_SECONDS = 86_400.0   # re-fetch airing / upcoming shows' cached details after a day


class MalApiError(Exception):
    """Any MAL API failure that is not covered by a more specific subclass."""


class UserNotFound(MalApiError):
    """404 on a user list: the user does not exist (or was renamed)."""


class PrivateList(MalApiError):
    """403 on a user list while a public endpoint still works: the list is private."""


class Throttled(MalApiError):
    """Gave up after ``max_retries`` retries on 403/429/5xx or transport errors."""


class AnimeNotFound(MalApiError):
    """404 on ``/anime/{id}``: the id does not exist (deleted or merged entry)."""


class MalClient:
    """Thin, polite MAL API v2 client.

    Parameters mirror ``[mal_api]`` in ``configs/default.toml``. ``transport`` and
    ``sleep`` exist for tests (``httpx.MockTransport`` and a fake sleep).
    ``token_provider`` is called lazily the first time ``@me`` is requested when no
    ``access_token`` was given (``from_config`` wires it to :func:`animerec.auth.load_token`).
    """

    def __init__(self, client_id: str, *, base_url: str = DEFAULT_BASE_URL,
                 requests_per_second: float = 0.6, max_retries: int = 6,
                 backoff_seconds: float = 30.0, cooldown_seconds: float = 600.0,
                 timeout_seconds: float = 30.0, cache_path: str | Path | None = None,
                 transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], Any] = time.sleep, access_token: str | None = None,
                 token_provider: Callable[[], str | None] | None = None) -> None:
        if not client_id:
            raise ValueError("client_id is required")
        self._client_id = client_id
        self._access_token = access_token
        self._token_provider = token_provider
        self.base_url = base_url.rstrip("/")
        self.max_retries = int(max_retries)
        self.backoff_seconds = float(backoff_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self._interval = 1.0 / requests_per_second if requests_per_second > 0 else 0.0
        self._next_allowed = -math.inf
        self._sleep = sleep
        self._http = httpx.Client(base_url=self.base_url, transport=transport,
                                  timeout=timeout_seconds, follow_redirects=False,
                                  headers={"Accept": "application/json",
                                           "User-Agent": "animerec/0.2"})
        self._cache: sqlite3.Connection | None = None
        if cache_path is not None:
            self._cache = _open_cache(Path(cache_path))
        self.stats = {"requests": 0, "cache_hits": 0, "retries": 0}

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_config(cls, cfg: "Config", **overrides: Any) -> "MalClient":
        """Build a client from ``cfg['mal_api']``; the client id comes from the environment."""
        from animerec.config import mal_client_id

        sec = cfg.section("mal_api")
        kwargs: dict[str, Any] = {
            "base_url": sec.get("base_url", DEFAULT_BASE_URL),
            "requests_per_second": sec.get("requests_per_second", 0.6),
            "max_retries": sec.get("max_retries", 6),
            "backoff_seconds": sec.get("backoff_seconds", 30.0),
            "cooldown_seconds": sec.get("cooldown_seconds", 600.0),
            "timeout_seconds": sec.get("timeout_seconds", 30.0),
            "cache_path": cfg.path("cache") / "mal_api.sqlite",
        }
        if "access_token" not in overrides and "token_provider" not in overrides:
            def _provider() -> str | None:
                from animerec.auth import load_token
                return load_token(cfg)
            kwargs["token_provider"] = _provider
        kwargs.update(overrides)
        client_id = kwargs.pop("client_id", None) or mal_client_id()
        return cls(client_id, **kwargs)

    def close(self) -> None:
        """Close the HTTP connection pool and the cache database."""
        self._http.close()
        if self._cache is not None:
            self._cache.close()
            self._cache = None

    def __enter__(self) -> "MalClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:  # never show credentials
        return f"MalClient(base_url={self.base_url!r}, cache={'on' if self._cache else 'off'})"

    # --------------------------------------------------------------- public API
    def get_user_animelist(self, username: str, nsfw: bool = True) -> list[dict]:
        """All entries of a user's list (every page).

        Each entry: ``anime_id, title, status`` (:class:`~animerec.data.schema.Status` value),
        ``score, num_watched, updated_at`` (UTC ``pd.Timestamp`` or ``None``).
        ``"@me"`` reads the authenticated user's list with the OAuth token.
        Raises :class:`UserNotFound`, :class:`PrivateList` or :class:`Throttled`.
        """
        is_me = username == "@me"
        if not is_me and not username.strip():
            raise ValueError("username must be non-empty")
        path = f"/users/{'@me' if is_me else quote(username, safe='')}/animelist"
        params = {"fields": "list_status", "limit": USER_LIST_PAGE_SIZE,
                  "nsfw": "true" if nsfw else "false"}
        entries: list[dict] = []
        for item in self._paged(path, params, user_list=True, bearer=is_me):
            parsed = _parse_list_entry(item)
            if parsed is not None:
                entries.append(parsed)
        logger.info("Fetched %d list entries for %s", len(entries),
                    "@me" if is_me else "a user")
        return entries

    def get_anime(self, anime_id: int, fields: Sequence[str] = DETAIL_FIELDS,
                  use_cache: bool = True, max_age: float | None = None,
                  unfinished_max_age: float | None = UNFINISHED_MAX_AGE_SECONDS) -> dict:
        """Raw JSON for ``/anime/{id}``. Cached when a cache is configured.

        A cached entry is used unless it is older than ``max_age`` seconds (``None``:
        no limit), or it describes a show that was not yet ``finished_airing`` and is
        older than ``unfinished_max_age`` seconds (``None``: no limit) -- such shows'
        status, list counts, dates and relations keep changing. 404 tombstones only
        expire via ``max_age``. Raises :class:`AnimeNotFound` for ids MAL does not
        know (also from the cache).
        """
        anime_id = int(anime_id)
        field_str = ",".join(fields)
        key = f"anime/{anime_id}?fields={field_str}"
        if use_cache:
            row = self._cache_get_row(key)
            if row is not None and not _is_stale(row[0], row[1], max_age, unfinished_max_age):
                cached = row[0]
                self.stats["cache_hits"] += 1
                if cached == _TOMBSTONE:
                    raise AnimeNotFound(f"anime {anime_id} not found (cached)")
                return cached
            if row is not None:
                self.stats["cache_refreshes"] = self.stats.get("cache_refreshes", 0) + 1
        try:
            data = self._request(f"/anime/{anime_id}", {"fields": field_str})
        except AnimeNotFound:
            self._cache_put(key, _TOMBSTONE)
            raise
        self._cache_put(key, data)
        return data

    def iter_ranking(self, ranking_type: str = "bypopularity", fields: Sequence[str] = LIST_FIELDS,
                     page_size: int = RANKING_MAX_PAGE_SIZE,
                     max_items: int | None = None) -> Iterator[dict]:
        """Yield raw node dicts from ``/anime/ranking`` page by page (not cached)."""
        page_size = max(1, min(int(page_size), RANKING_MAX_PAGE_SIZE))
        params = {"ranking_type": ranking_type, "fields": ",".join(fields)}
        n = 0
        for item in self._paged("/anime/ranking", params, page_size=page_size, max_items=max_items):
            yield item["node"]
            n += 1
            if max_items is not None and n >= max_items:
                return

    def get_season(self, year: int, season: str, fields: Sequence[str] = LIST_FIELDS,
                   sort: str = "anime_num_list_users", nsfw: bool = True,
                   limit: int = RANKING_MAX_PAGE_SIZE) -> list[dict]:
        """Raw node dicts of every anime in a season (all pages)."""
        season = season.lower()
        if season not in SEASONS:
            raise ValueError(f"season must be one of {SEASONS}, got {season!r}")
        params = {"sort": sort, "fields": ",".join(fields), "nsfw": "true" if nsfw else "false"}
        page_size = max(1, min(int(limit), RANKING_MAX_PAGE_SIZE))
        return [item["node"] for item in
                self._paged(f"/anime/season/{int(year)}/{season}", params, page_size=page_size)]

    # ------------------------------------------------------------------ paging
    def _paged(self, path: str, params: dict[str, Any], *, page_size: int = USER_LIST_PAGE_SIZE,
               max_items: int | None = None, user_list: bool = False,
               bearer: bool = False) -> Iterator[dict]:
        """Yield ``data`` items across pages, advancing by the offset in ``paging.next``."""
        offset, seen = 0, 0
        while True:
            limit = page_size if max_items is None else max(1, min(page_size, max_items - seen))
            page = self._request(path, {**params, "limit": limit, "offset": offset},
                                 user_list=user_list, bearer=bearer)
            data = page.get("data") or []
            yield from data
            seen += len(data)
            nxt = (page.get("paging") or {}).get("next")
            if not nxt or not data or (max_items is not None and seen >= max_items):
                return
            new_offset = _offset_from_url(nxt, default=offset + limit)
            if new_offset <= offset:  # malformed paging: never loop forever
                logger.warning("Non-advancing paging on %s; stopping", path)
                return
            offset = new_offset

    # ---------------------------------------------------------------- requests
    def _request(self, path: str, params: dict[str, Any] | None = None, *,
                 user_list: bool = False, bearer: bool = False) -> dict:
        """GET ``path`` with rate limiting, retries and error mapping; returns parsed JSON."""
        headers = self._auth_headers(bearer)
        for attempt in range(self.max_retries + 1):
            self._throttle()
            self.stats["requests"] += 1
            try:
                resp = self._http.get(path, params=params, headers=headers)
            except httpx.TransportError as exc:
                reason = f"transport error ({type(exc).__name__})"
                retry_after = None
            else:
                status = resp.status_code
                if status == 200:
                    try:
                        return resp.json()
                    except ValueError as exc:
                        raise MalApiError(f"GET {path}: invalid JSON response") from exc
                if status == 404:
                    if user_list:
                        raise UserNotFound(f"user list not found: {path}")
                    if path.startswith("/anime/") and path[7:].isdigit():
                        raise AnimeNotFound(f"anime not found: {path}")
                    raise MalApiError(f"GET {path}: HTTP 404 {self._body_snippet(resp)}")
                if status == 403 and user_list and self._probe_ok():
                    raise PrivateList(f"user list is private: {path}")
                if status not in _RETRY_STATUSES and status < 500:
                    hint = " (invalid client id or expired token?)" if status == 401 else ""
                    raise MalApiError(f"GET {path}: HTTP {status}{hint} {self._body_snippet(resp)}")
                reason = f"HTTP {status}"
                retry_after = _retry_after_seconds(resp)
            if attempt >= self.max_retries:
                break
            wait = min(self.backoff_seconds * 2 ** attempt, self.cooldown_seconds)
            if retry_after is not None:
                wait = max(wait, min(retry_after, self.cooldown_seconds))
            self.stats["retries"] += 1
            logger.warning("GET %s -> %s; backing off %.0fs (retry %d/%d)",
                           path, reason, wait, attempt + 1, self.max_retries)
            self._pause(wait)
        raise Throttled(f"GET {path}: gave up after {self.max_retries} retries ({reason})")

    def _probe_ok(self) -> bool:
        """One public request (no retries): does the API answer us right now?"""
        self._throttle()
        self.stats["requests"] += 1
        try:
            resp = self._http.get(_PROBE_PATH, params={"fields": "id"},
                                  headers=self._auth_headers(False))
        except httpx.TransportError:
            return False
        return resp.status_code == 200

    def _auth_headers(self, bearer: bool) -> dict[str, str]:
        if not bearer:
            return {"X-MAL-CLIENT-ID": self._client_id}
        if self._access_token is None and self._token_provider is not None:
            self._access_token = self._token_provider()
        if not self._access_token:
            raise MalApiError("'@me' needs an OAuth access token; run `animerec auth` first")
        return {"Authorization": f"Bearer {self._access_token}"}

    def _throttle(self) -> None:
        """Keep at least ``1/requests_per_second`` between consecutive requests."""
        now = time.monotonic()
        if now < self._next_allowed:
            self._sleep(self._next_allowed - now)
            now = self._next_allowed
        self._next_allowed = now + self._interval

    def _pause(self, seconds: float) -> None:
        """Back off; a pause at least as long as the request interval also satisfies the limiter."""
        self._sleep(seconds)
        if seconds >= self._interval:
            self._next_allowed = -math.inf

    def _redact(self, text: str) -> str:
        for secret in (self._client_id, self._access_token):
            if secret:
                text = text.replace(secret, "***")
        return text

    def _body_snippet(self, resp: httpx.Response, n: int = 200) -> str:
        try:
            body = resp.text[:n]
        except Exception:  # pragma: no cover - undecodable body
            return ""
        return self._redact(body)

    # ------------------------------------------------------------------- cache
    def _cache_get(self, key: str) -> dict | None:
        row = self._cache_get_row(key)
        return row[0] if row is not None else None

    def _cache_get_row(self, key: str) -> tuple[dict, datetime | None] | None:
        """``(json, fetched_at)`` of a cache entry (``fetched_at`` None if unparseable), or None."""
        if self._cache is None:
            return None
        row = self._cache.execute("SELECT json, fetched_at FROM cache WHERE key = ?", (key,)).fetchone()
        if not row:
            return None
        try:
            fetched = datetime.fromisoformat(row[1]) if row[1] else None
        except ValueError:
            fetched = None
        if fetched is not None and fetched.tzinfo is None:
            fetched = fetched.replace(tzinfo=timezone.utc)
        return json.loads(row[0]), fetched

    def _cache_put(self, key: str, value: dict) -> None:
        if self._cache is None:
            return
        self._cache.execute(
            "INSERT OR REPLACE INTO cache (key, json, fetched_at) VALUES (?, ?, ?)",
            (key, json.dumps(value, ensure_ascii=False), datetime.now(timezone.utc).isoformat()))
        self._cache.commit()


# ---------------------------------------------------------------------- helpers
def _is_stale(data: dict, fetched_at: datetime | None, max_age: float | None,
              unfinished_max_age: float | None) -> bool:
    """Whether a cached ``/anime/{id}`` response must be re-fetched (see :meth:`MalClient.get_anime`)."""
    if max_age is None and unfinished_max_age is None:
        return False
    if fetched_at is None:                  # unknown age: only trust it when no age limit applies
        return max_age is not None or (data != _TOMBSTONE and data.get("status") not in (None, FINISHED_AIRING))
    age = (datetime.now(timezone.utc) - fetched_at).total_seconds()
    if max_age is not None and age > max_age:
        return True
    if data == _TOMBSTONE or unfinished_max_age is None:
        return False
    status = data.get("status")
    return status is not None and status != FINISHED_AIRING and age > unfinished_max_age


def _open_cache(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE IF NOT EXISTS cache "
                 "(key TEXT PRIMARY KEY, json TEXT, fetched_at TEXT)")
    conn.commit()
    return conn


def _offset_from_url(url: str, default: int) -> int:
    try:
        values = parse_qs(urlparse(url).query).get("offset")
        return int(values[0]) if values else default
    except (ValueError, TypeError):
        return default


def _retry_after_seconds(resp: httpx.Response) -> float | None:
    value = resp.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _parse_timestamp(value: Any) -> pd.Timestamp | None:
    if not value:
        return None
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        return None
    if ts is pd.NaT:
        return None
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _parse_list_entry(item: dict) -> dict | None:
    """``{"node": {...}, "list_status": {...}}`` -> canonical entry dict (None if unusable)."""
    node = item.get("node") or {}
    ls = item.get("list_status") or {}
    status = API_STATUS.get(ls.get("status") or "")
    if "id" not in node or status is None:
        logger.debug("Skipping list entry without id/status")
        return None
    watched = ls.get("num_episodes_watched")
    return {
        "anime_id": int(node["id"]),
        "title": node.get("title") or "",
        "status": int(status),
        "score": int(ls.get("score") or 0),
        "num_watched": int(watched) if watched is not None else -1,
        "updated_at": _parse_timestamp(ls.get("updated_at")),
    }
