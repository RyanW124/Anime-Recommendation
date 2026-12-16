"""Anime catalogue from the MAL API: field lists, JSON -> canonical rows, and the sweep.

``sweep_catalogue`` lists ids from ``/anime/ranking`` (or takes them from the
caller), fetches ``/anime/{id}`` for each (through the client's SQLite cache, so
an interrupted sweep resumes where it stopped), and writes

* ``anime.parquet``      (:data:`~animerec.data.schema.ANIME_COLS`)
* ``relations.parquet``  (:data:`~animerec.data.schema.RELATION_COLS`)
* ``mal_recs.parquet``   (:data:`~animerec.data.schema.MAL_REC_COLS`)

atomically (temp file then replace), flushing partial output every
``flush_every`` items so a long overnight sweep is usable early.

Live stats (``mean``, ``num_list_users``, ``popularity``, MAL recommendations)
are serving/display data only and must never become training features.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from animerec.data.schema import ANIME_COLS, MAL_REC_COLS, RELATION_COLS

if TYPE_CHECKING:  # pragma: no cover
    from animerec.mal_api import MalClient

logger = logging.getLogger(__name__)

# Everything the list endpoints (/anime/ranking, /anime/season, search) can return.
LIST_FIELDS: tuple[str, ...] = (
    "id",
    "title",
    "main_picture",
    "alternative_titles",
    "start_date",
    "end_date",
    "synopsis",
    "mean",
    "rank",
    "popularity",
    "num_list_users",
    "num_scoring_users",
    "nsfw",
    "genres",
    "created_at",
    "updated_at",
    "media_type",
    "status",
    "num_episodes",
    "start_season",
    "broadcast",
    "source",
    "average_episode_duration",
    "rating",
    "studios",
)
# Detail-only fields of /anime/{id} on top of the list fields.
DETAIL_FIELDS: tuple[str, ...] = LIST_FIELDS + ("related_anime", "recommendations", "statistics")

SWEEP_STATE_FILE = "_sweep_state.json"
SEASONS = ("winter", "spring", "summer", "fall")

_ARROW_TYPES = {
    "int32": pa.int32(),
    "int8": pa.int8(),
    "int16": pa.int16(),
    "float32": pa.float32(),
    "string": pa.string(),
    "list<string>": pa.list_(pa.string()),
}


def arrow_schema(cols: dict[str, str]) -> pa.Schema:
    """A pyarrow schema for one of the ``schema.*_COLS`` dicts."""
    return pa.schema([(name, _ARROW_TYPES[dtype]) for name, dtype in cols.items()])


# --------------------------------------------------------------------------
# JSON -> canonical rows
# --------------------------------------------------------------------------
def anime_row_from_api(node: dict) -> dict:
    """Map a raw MAL anime JSON object (list node or detail) to a ``schema.ANIME_COLS`` row."""
    if "id" not in node and isinstance(node.get("node"), dict):
        node = node["node"]
    start_date = node.get("start_date") or None
    season = node.get("start_season") or {}
    year = season.get("year")
    season_name = season.get("season")
    if start_date and (year is None or season_name is None):
        y, m = _year_month(start_date)
        year = y if year is None else year
        if season_name is None and m is not None:
            season_name = SEASONS[(m - 1) // 3]
    mean = node.get("mean")
    return {
        "anime_id": int(node["id"]),
        "title": node.get("title") or "",
        "media_type": node.get("media_type") or "unknown",
        "airing_status": node.get("status") or None,
        "num_episodes": _int(node.get("num_episodes")),
        "start_date": start_date,
        "start_year": _int(year, default=-1),
        "start_season": season_name if season_name in SEASONS else None,
        "source": node.get("source") or None,
        "rating": node.get("rating") or None,
        "nsfw": node.get("nsfw") or None,
        "genres": [g["name"] for g in node.get("genres") or [] if g.get("name")],
        "studios": [s["name"] for s in node.get("studios") or [] if s.get("name")],
        "mean": float(mean) if mean is not None else float("nan"),
        "num_list_users": _int(node.get("num_list_users")),
        "num_scoring_users": _int(node.get("num_scoring_users")),
        "popularity": _int(node.get("popularity")),
        "average_episode_duration": _int(node.get("average_episode_duration")),
        "synopsis": node.get("synopsis") or None,
    }


def relations_from_api(node: dict) -> list[tuple[int, int, str]]:
    """Typed edges ``(anime_id, related_id, relation_type)`` from ``related_anime`` (no self loops)."""
    src = int(node["id"])
    out = []
    for rel in node.get("related_anime") or []:
        dst = (rel.get("node") or {}).get("id")
        rtype = rel.get("relation_type")
        if dst is None or not rtype or int(dst) == src:
            continue
        out.append((src, int(dst), str(rtype)))
    return out


def mal_recs_from_api(node: dict) -> list[tuple[int, int, int]]:
    """``(anime_id, rec_id, num_recommendations)`` from the detail ``recommendations`` field."""
    src = int(node["id"])
    out = []
    for rec in node.get("recommendations") or []:
        dst = (rec.get("node") or {}).get("id")
        if dst is None or int(dst) == src:
            continue
        out.append((src, int(dst), _int(rec.get("num_recommendations"))))
    return out


# --------------------------------------------------------------------------
# Frames and atomic writes
# --------------------------------------------------------------------------
def anime_frame(rows: list[dict]) -> pd.DataFrame:
    """Rows from :func:`anime_row_from_api` -> typed DataFrame, one row per id, sorted by id."""
    df = pd.DataFrame(rows, columns=list(ANIME_COLS))
    df = df.drop_duplicates("anime_id", keep="last").sort_values("anime_id", kind="stable")
    return _typed(df, ANIME_COLS)


def relations_frame(rows: list[tuple[int, int, str]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(RELATION_COLS)).drop_duplicates()
    return _typed(df.sort_values(["anime_id", "related_id", "relation_type"], kind="stable"), RELATION_COLS)


def mal_recs_frame(rows: list[tuple[int, int, int]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(MAL_REC_COLS))
    df = df.drop_duplicates(["anime_id", "rec_id"], keep="first")
    return _typed(
        df.sort_values(["anime_id", "num_recommendations", "rec_id"], ascending=[True, False, True], kind="stable"),
        MAL_REC_COLS,
    )


def write_parquet_atomic(df: pd.DataFrame, path: Path, cols: dict[str, str]) -> None:
    """Write ``df`` with the canonical schema to ``path.tmp`` then atomically replace ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df[list(cols)], schema=arrow_schema(cols), preserve_index=False)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def write_catalogue(
    out_dir: Path,
    anime_rows: list[dict],
    relations: list[tuple[int, int, str]] | None,
    mal_recs: list[tuple[int, int, int]] | None,
) -> dict[str, int | None]:
    """Write the catalogue tables atomically; returns their row counts.

    ``relations`` / ``mal_recs`` of ``None`` mean "not fetched" (a sweep without
    details): an existing ``relations.parquet`` / ``mal_recs.parquet`` is left
    untouched (its count is reported as ``None``) instead of being replaced by an
    empty table, which would silently dissolve every franchise; a missing one is
    created empty so downstream readers find the canonical schema.
    """
    out_dir = Path(out_dir)
    anime = anime_frame(anime_rows)
    write_parquet_atomic(anime, out_dir / "anime.parquet", ANIME_COLS)
    counts: dict[str, int | None] = {"n_anime": len(anime)}
    for key, name, rows, to_frame, cols in (
        ("n_relations", "relations.parquet", relations, relations_frame, RELATION_COLS),
        ("n_mal_recs", "mal_recs.parquet", mal_recs, mal_recs_frame, MAL_REC_COLS),
    ):
        if rows is None and (out_dir / name).exists():
            counts[key] = None
            continue
        frame = to_frame(rows or [])
        write_parquet_atomic(frame, out_dir / name, cols)
        counts[key] = len(frame)
    return counts


# --------------------------------------------------------------------------
# Sweep
# --------------------------------------------------------------------------
def sweep_catalogue(
    client: MalClient,
    out_dir: Path,
    *,
    anime_ids: Iterable[int] | None = None,
    max_items: int | None = None,
    details: bool = True,
    progress: bool = True,
    flush_every: int = 500,
    max_age_seconds: float | None = None,
) -> dict:
    """Build the catalogue tables from the MAL API. Returns counts.

    1. Ids come from ``anime_ids`` (deduplicated, order kept) or from
       ``client.iter_ranking('bypopularity')``. The ranking id list is checkpointed in
       ``out_dir/_sweep_state.json`` so a restarted sweep does not page the ranking again.
    2. With ``details`` every id is fetched via ``client.get_anime`` (cached, so a restart
       skips everything already fetched); without, ranking nodes are used directly (or
       ``get_anime`` with list fields when explicit ids are given).
    3. ``anime.parquet``, ``relations.parquet`` and ``mal_recs.parquet`` are written
       atomically every ``flush_every`` items, at the end, and also when the sweep is
       interrupted (``Throttled``, Ctrl-C), before the exception propagates. Without
       ``details`` no relations or MAL recommendations are fetched, so only
       ``anime.parquet`` is rewritten (the other two tables are kept as they are).

    Cached details older than ``max_age_seconds`` are re-fetched (``None``: only the
    client's default refresh of shows that had not finished airing applies).

    Ids MAL no longer knows (404) are skipped (counted in ``n_missing``); for ranking ids
    the list node is used as a fallback row. Other per-id API errors are logged and counted
    in ``n_failed``; :class:`~animerec.mal_api.Throttled` aborts the sweep.
    """
    from animerec.mal_api import AnimeNotFound, MalApiError, Throttled

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / SWEEP_STATE_FILE
    stats0 = dict(getattr(client, "stats", {}))
    list_nodes: dict[int, dict] = {}

    if anime_ids is not None:
        ids = list(dict.fromkeys(int(a) for a in anime_ids))
        if max_items is not None:
            ids = ids[:max_items]
    else:
        ids = _load_state(state_path, max_items) if details else None
        if ids is None:
            for node in client.iter_ranking("bypopularity", fields=LIST_FIELDS, max_items=max_items):
                list_nodes[int(node["id"])] = node
            ids = list(list_nodes)
            logger.info("Listed %d anime from the popularity ranking", len(ids))
            if details:
                _save_state(state_path, ids, max_items)
        else:
            logger.info("Resuming sweep of %d ranking ids from %s", len(ids), state_path)

    anime_rows: list[dict] = []
    # None = not fetched: a sweep without details must not replace the stored relations / recs
    relations: list[tuple[int, int, str]] | None = [] if details else None
    recs: list[tuple[int, int, int]] | None = [] if details else None
    n_missing = n_failed = 0
    age_kw = {} if max_age_seconds is None else {"max_age": float(max_age_seconds)}

    if not details and anime_ids is None:
        anime_rows = [anime_row_from_api(n) for n in list_nodes.values()]
    else:
        fields = DETAIL_FIELDS if details else LIST_FIELDS
        iterator: Iterable[int] = ids
        if progress:
            from tqdm.auto import tqdm

            iterator = tqdm(ids, desc="anime details", unit="anime")
        try:
            for k, aid in enumerate(iterator, 1):
                node: dict | None
                try:
                    node = client.get_anime(aid, fields=fields, **age_kw)
                except AnimeNotFound:
                    n_missing += 1
                    node = list_nodes.get(aid)
                except Throttled:
                    raise
                except MalApiError as exc:
                    n_failed += 1
                    logger.warning("Skipping anime %d: %s", aid, exc)
                    node = list_nodes.get(aid)
                if node is not None:
                    anime_rows.append(anime_row_from_api(node))
                    if relations is not None and recs is not None:
                        relations.extend(relations_from_api(node))
                        recs.extend(mal_recs_from_api(node))
                if flush_every > 0 and k % flush_every == 0:
                    write_catalogue(out_dir, anime_rows, relations, recs)
                    logger.info("Flushed partial catalogue: %d/%d anime", len(anime_rows), len(ids))
        except BaseException:
            if anime_rows:
                write_catalogue(out_dir, anime_rows, relations, recs)
                logger.warning(
                    "Sweep interrupted; wrote partial catalogue with %d anime (rerun to resume from the cache)",
                    len(anime_rows),
                )
            raise

    counts = write_catalogue(out_dir, anime_rows, relations, recs)
    state_path.unlink(missing_ok=True)
    stats1 = getattr(client, "stats", {})
    result = {
        "n_listed": len(ids),
        **counts,
        "n_missing": n_missing,
        "n_failed": n_failed,
        "n_requests": int(stats1.get("requests", 0) - stats0.get("requests", 0)),
        "n_cache_hits": int(stats1.get("cache_hits", 0) - stats0.get("cache_hits", 0)),
    }
    logger.info("Catalogue sweep done: %s", result)
    return result


def load_catalogue(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read ``(anime, relations, mal_recs)`` from ``processed_dir`` (missing tables -> empty)."""
    processed_dir = Path(processed_dir)
    out = []
    for name, cols in (("anime", ANIME_COLS), ("relations", RELATION_COLS), ("mal_recs", MAL_REC_COLS)):
        path = processed_dir / f"{name}.parquet"
        out.append(pd.read_parquet(path) if path.exists() else arrow_schema(cols).empty_table().to_pandas())
    return out[0], out[1], out[2]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _year_month(date: str) -> tuple[int | None, int | None]:
    """'2009-04-05' / '2009-04' / '2009' -> (year, month or None)."""
    parts = str(date).split("-")
    try:
        year = int(parts[0])
    except ValueError:
        return None, None
    month = None
    if len(parts) > 1:
        try:
            m = int(parts[1])
            month = m if 1 <= m <= 12 else None
        except ValueError:
            month = None
    return year, month


def _typed(df: pd.DataFrame, cols: dict[str, str]) -> pd.DataFrame:
    """Cast numeric columns to their canonical dtypes (string/list columns stay object)."""
    df = df.reset_index(drop=True)
    for name, dtype in cols.items():
        if dtype in ("int32", "int16", "int8", "float32"):
            df[name] = df[name].astype(dtype)
    return df


def _load_state(path: Path, max_items: int | None) -> list[int] | None:
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if state.get("max_items") != max_items:
        return None
    return [int(i) for i in state.get("ids", [])]


def _save_state(path: Path, ids: list[int], max_items: int | None) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps({"max_items": max_items, "ids": ids, "created_at": datetime.now(UTC).isoformat()}), encoding="utf-8"
    )
    os.replace(tmp, path)
