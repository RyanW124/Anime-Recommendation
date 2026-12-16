"""Raw list dump -> canonical ``interactions.parquet`` (and optional ``users.parquet``).

Everything runs inside DuckDB so a dump of tens of millions of rows is streamed
from disk to disk without being loaded into Python. The raw layout is described
by the ``[ingest]`` config section (column names, status encoding); run
:func:`inspect_raw` first to see what a new dump looks like.

Pipeline (all SQL):

1. ``staged``  - project/cast the configured columns, map statuses with
   ``status_map`` (unknown -> NULL), normalise scores to 0..10 and timestamps
   to UTC.
2. ``dedup``   - drop rows with an unknown status or a missing user/anime id,
   keep one row per (user, anime) (the most recently updated one).
3. ``kept``    - per-user entry counts, ``min_user_entries``/``max_user_entries``
   filter, deterministic hash sample of ``sample_users`` users, dense
   ``user_key`` assigned in hash order (so it reveals nothing about the raw id).
4. ``COPY ... TO parquet`` (written to a temp file, then atomically renamed).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from animerec.config import Config
from animerec.data.schema import Status

log = logging.getLogger(__name__)

__all__ = ["inspect_raw", "ingest"]

_FLOAT_TYPES = ("FLOAT", "DOUBLE", "REAL", "DECIMAL")
_INT_TYPES = (
    "TINYINT",
    "SMALLINT",
    "INTEGER",
    "BIGINT",
    "HUGEINT",
    "UTINYINT",
    "USMALLINT",
    "UINTEGER",
    "UBIGINT",
    "UHUGEINT",
)
_VALID_CODES = {int(s) for s in Status}
# Exact CSV row counts are only computed below this size; larger files get an estimate.
_CSV_EXACT_COUNT_BYTES = 512 * 1024 * 1024


# ---------------------------------------------------------------------------
# SQL helpers
# ---------------------------------------------------------------------------


def _lit(value: str | os.PathLike) -> str:
    """A SQL string literal (paths use forward slashes so Windows paths work)."""
    s = value.as_posix() if isinstance(value, Path) else str(value)
    return "'" + s.replace("'", "''") + "'"


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _detect_format(path: str | Path, fmt: str | None = None) -> str:
    if fmt:
        fmt = fmt.lower()
        if fmt not in {"parquet", "csv"}:
            raise ValueError(f"unsupported raw format {fmt!r} (expected parquet or csv)")
        return fmt
    name = str(path).lower()
    if name.endswith(".parquet") or name.endswith(".pq"):
        return "parquet"
    if any(name.endswith(s) for s in (".csv", ".csv.gz", ".tsv", ".tsv.gz", ".txt")):
        return "csv"
    raise ValueError(f"cannot infer the format of {path}; set [ingest] format")


def _reader(path: str | Path, fmt: str, all_varchar: bool = False) -> str:
    """A DuckDB table-function call reading ``path``.

    CSVs are read as all-VARCHAR during ingest: type sniffing on a sample can
    guess wrong on a huge file, and every expression below casts explicitly.
    """
    p = Path(path)
    if fmt == "parquet":
        return f"read_parquet({_lit(p)})"
    opts = "header = true, auto_detect = true"
    if all_varchar:
        opts += ", all_varchar = true"
    return f"read_csv({_lit(p)}, {opts})"


def _connect(cfg: Config | None = None, memory_limit: str | None = None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.execute("SET preserve_insertion_order = false")
    if memory_limit:
        con.execute(f"SET memory_limit = {_lit(memory_limit)}")
    if cfg is not None:
        tmp = cfg.path("cache") / "duckdb_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory = {_lit(tmp)}")
    return con


def _columns(con: duckdb.DuckDBPyConnection, source: str) -> dict[str, str]:
    """Column name -> DuckDB type of a table expression."""
    return {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()}


def _is_type(dtype: str, family: tuple[str, ...]) -> bool:
    return dtype.upper().split("(")[0].strip() in family


def _key_expr(col: str, dtype: str) -> str:
    """A raw id column as a normalised VARCHAR key (float ids like 12.0 -> '12')."""
    c = _ident(col)
    if _is_type(dtype, _FLOAT_TYPES):
        return f"CAST(TRY_CAST({c} AS BIGINT) AS VARCHAR)"
    return f"NULLIF(trim(CAST({c} AS VARCHAR)), '')"


def _status_key_expr(col: str) -> str:
    """Raw status as a lookup key: integers (also 2.0 / '2') -> '2', text -> lower/trimmed."""
    c = _ident(col)
    d = f"TRY_CAST({c} AS DOUBLE)"
    integral = (
        f"CASE WHEN {d} = floor({d}) AND NOT isnan({d}) AND NOT isinf({d}) "
        f"THEN CAST(TRY_CAST({d} AS BIGINT) AS VARCHAR) END"
    )
    return f"COALESCE({integral}, lower(trim(CAST({c} AS VARCHAR))))"


def _epoch_expr(x: str) -> str:
    """Epoch seconds or milliseconds (numeric SQL expression) -> TIMESTAMPTZ."""
    return (
        f"CASE WHEN {x} IS NULL OR isnan({x}) OR {x} <= 0 OR {x} >= 1e14 THEN NULL "
        f"WHEN {x} >= 1e11 THEN to_timestamp({x} / 1000.0) ELSE to_timestamp({x}) END"
    )


def _timestamp_expr(col: str, dtype: str) -> str:
    """Any timestamp-like column -> TIMESTAMPTZ (naive values are taken as UTC)."""
    c = _ident(col)
    t = dtype.upper()
    if t.startswith("TIMESTAMP") or t == "DATE":
        return f"CAST({c} AS TIMESTAMPTZ)"
    if _is_type(t, _INT_TYPES) or _is_type(t, _FLOAT_TYPES):
        return _epoch_expr(f"CAST({c} AS DOUBLE)")
    # text: ISO strings, or epoch numbers stored as text
    return f"COALESCE(TRY_CAST({c} AS TIMESTAMPTZ), {_epoch_expr(f'TRY_CAST({c} AS DOUBLE)')})"


def _normalise_status_key(key: Any) -> str:
    s = str(key).strip().lower()
    try:
        f = float(s)
    except ValueError:
        return s
    return str(int(f)) if f.is_integer() else s


def _status_map_frame(status_map: dict) -> pd.DataFrame:
    rows = []
    for raw, code in status_map.items():
        code = int(code)
        if code not in _VALID_CODES:
            raise ValueError(f"status_map[{raw!r}] = {code} is not a canonical status code {_VALID_CODES}")
        rows.append((_normalise_status_key(raw), code))
    df = pd.DataFrame(rows, columns=["raw_value", "code"]).drop_duplicates("raw_value", keep="last")
    return df.astype({"raw_value": object, "code": "int8"})


def _resolve(cfg: Config, p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else cfg.root / path


# ---------------------------------------------------------------------------
# inspect_raw
# ---------------------------------------------------------------------------


def inspect_raw(path: str | Path, n: int = 5, sample_rows: int = 200_000, max_categories: int = 25) -> str:
    """Human-readable report of a raw dump, so the ``[ingest]`` mapping can be filled in.

    Shows the schema, the row count (from parquet metadata, so it is instant on a
    12 GB file; CSVs above 512 MB get a size-based estimate), the first ``n`` rows
    and, over the first ``sample_rows`` rows, null rates, distinct counts, min/max
    for numeric columns and value counts for columns with at most
    ``max_categories`` distinct values (this exposes the status encoding and the
    score range).
    """
    path = Path(path)
    fmt = _detect_format(path)
    con = _connect()
    src = _reader(path, fmt)
    lines: list[str] = [f"File: {path}  (format: {fmt})"]
    if path.exists():
        lines.append(f"Size: {path.stat().st_size / 1e6:,.1f} MB")

    cols = _columns(con, src)
    lines.append("")
    lines.append("Schema:")
    width = max((len(c) for c in cols), default=0)
    for name, dtype in cols.items():
        lines.append(f"  {name:<{width}}  {dtype}")

    lines.append("")
    lines.append(f"Rows: {_row_count(con, path, fmt, src)}")

    con.execute(f"CREATE TEMP TABLE sample AS SELECT * FROM {src} LIMIT {int(sample_rows)}")
    n_sample = con.execute("SELECT count(*) FROM sample").fetchone()[0]
    head = con.execute(f"SELECT * FROM sample LIMIT {int(n)}").df()
    lines.append("")
    lines.append(f"First {len(head)} rows:")
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        lines.extend("  " + ln for ln in head.to_string(index=False).splitlines())

    lines.append("")
    lines.append(f"Column profile (first {n_sample:,} rows):")
    if n_sample and cols:
        aggs = []
        for c in cols:
            q = _ident(c)
            aggs.append(f"count({q})")
            aggs.append(f"count(DISTINCT {q})")
        stats = con.execute(f"SELECT {', '.join(aggs)} FROM sample").fetchone()
        for i, (name, dtype) in enumerate(cols.items()):
            non_null, n_distinct = stats[2 * i], stats[2 * i + 1]
            line = f"  {name:<{width}}  null {100.0 * (n_sample - non_null) / n_sample:5.1f}%  distinct {n_distinct:,}"
            if _is_type(dtype, _INT_TYPES + _FLOAT_TYPES) or dtype.upper().startswith(("TIMESTAMP", "DATE")):
                lo, hi = con.execute(f"SELECT min({_ident(name)}), max({_ident(name)}) FROM sample").fetchone()
                line += f"  min {lo}  max {hi}"
            lines.append(line)
            if 0 < n_distinct <= max_categories:
                vc = con.execute(
                    f"SELECT {_ident(name)} AS v, count(*) AS n FROM sample GROUP BY 1 ORDER BY 2 DESC, 1"
                ).fetchall()
                lines.append("      values: " + ", ".join(f"{v!r}: {cnt:,}" for v, cnt in vc))
    con.close()
    return "\n".join(lines)


def _row_count(con: duckdb.DuckDBPyConnection, path: Path, fmt: str, src: str) -> str:
    if fmt == "parquet":
        try:
            n = con.execute(f"SELECT sum(num_rows) FROM parquet_file_metadata({_lit(path)})").fetchone()[0]
            return f"{int(n or 0):,}"
        except duckdb.Error:  # pragma: no cover - old DuckDB without parquet_file_metadata
            return f"{con.execute(f'SELECT count(*) FROM {src}').fetchone()[0]:,}"
    size = path.stat().st_size if path.exists() else 0
    if size <= _CSV_EXACT_COUNT_BYTES:
        return f"{con.execute(f'SELECT count(*) FROM {src}').fetchone()[0]:,}"
    # estimate from the average line length of the first ~16 MB
    with open(path, "rb") as f:
        chunk = f.read(16 * 1024 * 1024)
    n_lines = max(chunk.count(b"\n"), 1)
    return f"~{int(size / (len(chunk) / n_lines)):,} (estimated from file size)"


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------


def ingest(cfg: Config) -> dict:
    """Map the raw dump described by ``cfg['ingest']`` onto ``schema.INTERACTION_COLS``.

    Writes ``<processed>/interactions.parquet`` (sorted by ``user_key, anime_id``)
    and, when ``username_source`` is set, ``<processed>/users.parquet``.

    Rules:
      * statuses go through ``status_map`` (string keys; numeric and text encodings
        both work); rows with an unknown status are dropped and counted;
      * scores become 0..10 (missing / non-numeric / out of range -> 0 = unscored);
      * ``updated_col = ""`` (or a missing column) gives null timestamps;
        ``watched_col = ""`` (or a missing column) gives ``num_watched = -1``;
      * duplicate (user, anime) rows keep the most recently updated entry;
      * users outside ``[min_user_entries, max_user_entries]`` are dropped, then at
        most ``sample_users`` users are kept by a deterministic hash of
        ``(user, seed)`` (0 = keep all);
      * ``user_key`` is dense 0..U-1 in hash order.

    Returns a dict of summary counts (also logged).
    """
    ic = cfg.section("ingest")
    source = _resolve(cfg, ic["source"])
    fmt = _detect_format(source, ic.get("format") or None)
    out_dir = cfg.path("processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not any(ch in str(source) for ch in "*?[") and not source.exists():
        raise FileNotFoundError(f"raw dump not found: {source}")

    con = _connect(cfg, memory_limit=str(ic.get("memory_limit", "12GB")))
    try:
        src = _reader(source, fmt, all_varchar=(fmt == "csv"))
        con.execute(f"CREATE VIEW raw AS SELECT * FROM {src}")
        cols = _columns(con, "raw")

        def required(key: str) -> str:
            name = ic.get(key, "")
            if not name or name not in cols:
                raise ValueError(f"[ingest] {key} = {name!r} is not a column of {source.name}: {list(cols)}")
            return name

        def optional(key: str) -> str | None:
            name = ic.get(key, "")
            if not name:
                return None
            if name not in cols:
                log.warning("[ingest] %s = %r not found in %s; treating it as absent", key, name, source.name)
                return None
            return name

        user_col, anime_col, status_col = required("user_col"), required("anime_col"), required("status_col")
        score_col = optional("score_col")
        updated_col, watched_col = optional("updated_col"), optional("watched_col")

        con.register("status_map_df", _status_map_frame(dict(ic.get("status_map", {}))))
        con.execute(
            "CREATE TEMP TABLE status_map AS SELECT raw_value::VARCHAR AS raw_value, "
            "code::TINYINT AS code FROM status_map_df"
        )
        con.unregister("status_map_df")

        score_raw = f"TRY_CAST({_ident(score_col)} AS DOUBLE)" if score_col else "CAST(0 AS DOUBLE)"
        updated = _timestamp_expr(updated_col, cols[updated_col]) if updated_col else "CAST(NULL AS TIMESTAMPTZ)"
        watched = (
            f"CAST(LEAST(GREATEST(COALESCE(TRY_CAST(TRY_CAST({_ident(watched_col)} AS DOUBLE) "
            f"AS BIGINT), -1), -1), 32767) AS SMALLINT)"
            if watched_col
            else "CAST(-1 AS SMALLINT)"
        )

        con.execute(f"""
            CREATE TEMP TABLE staged AS
            WITH base AS (
                SELECT {_key_expr(user_col, cols[user_col])} AS user_raw,
                       TRY_CAST(TRY_CAST({_ident(anime_col)} AS DOUBLE) AS INTEGER) AS anime_id,
                       {_status_key_expr(status_col)} AS status_key,
                       {score_raw} AS score_raw,
                       {watched} AS num_watched,
                       {updated} AS updated_at
                FROM raw
            )
            SELECT b.user_raw, b.anime_id, m.code AS status,
                   CASE WHEN b.score_raw IS NULL OR isnan(b.score_raw) OR b.score_raw < 0 OR b.score_raw > 10
                        THEN CAST(0 AS TINYINT) ELSE CAST(round(b.score_raw) AS TINYINT) END AS score,
                   (b.score_raw IS NOT NULL AND (b.score_raw < 0 OR b.score_raw > 10)) AS bad_score,
                   b.num_watched, b.updated_at,
                   CASE WHEN m.code IS NULL THEN b.status_key END AS unknown_status
            FROM base b LEFT JOIN status_map m ON b.status_key = m.raw_value
        """)

        (n_raw, n_missing_id, n_unknown_status, n_bad_score, n_null_ts) = con.execute("""
            SELECT count(*),
                   count(*) FILTER (WHERE user_raw IS NULL OR anime_id IS NULL),
                   count(*) FILTER (WHERE user_raw IS NOT NULL AND anime_id IS NOT NULL AND status IS NULL),
                   count(*) FILTER (WHERE bad_score),
                   count(*) FILTER (WHERE updated_at IS NULL)
            FROM staged
        """).fetchone()
        unknown_values = con.execute("""
            SELECT coalesce(unknown_status, '<null>') AS v, count(*) AS n FROM staged
            WHERE status IS NULL AND user_raw IS NOT NULL AND anime_id IS NOT NULL
            GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 10
        """).fetchall()

        con.execute("""
            CREATE TEMP TABLE dedup AS
            SELECT user_raw, anime_id, status, score, num_watched, updated_at
            FROM staged
            WHERE user_raw IS NOT NULL AND anime_id IS NOT NULL AND status IS NOT NULL
            QUALIFY row_number() OVER (
                PARTITION BY user_raw, anime_id
                ORDER BY updated_at DESC NULLS LAST, status, score DESC, num_watched DESC) = 1
        """)
        con.execute("DROP TABLE staged")
        n_valid = n_raw - n_missing_id - n_unknown_status
        n_dedup = con.execute("SELECT count(*) FROM dedup").fetchone()[0]

        min_e = int(ic.get("min_user_entries", 0) or 0)
        max_e = int(ic.get("max_user_entries", 0) or 0)
        sample = int(ic.get("sample_users", 0) or 0)
        seed = int(ic.get("seed", 42))
        where = [f"n_entries >= {min_e}"]
        if max_e > 0:
            where.append(f"n_entries <= {max_e}")
        limit = f"LIMIT {sample}" if sample > 0 else ""
        con.execute(f"""
            CREATE TEMP TABLE user_counts AS
            SELECT user_raw, CAST(count(*) AS INTEGER) AS n_entries,
                   md5(user_raw || '|' || {_lit(str(seed))}) AS h
            FROM dedup GROUP BY user_raw
        """)
        con.execute(f"""
            CREATE TEMP TABLE kept AS
            SELECT user_raw, n_entries,
                   CAST(row_number() OVER (ORDER BY h, user_raw) - 1 AS INTEGER) AS user_key
            FROM (SELECT * FROM user_counts WHERE {" AND ".join(where)} ORDER BY h, user_raw {limit})
        """)
        n_users_raw = con.execute("SELECT count(*) FROM user_counts").fetchone()[0]
        n_users_eligible = con.execute(f"SELECT count(*) FROM user_counts WHERE {' AND '.join(where)}").fetchone()[0]
        n_users = con.execute("SELECT count(*) FROM kept").fetchone()[0]

        out_path = out_dir / "interactions.parquet"
        tmp_path = out_dir / "interactions.parquet.tmp"
        con.execute(f"""
            COPY (
                SELECT k.user_key AS user_key,
                       CAST(d.anime_id AS INTEGER) AS anime_id,
                       CAST(d.status AS TINYINT) AS status,
                       CAST(d.score AS TINYINT) AS score,
                       CAST(d.num_watched AS SMALLINT) AS num_watched,
                       CAST(d.updated_at AS TIMESTAMPTZ) AS updated_at
                FROM dedup d JOIN kept k USING (user_raw)
                ORDER BY user_key, anime_id
            ) TO {_lit(tmp_path)} (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1000000)
        """)
        os.replace(tmp_path, out_path)
        n_out = con.execute(f"SELECT count(*) FROM read_parquet({_lit(out_path)})").fetchone()[0]

        users_written = False
        if ic.get("username_source"):
            _write_users(con, cfg, ic, out_dir)
            users_written = True
    finally:
        con.close()

    summary = {
        "source": str(source),
        "n_raw_rows": int(n_raw),
        "n_missing_id": int(n_missing_id),
        "n_unknown_status": int(n_unknown_status),
        "unknown_status_values": {str(v): int(c) for v, c in unknown_values},
        "n_bad_score": int(n_bad_score),
        "n_null_updated_at": int(n_null_ts),
        "n_duplicates": int(n_valid - n_dedup),
        "n_users_raw": int(n_users_raw),
        "n_users_after_filters": int(n_users_eligible),
        "n_users": int(n_users),
        "n_interactions": int(n_out),
        "interactions_path": str(out_path),
        "users_written": users_written,
    }
    log.info("ingest: %s", summary)
    if n_unknown_status:
        log.warning(
            "ingest: dropped %d rows with unmapped statuses %s; extend [ingest] status_map if needed",
            n_unknown_status,
            summary["unknown_status_values"],
        )
    return summary


def _write_users(con: duckdb.DuckDBPyConnection, cfg: Config, ic: dict, out_dir: Path) -> None:
    """``users.parquet``: user_key -> username (from the profile file) and n_entries."""
    path = _resolve(cfg, ic["username_source"])
    fmt = _detect_format(path)
    con.execute(f"CREATE VIEW profiles AS SELECT * FROM {_reader(path, fmt, all_varchar=(fmt == 'csv'))}")
    pcols = _columns(con, "profiles")
    key_col = ic.get("username_user_col") or ic["user_col"]
    name_col = ic.get("username_col") or "username"
    for c in (key_col, name_col):
        if c not in pcols:
            raise ValueError(f"username_source {path.name} has no column {c!r}: {list(pcols)}")
    tmp_path = out_dir / "users.parquet.tmp"
    con.execute(f"""
        COPY (
            SELECT k.user_key AS user_key, p.username AS username, k.n_entries AS n_entries
            FROM kept k LEFT JOIN (
                SELECT {_key_expr(key_col, pcols[key_col])} AS user_raw,
                       any_value(CAST({_ident(name_col)} AS VARCHAR)) AS username
                FROM profiles GROUP BY 1
            ) p USING (user_raw)
            ORDER BY user_key
        ) TO {_lit(tmp_path)} (FORMAT parquet, COMPRESSION zstd)
    """)
    os.replace(tmp_path, out_dir / "users.parquet")
