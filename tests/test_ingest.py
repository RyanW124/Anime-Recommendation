"""Tests for animerec.data.ingest (DuckDB raw dump -> canonical interactions)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from animerec.config import load_config
from animerec.data.ingest import ingest, inspect_raw
from animerec.data.schema import INTERACTION_COLS, Status
from animerec.data.synthetic import SYNTHETIC_INGEST


def _read_interactions(root: Path) -> pd.DataFrame:
    return pd.read_parquet(root / "data/processed/interactions.parquet")


def _check_schema(df: pd.DataFrame) -> None:
    assert list(df.columns) == list(INTERACTION_COLS)
    for col, dtype in INTERACTION_COLS.items():
        assert str(df[col].dtype) == dtype, (col, df[col].dtype)
    assert set(df["status"].unique()) <= {int(s) for s in Status}
    assert df["score"].between(0, 10).all()
    assert not df.duplicated(["user_key", "anime_id"]).any()
    keys = np.sort(df["user_key"].unique())
    assert np.array_equal(keys, np.arange(len(keys)))  # dense 0..U-1


def _cfg(root: Path, **ingest_overrides):
    return load_config(
        {"ingest": {**SYNTHETIC_INGEST, "min_user_entries": 1, "max_user_entries": 0, **ingest_overrides}}, root=root
    )


def test_ingest_synthetic_parquet(tiny_cfg, tiny_root, synthetic):
    summary = ingest(tiny_cfg)
    df = _read_interactions(tiny_root)
    _check_schema(df)
    raw = synthetic.raw
    assert summary["n_raw_rows"] == len(raw)
    assert summary["n_unknown_status"] == 0
    assert summary["n_interactions"] == len(df) == len(raw)  # nothing filtered at min_user_entries=3
    assert summary["n_users"] == raw["user_id"].nunique()
    # values survive the mapping: per-status counts and score sums are unchanged
    assert df["status"].value_counts().sort_index().tolist() == raw["status"].value_counts().sort_index().tolist()
    assert int(df["score"].sum()) == int(raw["score"].sum())
    assert df["updated_at"].notna().all()
    assert df["updated_at"].min() == raw["updated_at"].min().floor("us")
    assert (df["num_watched"] >= 0).all()
    # sorted by user then anime, no usernames written
    assert df.equals(df.sort_values(["user_key", "anime_id"]).reset_index(drop=True))
    assert not (tiny_root / "data/processed/users.parquet").exists()


def test_ingest_csv_text_status_no_timestamps_no_watched(tmp_path):
    rows = [
        # user, anime, status, score
        ("alice", 1, "Completed", 9),
        ("alice", 2, "watching", 0),
        ("alice", 3, "plan_to_watch", None),
        ("alice", 4, "bogus", 7),  # unknown status -> dropped, counted
        ("bob", 1, "dropped", 3),
        ("bob", 2, " on_hold ", 11),  # out-of-range score -> 0
        ("bob", 2, "completed", 8),  # duplicate (user, anime) -> one row kept
        ("carol", 5, "completed", 7.0),
        (None, 6, "completed", 7),  # missing user -> dropped
    ]
    raw = pd.DataFrame(rows, columns=["user", "anime", "my_status", "my_score"])
    src = tmp_path / "data/raw/dump.csv"
    src.parent.mkdir(parents=True)
    raw.to_csv(src, index=False)
    cfg = _cfg(
        tmp_path,
        source="data/raw/dump.csv",
        format="csv",
        user_col="user",
        anime_col="anime",
        status_col="my_status",
        score_col="my_score",
        updated_col="",
        watched_col="num_watched_episodes",
    )  # configured but absent -> -1
    summary = ingest(cfg)
    df = _read_interactions(tmp_path)
    _check_schema(df)
    assert summary["n_raw_rows"] == len(raw)
    assert summary["n_unknown_status"] == 1
    assert summary["unknown_status_values"] == {"bogus": 1}
    assert summary["n_missing_id"] == 1
    assert summary["n_duplicates"] == 1
    assert summary["n_bad_score"] == 1
    assert summary["n_users"] == 3
    assert len(df) == 6  # alice 3, bob 2, carol 1
    assert df["updated_at"].isna().all()
    assert (df["num_watched"] == -1).all()
    # text statuses are case/whitespace-insensitive
    assert sorted(df["status"].tolist()) == [1, 2, 2, 2, 4, 6]
    # scores: NaN -> 0, 7.0 -> 7; the duplicate (bob, 2) keeps exactly one row
    assert df.loc[df["anime_id"] == 3, "score"].item() == 0
    assert df.loc[df["anime_id"] == 5, "score"].item() == 7
    assert df.groupby("user_key").size().sort_values().tolist() == [1, 2, 3]


def test_ingest_numeric_float_status_and_epoch_timestamps(tmp_path):
    raw = pd.DataFrame(
        {
            "uid": [10.0, 10.0, 10.0, 20.0, 20.0, 30.0],
            "aid": [1, 2, 3, 1, 2, 3],
            "st": [2.0, 6.0, np.nan, 4.0, 2.0, 1.0],  # NaN status -> unknown
            "sc": [10, 0, 5, 4, 7, 8],
            "ts": [1_600_000_000, 1_600_000_000_000, 1_500_000_000, 1_500_000_000, 1_700_000_000, 1_650_000_000],
            "eps": [12, 0, 3, 2, 24, 5],
        }
    )
    src = tmp_path / "dump.parquet"
    raw.to_parquet(src, index=False)
    cfg = _cfg(
        tmp_path,
        source=str(src),
        format="parquet",
        user_col="uid",
        anime_col="aid",
        status_col="st",
        score_col="sc",
        updated_col="ts",
        watched_col="eps",
        status_map={"1": 1, "2": 2, "4": 4, "6": 6},
    )
    summary = ingest(cfg)
    df = _read_interactions(tmp_path)
    _check_schema(df)
    assert summary["n_unknown_status"] == 1 and len(df) == 5
    # seconds and milliseconds epochs both decode to the same instant
    t = pd.Timestamp(1_600_000_000, unit="s", tz="UTC")
    assert (df["updated_at"] == t).sum() == 2
    assert df["num_watched"].tolist().count(24) == 1


def test_ingest_user_filters(tmp_path, synthetic):
    root = tmp_path
    (root / "data/raw").mkdir(parents=True)
    synthetic.raw.to_parquet(root / "data/raw/ulist_anime.parquet", index=False)
    per_user = synthetic.raw.groupby("user_id").size()
    lo, hi = int(per_user.quantile(0.25)), int(per_user.quantile(0.75))
    summary = ingest(_cfg(root, min_user_entries=lo, max_user_entries=hi))
    df = _read_interactions(root)
    expected = per_user[(per_user >= lo) & (per_user <= hi)]
    assert summary["n_users"] == len(expected) == df["user_key"].nunique()
    sizes = df.groupby("user_key").size()
    assert sizes.between(lo, hi).all()
    assert sorted(sizes.tolist()) == sorted(expected.tolist())


def test_ingest_user_sample_is_deterministic(tmp_path, synthetic):
    root = tmp_path
    (root / "data/raw").mkdir(parents=True)
    synthetic.raw.to_parquet(root / "data/raw/ulist_anime.parquet", index=False)

    def run(seed: int) -> pd.DataFrame:
        ingest(_cfg(root, sample_users=50, seed=seed))
        return _read_interactions(root)

    a, b, c = run(1), run(1), run(2)
    assert a["user_key"].nunique() == 50
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)
    # the sample is a set of whole users from the raw dump
    raw_lists = synthetic.raw.groupby("user_id")["anime_id"].apply(lambda s: tuple(sorted(s)))
    got = a.groupby("user_key")["anime_id"].apply(lambda s: tuple(sorted(s)))
    assert set(got) <= set(raw_lists)


def test_ingest_writes_usernames(tmp_path):
    raw = pd.DataFrame(
        {"user_id": [1, 1, 2, 2, 3], "anime_id": [5, 6, 5, 7, 8], "status": [2, 2, 1, 6, 2], "score": [8, 7, 0, 0, 9]}
    )
    (tmp_path / "data/raw").mkdir(parents=True)
    raw.to_parquet(tmp_path / "data/raw/list.parquet", index=False)
    pd.DataFrame({"uid": [1, 2, 3, 3], "name": ["ann", "ben", "cat", "cat"]}).to_csv(
        tmp_path / "data/raw/profiles.csv", index=False
    )
    cfg = _cfg(
        tmp_path,
        source="data/raw/list.parquet",
        updated_col="",
        watched_col="",
        username_source="data/raw/profiles.csv",
        username_user_col="uid",
        username_col="name",
    )
    summary = ingest(cfg)
    assert summary["users_written"]
    users = pd.read_parquet(tmp_path / "data/processed/users.parquet")
    assert list(users.columns) == ["user_key", "username", "n_entries"]
    assert sorted(users["username"]) == ["ann", "ben", "cat"]
    df = _read_interactions(tmp_path)
    merged = df.groupby("user_key").size().rename("n").reset_index().merge(users, on="user_key")
    assert (merged["n"] == merged["n_entries"]).all()


def test_ingest_missing_required_column(tmp_path, synthetic):
    (tmp_path / "data/raw").mkdir(parents=True)
    synthetic.raw.to_parquet(tmp_path / "data/raw/ulist_anime.parquet", index=False)
    with pytest.raises(ValueError, match="user_col"):
        ingest(_cfg(tmp_path, user_col="username"))


def test_ingest_rejects_bad_status_map(tmp_path, synthetic):
    (tmp_path / "data/raw").mkdir(parents=True)
    synthetic.raw.to_parquet(tmp_path / "data/raw/ulist_anime.parquet", index=False)
    with pytest.raises(ValueError, match="canonical status"):
        ingest(_cfg(tmp_path, status_map={"1": 5}))


def test_inspect_raw_parquet(tiny_root, synthetic):
    report = inspect_raw(tiny_root / "data/raw/ulist_anime.parquet", n=3)
    assert f"Rows: {len(synthetic.raw):,}" in report
    for col in synthetic.raw.columns:
        assert col in report
    assert "values:" in report  # status / score value counts are shown
    assert "null" in report and "distinct" in report


def test_inspect_raw_csv(tmp_path):
    df = pd.DataFrame({"user": ["a", "b", "c"], "anime": [1, 2, 3], "status": ["completed", "watching", "dropped"]})
    path = tmp_path / "x.csv"
    df.to_csv(path, index=False)
    report = inspect_raw(path)
    assert "Rows: 3" in report
    assert "'completed'" in report


def test_ingest_csv_iso_timestamps(tmp_path):
    raw = pd.DataFrame(
        {
            "user_id": [1, 1, 2],
            "anime_id": [10, 11, 10],
            "status": [2, 2, 4],
            "score": [7, 8, 2],
            "updated_at": ["2024-01-02 03:04:05+00:00", "2024-01-02T05:04:05+02:00", "not a date"],
            "num_watched_episodes": [12, 3, ""],
        }
    )
    (tmp_path / "data/raw").mkdir(parents=True)
    raw.to_csv(tmp_path / "data/raw/dump.csv", index=False)
    ingest(_cfg(tmp_path, source="data/raw/dump.csv", format="csv"))
    df = _read_interactions(tmp_path)
    _check_schema(df)
    t = pd.Timestamp("2024-01-02 03:04:05", tz="UTC")
    assert (df["updated_at"] == t).sum() == 2  # offsets are normalised to UTC
    assert df["updated_at"].isna().sum() == 1  # unparseable -> null, row kept
    assert sorted(df["num_watched"].tolist()) == [-1, 3, 12]
