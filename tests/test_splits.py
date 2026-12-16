"""Tests for animerec.data.splits: fold construction, leakage properties, item stats."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from animerec.config import load_config
from animerec.data.ingest import ingest
from animerec.data.schema import NON_RECOMMENDABLE_MEDIA, grade, shrunk_user_mean
from animerec.data.splits import Split, build_split, compute_item_stats, load_split
from animerec.data.synthetic import write_synthetic
from animerec.models.base import TrainData, UserHistory
from conftest import TINY, TINY_OVERRIDES

T = pd.Timestamp("2025-07-01", tz="UTC")


def _cfg(root: Path, **split_overrides):
    over = {**TINY_OVERRIDES, "split": {**TINY_OVERRIDES["split"], **split_overrides}}
    return load_config(over, root=root)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """Synthetic root, ingested, with the default temporal split built."""
    root = tmp_path_factory.mktemp("split_base")
    write_synthetic(root, **TINY)
    cfg = _cfg(root)
    ingest(cfg)
    split = build_split(cfg)
    inter = pd.read_parquet(root / "data/processed/interactions.parquet")
    anime = pd.read_parquet(root / "data/processed/anime.parquet")
    return {"root": root, "cfg": cfg, "split": split, "inter": inter, "anime": anime}


def _copy_root(base: dict, dst: Path) -> Path:
    """A fresh project root with the same processed inputs (no split)."""
    (dst / "data/processed").mkdir(parents=True)
    for name in ("interactions.parquet", "anime.parquet"):
        shutil.copy(base["root"] / "data/processed" / name, dst / "data/processed" / name)
    return dst


def _user_means(inter: pd.DataFrame, global_mean: float) -> pd.Series:
    """Shrunk mean over all of each user's scored entries (the label definition)."""
    sc = inter.assign(s=inter["score"].astype(float), n=(inter["score"] > 0).astype(float))
    agg = sc.groupby("user_key")[["s", "n"]].sum()
    return pd.Series(
        shrunk_user_mean(agg["s"].to_numpy(), agg["n"].to_numpy(), global_mean).astype(np.float32), index=agg.index
    )


def _with_item_idx(df: pd.DataFrame, split: Split) -> pd.DataFrame:
    return df.merge(split.items[["item_idx", "anime_id"]], on="anime_id", how="inner")


# ---------------------------------------------------------------------------
# Item index
# ---------------------------------------------------------------------------


def test_item_index_covers_catalogue(base):
    items, anime = base["split"].items, base["anime"]
    assert list(items.columns) == [
        "item_idx",
        "anime_id",
        "n_train",
        "is_warm",
        "aired_before_cutoff",
        "recommendable",
        "start_ts",
    ]
    assert items["item_idx"].tolist() == list(range(len(anime)))
    assert items["anime_id"].tolist() == sorted(anime["anime_id"].tolist())
    assert str(items["start_ts"].dtype) == "datetime64[us, UTC]"
    a = anime.set_index("anime_id").loc[items["anime_id"]]
    assert (items["recommendable"].to_numpy() == ~a["media_type"].isin(NON_RECOMMENDABLE_MEDIA).to_numpy()).all()
    assert (items["start_ts"].dt.strftime("%Y-%m-%d").to_numpy() == a["start_date"].to_numpy()).all()
    assert (items["aired_before_cutoff"] == (items["start_ts"] < T)).all()
    assert base["split"].n_items == len(anime)


def test_warm_flags_and_counts_from_train(base):
    split = base["split"]
    train = split.train()
    n_train = np.bincount(train["item_idx"], minlength=split.n_items)
    assert (split.items["n_train"].to_numpy() == n_train).all()
    min_users = base["cfg"]["split"]["min_item_users"]
    assert (split.items["is_warm"].to_numpy() == (n_train >= min_users)).all()
    assert split.meta["n_warm_items"] == int(split.items["is_warm"].sum())


# ---------------------------------------------------------------------------
# Leakage properties of the temporal split
# ---------------------------------------------------------------------------


def test_folds_are_disjoint(base):
    split = base["split"]
    train_u = set(split.train()["user_key"].unique())
    ranker_u = set(split.targets("ranker")["user_key"].unique())
    test_u = set(split.targets("test")["user_key"].unique())
    assert train_u and ranker_u and test_u
    assert not (train_u & ranker_u) and not (train_u & test_u) and not (ranker_u & test_u)
    assert split.meta["n_train_users"] == len(train_u)
    assert split.meta["n_ranker_users"] == len(ranker_u)
    assert split.meta["n_test_users"] == len(test_u)
    # roughly the configured fractions of the 600 users
    assert 20 < len(test_u) < 100 and 20 < len(ranker_u) < 100


def test_no_train_or_history_row_at_or_after_cutoff(base):
    split = base["split"]
    train = split.train()
    assert len(train) > 0
    assert (train["updated_at"] < T).all()
    for fold in ("ranker", "test"):
        assert (split.history_frame(fold)["updated_at"] < T).all()
    # and nothing pre-cutoff from train users was lost
    inter = _with_item_idx(base["inter"], split)
    train_users = train["user_key"].unique()
    expected = inter[inter["user_key"].isin(train_users) & (inter["updated_at"] < T)]
    assert len(expected) == len(train)


def test_targets_are_post_cutoff_positives_on_eligible_items(base):
    split = base["split"]
    inter = _with_item_idx(base["inter"], split)
    items = split.items.set_index("item_idx")
    gm = split.meta["global_mean"]
    for fold in ("ranker", "test"):
        tgt = split.targets(fold)
        assert list(tgt.columns) == ["user_key", "item_idx", "status", "score", "grade"]
        assert len(tgt) > 0 and (tgt["grade"] >= 1).all()
        assert items.loc[tgt["item_idx"], "aired_before_cutoff"].all()
        assert items.loc[tgt["item_idx"], "recommendable"].all()
        joined = tgt.merge(inter, on=["user_key", "item_idx"], suffixes=("", "_raw"), validate="1:1")
        assert (joined["updated_at"] >= T).all()
        assert (joined["status"] == joined["status_raw"]).all() and (joined["score"] == joined["score_raw"]).all()
        # grades use the user's shrunk mean over ALL their scored entries and the train global mean
        um = _user_means(inter, gm)
        g = grade(tgt["score"].to_numpy(), tgt["status"].to_numpy(), um.loc[tgt["user_key"]].to_numpy())
        assert (g == tgt["grade"].to_numpy()).all()
        # every eligible post-cutoff positive of these users is a target (nothing silently lost)
        post = inter[inter["user_key"].isin(tgt["user_key"].unique()) & (inter["updated_at"] >= T)]
        post_g = grade(post["score"].to_numpy(), post["status"].to_numpy(), um.loc[post["user_key"]].to_numpy())
        ok = (
            items.loc[post["item_idx"], "aired_before_cutoff"].to_numpy()
            & items.loc[post["item_idx"], "recommendable"].to_numpy()
        )
        assert int(((post_g >= 1) & ok).sum()) == len(tgt)


def test_eval_user_eligibility_and_histories(base):
    split = base["split"]
    min_history = base["cfg"]["split"]["min_history"]
    for fold in ("ranker", "test"):
        hist = split.histories(fold)
        tgt = split.targets(fold)
        keys = [h.user_key for h in hist]
        assert keys == sorted(keys)
        assert set(keys) == set(tgt["user_key"].unique())
        assert all(isinstance(h, UserHistory) and len(h) >= min_history for h in hist)
        # history and targets never share an item
        hf = split.history_frame(fold)
        assert hf.merge(tgt, on=["user_key", "item_idx"]).empty
        # within a user, entries are ordered oldest -> newest
        assert (hf.groupby("user_key")["updated_at"].apply(lambda s: s.is_monotonic_increasing)).all()


def test_item_stats_from_train_rows_only(base):
    split = base["split"]
    expected = compute_item_stats(split.train(), split.n_items, T)
    pd.testing.assert_frame_equal(split.item_stats, expected)
    assert list(split.item_stats.columns) == [
        "item_idx",
        "n_list",
        "n_scored",
        "mean_score",
        "completion_rate",
        "drop_rate",
        "ptw_rate",
        "log_pop",
        "recent_pop",
    ]


def test_eval_and_future_data_cannot_change_training_inputs(base, tmp_path):
    """Scrambling eval users' rows and train users' post-cutoff rows leaves every train-side output unchanged."""
    root = _copy_root(base, tmp_path)
    split = base["split"]
    inter = base["inter"].copy()
    eval_users = set(split.targets("ranker")["user_key"]) | set(split.targets("test")["user_key"])
    rng = np.random.default_rng(0)
    touch = inter["user_key"].isin(eval_users) | (inter["updated_at"] >= T)
    inter.loc[touch, "score"] = rng.integers(0, 11, int(touch.sum())).astype(np.int8)
    inter.loc[touch, "status"] = np.int8(2)
    inter.to_parquet(root / "data/processed/interactions.parquet", index=False)
    other = build_split(_cfg(root))
    pd.testing.assert_frame_equal(other.train(), split.train())
    pd.testing.assert_frame_equal(other.item_stats, split.item_stats)
    pd.testing.assert_frame_equal(other.items, split.items)
    assert other.meta["global_mean"] == split.meta["global_mean"]


def test_null_timestamps_count_as_pre_cutoff(base, tmp_path):
    root = _copy_root(base, tmp_path)
    inter = base["inter"].copy()
    late = inter["updated_at"] >= T
    inter.loc[late, "updated_at"] = pd.NaT
    inter.to_parquet(root / "data/processed/interactions.parquet", index=False)
    split = build_split(_cfg(root))
    train = split.train()
    assert train["updated_at"].isna().sum() > 0
    # nobody has post-cutoff rows any more, so there are no targets and no eval users
    assert split.meta["n_test_users"] == 0 and split.targets("test").empty
    assert split.histories("test") == []
    assert len(train) == int(inter["user_key"].isin(train["user_key"].unique()).sum())


def test_unknown_anime_rows_are_dropped(base, tmp_path):
    root = _copy_root(base, tmp_path)
    inter = base["inter"]
    bogus = inter.head(7).assign(anime_id=np.int32(999_999))
    pd.concat([inter, bogus]).to_parquet(root / "data/processed/interactions.parquet", index=False)
    split = build_split(_cfg(root))
    assert split.meta["n_unknown_anime_rows"] == 7
    pd.testing.assert_frame_equal(split.train(), base["split"].train())


def test_temporal_split_is_deterministic(base, tmp_path):
    split = build_split(base["cfg"], out_dir=tmp_path / "again")
    pd.testing.assert_frame_equal(split.train(), base["split"].train())
    for fold in ("ranker", "test"):
        pd.testing.assert_frame_equal(split.targets(fold), base["split"].targets(fold))
    other_seed = build_split(_cfg(base["root"], seed=7), out_dir=tmp_path / "seed7")
    assert set(other_seed.targets("test")["user_key"]) != set(base["split"].targets("test")["user_key"])


def test_load_split_roundtrip(base):
    split = base["split"]
    loaded = load_split(split.root)
    assert loaded.meta == split.meta
    pd.testing.assert_frame_equal(loaded.items, split.items)
    pd.testing.assert_frame_equal(loaded.item_stats, split.item_stats)
    td = loaded.train_data()
    assert isinstance(td, TrainData) and td.n_items == split.n_items
    assert list(td.interactions.columns) == ["user_key", "item_idx", "status", "score", "updated_at"]
    assert td.meta["global_mean"] == split.meta["global_mean"]
    for key in (
        "mode",
        "cutoff",
        "seed",
        "global_mean",
        "n_items",
        "n_train_users",
        "n_ranker_users",
        "n_test_users",
        "cold_seasons",
        "created_at",
    ):
        assert key in loaded.meta
    with pytest.raises(ValueError):
        loaded.histories("train")
    with pytest.raises(FileNotFoundError):
        load_split(split.root / "nope")


# ---------------------------------------------------------------------------
# Cold seasons and random mode
# ---------------------------------------------------------------------------


def test_cold_seasons(base):
    cfg, warm = base["cfg"], base["split"]
    split = build_split(cfg, cold_seasons=4)
    assert split.root.name == "split_cold4"
    assert split.root.parent == cfg.path("split").parent
    cold = np.array(split.meta["cold_items"], dtype=int)
    assert len(cold) > 0 and split.meta["cold_seasons"] == 4
    items = split.items.set_index("item_idx")
    start = items.loc[cold, "start_ts"]
    assert ((start >= T - pd.DateOffset(months=12)) & (start < T)).all()
    assert (items.loc[cold, "n_train"] == 0).all() and not items.loc[cold, "is_warm"].any()
    assert not split.train()["item_idx"].isin(cold).any()
    assert (split.item_stats.set_index("item_idx").loc[cold, "n_list"] == 0).all()
    # items outside the window are untouched; cold items are still valid targets
    others = np.setdiff1d(np.arange(split.n_items), cold)
    assert (items.loc[others, "n_train"].to_numpy() == warm.items.set_index("item_idx").loc[others, "n_train"]).all()
    assert items.loc[cold, "aired_before_cutoff"].all()
    assert split.targets("test")["item_idx"].isin(cold).any() or split.targets("ranker")["item_idx"].isin(cold).any()


def test_cold_split_refuses_to_overwrite_main_split(base):
    """Regression: `evaluate --split <main split> --cold-seasons N` used to overwrite the main split."""
    cfg = base["cfg"]
    before = (cfg.path("split") / "meta.json").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="main split"):
        build_split(cfg, cold_seasons=2, out_dir=cfg.path("split"))
    assert (cfg.path("split") / "meta.json").read_text(encoding="utf-8") == before


def test_parse_start_period_partial_dates():
    from animerec.data.splits import parse_start_period

    anime = pd.DataFrame(
        {
            "start_date": ["2025-03-04", "2025", "2025-04", None, None],
            "start_year": [2025, 2025, 2025, 2025, 2024],
            "start_season": ["winter", None, "spring", "summer", None],
        }
    )
    start, end = parse_start_period(anime)
    utc = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731
    assert start.tolist() == [
        utc("2025-03-04"),
        utc("2025-01-01"),
        utc("2025-04-01"),
        utc("2025-07-01"),
        utc("2024-01-01"),
    ]
    assert end.tolist() == [
        utc("2025-03-04"),
        utc("2026-01-01"),
        utc("2025-05-01"),
        utc("2025-10-01"),
        utc("2025-01-01"),
    ]


def test_partial_start_date_containing_cutoff_is_not_aired(base, tmp_path):
    """Regression: '2025' used to parse as 2025-01-01 and count as aired before T=2025-07-01."""
    root = _copy_root(base, tmp_path)
    inter, anime = base["inter"], base["anime"].copy()
    counts = inter["anime_id"].value_counts()
    # a new show nobody listed and a listed one, both with a partial date whose period contains T
    amb_unlisted, amb_listed = int(anime["anime_id"].max()) + 1, int(counts.index[0])
    whole_year_before = int(counts.index[1])
    anime = pd.concat([anime, anime.iloc[[0]].assign(anime_id=np.int32(amb_unlisted))], ignore_index=True)
    sel = anime["anime_id"].isin([amb_unlisted, amb_listed])
    anime.loc[sel, "start_date"] = "2025"
    anime.loc[anime["anime_id"] == whole_year_before, "start_date"] = "2024"
    anime.to_parquet(root / "data/processed/anime.parquet", index=False)
    split = build_split(_cfg(root))
    aired = split.items.set_index("anime_id")["aired_before_cutoff"]
    n_train = split.items.set_index("anime_id")["n_train"]
    assert not aired[amb_unlisted]  # unknown whether it had aired: not eligible
    assert aired[amb_listed] == (n_train[amb_listed] > 0)  # pre-T train rows prove it existed
    assert aired[whole_year_before]  # the whole period lies before T
    cold = build_split(_cfg(root), cold_seasons=4)
    cold_ids = set(cold.items.loc[cold.meta["cold_items"], "anime_id"])
    assert amb_unlisted not in cold_ids and amb_listed not in cold_ids


def test_random_mode_without_timestamps(base, tmp_path):
    root = _copy_root(base, tmp_path)
    inter = base["inter"].copy()
    inter["updated_at"] = pd.Series(pd.NaT, index=inter.index, dtype="datetime64[us, UTC]")
    inter.to_parquet(root / "data/processed/interactions.parquet", index=False)
    with pytest.raises(ValueError, match="random"):
        build_split(_cfg(root))
    cfg = _cfg(root, mode="random", random_holdout_frac=0.25)
    split = build_split(cfg)
    assert split.meta["mode"] == "random"
    inter = _with_item_idx(inter, split)
    train = split.train()
    train_users = train["user_key"].unique()
    assert len(train) == int(inter["user_key"].isin(train_users).sum())  # all train-user rows
    for fold in ("ranker", "test"):
        tgt, hist = split.targets(fold), split.history_frame(fold)
        assert (tgt["grade"] >= 1).all()
        assert hist.merge(tgt, on=["user_key", "item_idx"]).empty
        assert not set(tgt["user_key"]) & set(train_users)
        # history + targets reconstruct the user's full list
        users = tgt["user_key"].unique()
        assert len(hist) + len(tgt) == int(inter["user_key"].isin(users).sum())
        # max(1, round(25%)) of each user's eligible positives are held out
        um = _user_means(inter, split.meta["global_mean"])
        hg = grade(hist["score"].to_numpy(), hist["status"].to_numpy(), um.loc[hist["user_key"]].to_numpy())
        ok = split.items.set_index("item_idx").loc[hist["item_idx"], ["aired_before_cutoff", "recommendable"]]
        hist_pos = hist[(hg >= 1) & ok.all(axis=1).to_numpy()].groupby("user_key").size()
        n_tgt = tgt.groupby("user_key").size()
        n_pos = n_tgt + hist_pos.reindex(n_tgt.index, fill_value=0)
        assert (n_tgt == np.maximum(1, np.rint(0.25 * n_pos)).astype(int)).all()
    frac = len(split.targets("test")) / (len(split.targets("test")) + len(split.history_frame("test")))
    assert 0.05 < frac < 0.4
    again = build_split(cfg, out_dir=tmp_path / "again")
    pd.testing.assert_frame_equal(again.targets("test"), split.targets("test"))


# ---------------------------------------------------------------------------
# compute_item_stats unit test
# ---------------------------------------------------------------------------


def test_compute_item_stats_values():
    ts = pd.to_datetime(["2025-06-01", "2025-06-15", "2024-01-01", None, "2025-06-20"], utc=True)
    train = pd.DataFrame(
        {
            "user_key": [0, 1, 2, 3, 4],
            "item_idx": [0, 0, 0, 1, 1],
            "status": np.array([2, 4, 6, 2, 2], np.int8),
            "score": np.array([10, 2, 0, 8, 0], np.int8),
            "updated_at": ts,
        }
    )
    st = compute_item_stats(train, 3, T, shrink=10.0)
    gm = (10 + 2 + 8) / 3
    assert st["n_list"].tolist() == [3, 2, 0] and st["n_scored"].tolist() == [2, 1, 0]
    assert np.isclose(st.loc[0, "mean_score"], (12 + 10 * gm) / 12)
    assert np.isclose(st.loc[2, "mean_score"], gm)  # no data -> global mean
    assert np.allclose(st["completion_rate"], [1 / 3, 1.0, 0.0])
    assert np.allclose(st["drop_rate"], [1 / 3, 0, 0]) and np.allclose(st["ptw_rate"], [1 / 3, 0, 0])
    assert np.allclose(st["log_pop"], np.log1p([3, 2, 0]))
    assert np.allclose(st["recent_pop"], np.log1p([2, 1, 0]))  # 2024 and null rows are not recent
    assert np.allclose(compute_item_stats(train, 3, None)["recent_pop"], 0)
