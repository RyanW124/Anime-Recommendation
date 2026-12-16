"""Tests for animerec.ranker: features, LightGBM ranker, training frame and ranked pipeline.

Everything is built from small hand-made frames and stub sources so these tests
do not depend on the splits / features / models modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from animerec.candidates import generate_candidates
from animerec.data.schema import Status
from animerec.models.base import UserHistory
from animerec.ranker import (
    CATEGORICAL_FEATURES,
    FRANCHISE_FEATURES,
    RankedPipeline,
    Ranker,
    build_features,
    make_training_frame,
    ndcg_by_group,
    source_baselines,
    train_ranker,
)

C, D, P = int(Status.COMPLETED), int(Status.DROPPED), int(Status.PLAN_TO_WATCH)
RANKER_CFG = {
    "n_estimators": 40,
    "num_leaves": 15,
    "learning_rate": 0.1,
    "early_stopping_rounds": 10,
    "min_child_samples": 10,
    "seed": 0,
    "n_jobs": 2,
}


@dataclass
class FakeFeatures:
    """Duck-typed stand-in for animerec.data.features.ItemFeatures."""

    genre_idx: np.ndarray
    studio_idx: np.ndarray
    text: np.ndarray
    cat: dict = field(default_factory=dict)
    numeric: np.ndarray | None = None
    numeric_names: list = field(default_factory=list)

    @property
    def n_items(self) -> int:
        return len(self.genre_idx)


class FixedScores:
    """Stub candidate source: a fixed [n_users, n_items] matrix looked up by user_key."""

    def __init__(self, name: str, matrix: np.ndarray) -> None:
        self.name = name
        self.matrix = np.asarray(matrix, dtype=np.float32)

    def fit(self, data):
        return self

    def score(self, histories):
        return self.matrix[[h.user_key for h in histories]].copy()

    def save(self, path):  # pragma: no cover
        raise NotImplementedError

    @classmethod
    def load(cls, path):  # pragma: no cover
        raise NotImplementedError


@dataclass
class StubSplit:
    """Duck-typed stand-in for animerec.data.splits.Split."""

    items: pd.DataFrame
    item_stats: pd.DataFrame
    meta: dict
    hist: dict
    tg: dict

    def histories(self, fold):
        return self.hist[fold]

    def targets(self, fold):
        return self.tg[fold]

    @property
    def n_items(self) -> int:
        return len(self.items)


# ---------------------------------------------------------------------------
# A synthetic task: users love one genre; targets are unseen items of that genre.
# Sources: a popularity source with no signal and a weakly informative noisy source.
# The ranker can only win by using the history-based genre affinity feature.
# ---------------------------------------------------------------------------
N_ITEMS, N_GENRES = 120, 6


def make_task(n_users: int = 360, seed: int = 0):
    rng = np.random.default_rng(seed)
    item_genre = np.arange(N_ITEMS) % N_GENRES + 1
    feats = FakeFeatures(
        genre_idx=np.stack([item_genre, np.zeros(N_ITEMS, dtype=int)], axis=1),
        studio_idx=rng.integers(1, 5, size=(N_ITEMS, 1)),
        text=np.zeros((N_ITEMS, 4), dtype=np.float32),
        cat={
            "media_type": rng.integers(1, 4, N_ITEMS),
            "source": rng.integers(1, 5, N_ITEMS),
            "rating": rng.integers(1, 3, N_ITEMS),
            "year_bucket": rng.integers(1, 8, N_ITEMS),
            "episodes_bucket": rng.integers(1, 4, N_ITEMS),
        },
    )
    items = pd.DataFrame(
        {
            "item_idx": np.arange(N_ITEMS),
            "anime_id": 1000 + np.arange(N_ITEMS),
            "aired_before_cutoff": np.arange(N_ITEMS) != N_ITEMS - 1,  # last item unaired -> masked
            "recommendable": True,
            "start_ts": pd.to_datetime("2015-01-01", utc=True) + pd.to_timedelta(rng.integers(0, 3000, N_ITEMS), "D"),
        }
    )
    n_list = rng.integers(10, 1000, N_ITEMS)
    item_stats = pd.DataFrame(
        {
            "item_idx": np.arange(N_ITEMS),
            "n_list": n_list,
            "n_scored": n_list // 2,
            "mean_score": rng.uniform(5, 9, N_ITEMS),
            "completion_rate": rng.uniform(0, 1, N_ITEMS),
            "drop_rate": rng.uniform(0, 0.3, N_ITEMS),
            "ptw_rate": rng.uniform(0, 0.3, N_ITEMS),
            "log_pop": np.log1p(n_list),
            "recent_pop": rng.uniform(0, 3, N_ITEMS),
        }
    )
    fav = rng.integers(1, N_GENRES + 1, n_users)
    histories, target_rows = [], []
    for u in range(n_users):
        in_fav = np.flatnonzero((item_genre == fav[u]) & (np.arange(N_ITEMS) < N_ITEMS - 1))
        others = np.flatnonzero(item_genre != fav[u])
        liked = rng.choice(in_fav, 6, replace=False)
        meh = rng.choice(others, 5, replace=False)
        hist_items = np.concatenate([liked, meh])
        perm = rng.permutation(len(hist_items))
        scores = np.concatenate([rng.integers(8, 11, 6), rng.integers(3, 6, 5)])[perm]
        statuses = np.concatenate([np.full(6, C), np.where(rng.random(5) < 0.5, D, C)])[perm]
        histories.append(UserHistory(hist_items[perm], statuses, scores, user_key=u))
        rest = np.setdiff1d(in_fav, liked)
        tgt = rng.choice(rest, 4, replace=False)
        target_rows += [(u, int(i), C, 9, int(rng.integers(2, 4))) for i in tgt]
    targets = pd.DataFrame(target_rows, columns=["user_key", "item_idx", "status", "score", "grade"])
    pop = np.tile(rng.normal(size=N_ITEMS).astype(np.float32), (n_users, 1))
    noisy = (rng.normal(size=(n_users, N_ITEMS)) + 0.8 * (item_genre[None, :] == fav[:, None])).astype(np.float32)
    sources = {"pop": FixedScores("pop", pop), "noisy": FixedScores("noisy", noisy)}
    return feats, items, item_stats, histories, targets, sources


def make_split(histories, targets, items, item_stats, n_ranker: int):
    folds = {"ranker": histories[:n_ranker], "test": histories[n_ranker:]}
    keys = {f: {h.user_key for h in hs} for f, hs in folds.items()}
    tg = {f: targets[targets.user_key.isin(keys[f])].reset_index(drop=True) for f in folds}
    return StubSplit(
        items=items, item_stats=item_stats, meta={"global_mean": 7.0, "cutoff": "2025-07-01"}, hist=folds, tg=tg
    )


@pytest.fixture(scope="module")
def task():
    return make_task()


# ---------------------------------------------------------------------------
# ndcg helper
# ---------------------------------------------------------------------------
def test_ndcg_by_group():
    labels = np.array([3, 0, 1, 0, 0, 2, 0])
    groups = np.array([4, 3])
    perfect = ndcg_by_group(labels.astype(float), labels, groups, k=20)
    np.testing.assert_allclose(perfect, [1.0, 1.0])
    worst = ndcg_by_group(-labels.astype(float), labels, groups, k=20)
    assert np.all(worst < 1.0)
    # group 2 reversed: the only positive at position 2 of 3 -> 1/log2(4)
    assert worst[1] == pytest.approx(1 / np.log2(4))
    assert len(ndcg_by_group(np.zeros(3), np.zeros(3), np.array([3]))) == 0


# ---------------------------------------------------------------------------
# build_features
# ---------------------------------------------------------------------------
def small_frames():
    feats = FakeFeatures(
        genre_idx=np.array([[1], [1], [2], [2], [1], [2]]),
        studio_idx=np.array([[1]] * 6),
        text=np.zeros((6, 2), dtype=np.float32),
        cat={"media_type": np.array([1, 2, 1, 2, 1, 1])},
    )
    items = pd.DataFrame(
        {
            "item_idx": np.arange(6),
            "anime_id": 10 + np.arange(6),
            "start_ts": pd.to_datetime(
                ["2020-01-01", "2021-01-01", None, "2024-07-01", "2022-01-01", "2023-01-01"], utc=True
            ),
        }
    )
    stats = pd.DataFrame(
        {
            "item_idx": np.arange(6),
            "n_list": [10, 20, 30, 40, 50, 60],
            "mean_score": [7.0, 8.0, 6.0, 7.5, 7.2, 6.8],
            "log_pop": np.log1p([10, 20, 30, 40, 50, 60]),
        }
    )
    franchises = pd.DataFrame(
        {
            "anime_id": [10, 11, 14, 12, 13, 15],
            "franchise_id": [1, 1, 1, 2, 3, 4],
            "order": [0, 1, 2, 0, 0, 0],
            "prequel_ids": [[], [10], [11], [], [], []],
        }
    )
    hs = [UserHistory([0, 2], [C, D], [10, 3], user_key=7), UserHistory([3], [P], [0], user_key=8)]
    return feats, items, stats, franchises, hs


def test_build_features_values_and_alignment():
    feats, items, stats, franchises, hs = small_frames()
    cands = pd.DataFrame(
        {
            "row": [0, 0, 0, 1, 1],
            "user_key": [7, 7, 7, 8, 8],
            "item_idx": [1, 3, 4, 1, 2],
            "n_sources": [1, 1, 1, 1, 1],
            "a_score": [0.9, 0.5, np.nan, 0.2, 0.1],
            "a_rank": [1, 2, 3, 1, 2],
        },
        index=[10, 11, 12, 13, 14],
    )
    ref = pd.Timestamp("2025-01-01", tz="UTC")
    X = build_features(cands, hs, items, stats, feats, franchises, 7.0, ref)
    assert list(X.index) == list(cands.index)
    assert X["a_gap"].tolist()[:2] == pytest.approx([0.0, 0.4])
    assert np.isnan(X.loc[12, "a_score"])
    # user stats from history only
    assert X.loc[10, "u_n_entries"] == 2 and X.loc[10, "u_n_scored"] == 2
    assert X.loc[10, "u_drop_rate"] == pytest.approx(0.5)
    assert X.loc[10, "u_mean"] == pytest.approx((13 + 35) / 7)
    assert X.loc[13, "u_ptw_rate"] == 1.0 and np.isnan(X.loc[13, "u_score_std"])
    # item stats / age / categorical
    assert X.loc[11, "item_n_list"] == 40 and X.loc[10, "item_mean_score"] == 8.0
    assert X.loc[10, "item_age_days"] == pytest.approx((ref - pd.Timestamp("2021-01-01", tz="UTC")).days)
    assert np.isnan(X.loc[14, "item_age_days"])
    assert X.loc[11, "item_media_type"] == 2
    # user 0 loved genre 1 (item 0, grade 3) and dropped genre 2: genre affinity orders accordingly
    assert X.loc[10, "genre_affinity"] > X.loc[11, "genre_affinity"]
    # franchise flags: item 1 is the sequel of completed item 0; item 4 needs item 1 first
    assert X.loc[10, "fr_started"] == 1 and X.loc[10, "all_prequels_completed"] == 1
    assert X.loc[10, "fr_max_score"] == 10 and X.loc[10, "fr_order"] == 1
    assert X.loc[12, "all_prequels_completed"] == 0 and X.loc[12, "prequels_completed_frac"] == 0
    assert X.loc[13, "fr_started"] == 0 and X.loc[13, "all_prequels_completed"] == 0
    assert X.loc[11, "item_n_prequels"] == 0 and X.loc[11, "all_prequels_completed"] == 1
    # no ids, labels or live catalogue stats among the features
    for bad in ("row", "user_key", "item_idx", "grade", "label", "mean", "num_list_users", "popularity"):
        assert bad not in X.columns


def test_franchise_features_ignore_entries_started_after_ref_ts():
    """Regression: fr_size / fr_order / prequel features used the live relation graph, so a
    sequel aired (or announced) after the cutoff leaked into ranker training rows."""
    feats, items, stats, franchises, hs = small_frames()
    cands = pd.DataFrame(
        {
            "row": [0, 0],
            "user_key": [7, 7],
            "item_idx": [1, 4],
            "n_sources": [1, 1],
            "a_score": [0.9, 0.5],
            "a_rank": [1, 2],
        }
    )
    late = build_features(cands, hs, items, stats, feats, franchises, 7.0, pd.Timestamp("2025-01-01", tz="UTC"))
    assert late.loc[0, "fr_size"] == 3  # items 0, 1, 4 had all started
    # as of mid-2021 item 4 (franchise 1, order 2, start 2022) did not exist yet
    early = build_features(cands, hs, items, stats, feats, franchises, 7.0, pd.Timestamp("2021-06-01", tz="UTC"))
    assert early.loc[0, "fr_size"] == 2 and early.loc[0, "fr_order"] == 1
    assert early.loc[0, "fr_started"] == 1 and early.loc[0, "all_prequels_completed"] == 1
    assert np.isnan(early.loc[1, "fr_size"]) and early.loc[1, "item_n_prequels"] == 0
    # unknown start dates fall back to the split's aired flag
    unaired = items.assign(start_ts=pd.NaT, aired_before_cutoff=[True, True, True, True, False, True])
    X = build_features(cands, hs, unaired, stats, feats, franchises, 7.0, pd.Timestamp("2025-01-01", tz="UTC"))
    assert X.loc[0, "fr_size"] == 2


def test_franchise_index_restricted_reorders_and_drops_edges():
    from animerec.candidates import FranchiseIndex

    _, items, _, franchises, _ = small_frames()
    fidx = FranchiseIndex.from_frames(franchises, items)
    keep = np.array([False, True, True, True, True, True])  # first entry of franchise 1 unknown
    r = fidx.restricted(keep)
    assert r.franchise_of[0] == -1 and r.order[1] == 0 and r.order[4] == 1
    assert r.sizes[fidx.franchise_of[1]] == 2
    assert r.n_prequels[1] == 0 and r.n_prequels[4] == 1  # edge 1 -> 0 dropped, 4 -> 1 kept
    assert fidx.restricted(np.ones(6, dtype=bool)) is fidx


def test_build_features_order_invariant_and_stable_columns():
    feats, items, stats, franchises, hs = small_frames()
    cands = pd.DataFrame(
        {
            "row": [0, 0, 1, 1],
            "user_key": [7, 7, 8, 8],
            "item_idx": [1, 3, 1, 2],
            "n_sources": [1, 1, 1, 1],
            "a_score": [0.9, 0.5, 0.2, 0.1],
            "a_rank": [1, 2, 1, 2],
        }
    )
    ref = pd.Timestamp("2025-01-01", tz="UTC")
    X = build_features(cands, hs, items, stats, feats, franchises, 7.0, ref, batch_size=1)
    shuffled = cands.sample(frac=1.0, random_state=3)
    Xs = build_features(shuffled, hs, items, stats, feats, franchises, 7.0, ref)
    pd.testing.assert_frame_equal(Xs.sort_index(), X)
    Xn = build_features(cands, hs, items, stats, feats, None, 7.0, ref)
    assert list(Xn.columns) == list(X.columns)
    assert Xn[list(FRANCHISE_FEATURES)].isna().all().all()


# ---------------------------------------------------------------------------
# Ranker
# ---------------------------------------------------------------------------
def test_ranker_validates_groups():
    X = pd.DataFrame({"f": np.arange(6, dtype=float)})
    with pytest.raises(ValueError):
        Ranker(RANKER_CFG).fit(X, np.array([0, 1, 0, 1, 0, 2]), np.array([3, 2]))
    with pytest.raises(ValueError):
        Ranker(RANKER_CFG).fit(X, np.zeros(6), np.array([3, 3]))


def test_ranker_learns_and_beats_best_source(task, tmp_path):
    feats, items, stats, histories, targets, sources = task
    split = make_split(histories, targets, items, stats, n_ranker=240)
    cfg = {"ranker": RANKER_CFG, "candidates": {"per_source": 40}}
    ranker = train_ranker(split, sources, feats, None, cfg)
    rep = ranker.report
    assert rep["val_users"] > 0 and rep["train_users"] > rep["val_users"]
    assert set(rep["val_ndcg@20_by_source"]) == {"pop", "noisy"}
    assert set(CATEGORICAL_FEATURES) <= set(ranker.categorical)
    assert "user_key" not in ranker.feature_names and "item_idx" not in ranker.feature_names

    # held-out test users: ranker vs the best single source ordering of the same candidates
    X, y, groups = make_training_frame(split, sources, feats, None, per_source=40, fold="test")
    assert groups.sum() == len(X) == len(y)
    assert (np.diff(pd.factorize(X["user_key"])[0]) >= 0).all()  # rows grouped by user
    assert not X["item_idx"].eq(N_ITEMS - 1).any()  # unaired item masked
    ranked = ndcg_by_group(ranker.predict(X), y, groups).mean()
    best_source = max(source_baselines(X, y, groups).values())
    assert ranked > best_source + 0.1, (ranked, best_source)
    imp = ranker.feature_importance()
    assert imp.index[0] in {"genre_affinity", "content_cosine"}

    ranker.save(str(tmp_path / "ranker"))
    loaded = Ranker.load(str(tmp_path / "ranker"))
    assert loaded.feature_names == ranker.feature_names
    np.testing.assert_allclose(loaded.predict(X), ranker.predict(X), rtol=1e-5, atol=1e-6)


def test_train_ranker_single_group_fits_without_validation(task):
    """Regression: with one ranker-fold group, the old 80/20 draw put it in validation ~20% of the
    time and fit() then raised 'no query group has a positive label'."""
    feats, items, stats, histories, targets, sources = task
    cfg = {"ranker": RANKER_CFG, "candidates": {"per_source": 40}}
    for u in range(12):  # every user once: none may crash
        split = make_split([histories[u]], targets, items, stats, n_ranker=1)
        ranker = train_ranker(split, sources, feats, None, cfg)
        assert ranker.report["val_users"] == 0 and ranker.report["train_users"] == 1


def test_validation_users_are_deterministic_and_held_out(task):
    from animerec.ranker import validation_users

    feats, items, stats, histories, targets, sources = task
    cfg = {"ranker": {**RANKER_CFG, "val_frac": 0.25}, "candidates": {"per_source": 40}}
    keys = np.array([h.user_key for h in histories[:240]])
    vm = validation_users(keys, cfg)
    assert vm.dtype == bool and 0.1 < vm.mean() < 0.4
    np.testing.assert_array_equal(vm, validation_users(keys[::-1], cfg)[::-1])  # per key, not per position
    split = make_split(histories, targets, items, stats, n_ranker=240)
    ranker = train_ranker(split, sources, feats, None, cfg)
    assert ranker.report["val_users"] == int(vm.sum())
    assert ranker.report["train_users"] == len(keys) - int(vm.sum())


def test_make_training_frame_labels(task):
    feats, items, stats, histories, targets, sources = task
    split = make_split(histories[:40], targets, items, stats, n_ranker=30)
    X, y, groups = make_training_frame(split, sources, feats, None, per_source=20, fold="ranker")
    lab = X[["user_key", "item_idx"]].assign(y=y).merge(split.targets("ranker"), on=["user_key", "item_idx"])
    assert (lab["y"] == lab["grade"]).all()
    assert y.sum() == lab["grade"].sum()  # non-targets are 0
    hist_pairs = {(h.user_key, int(i)) for h in split.histories("ranker") for i in h.item_idx}
    assert not any(p in hist_pairs for p in zip(X.user_key, X.item_idx, strict=True))  # history never a candidate


def test_ranked_pipeline(task, tmp_path):
    feats, items, stats, histories, targets, sources = task
    split = make_split(histories[:120], targets, items, stats, n_ranker=100)
    cfg = {**RANKER_CFG, "per_source": 30}
    ranker = train_ranker(split, sources, feats, None, cfg)
    pipe = RankedPipeline.from_split(split, sources, ranker, feats, None, per_source=30)
    hs = split.histories("test")
    s = pipe.score(hs)
    assert s.shape == (len(hs), N_ITEMS) and s.dtype == np.float32
    cands = generate_candidates(hs, sources, 30, mask=items["item_idx"].eq(N_ITEMS - 1).to_numpy())
    finite = np.isfinite(s)
    assert finite.sum() == len(cands)
    assert finite[cands.row.to_numpy(), cands.item_idx.to_numpy()].all()
    for r, h in enumerate(hs):
        assert not finite[r, h.item_idx].any()
    assert not finite[:, N_ITEMS - 1].any()

    ranked = pipe.rank(hs[:3])
    assert ranked.groupby("row")["score"].apply(lambda x: x.is_monotonic_decreasing).all()

    pipe.save(str(tmp_path / "pipe"))
    loaded = RankedPipeline.load(
        str(tmp_path / "pipe"),
        sources=sources,
        features=feats,
        items=items,
        item_stats=stats,
        mask=items["item_idx"].eq(N_ITEMS - 1).to_numpy(),
    )
    np.testing.assert_allclose(loaded.score(hs), s, rtol=1e-5, atol=1e-6)
