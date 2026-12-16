"""Popularity, item-kNN and EASE baselines: exact maths on tiny inputs + synthetic sanity check."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from animerec.data.schema import NON_RECOMMENDABLE_MEDIA, grade, shrunk_user_mean
from animerec.eval.harness import evaluate
from animerec.models.base import Recommender, TrainData, UserHistory
from animerec.models.ease import EASE, _inverse_numpy, _inverse_torch
from animerec.models.itemknn import ItemKNN
from animerec.models.popularity import MostPopular, SeasonalPopular

CUTOFF = pd.Timestamp("2025-07-01", tz="UTC")


# ---------------------------------------------------------------------------
# tiny hand-made data
# ---------------------------------------------------------------------------
# 6 users x 5 items, consumed entries (status 1/2/3); plus dropped / PTW rows that must be ignored
X_TINY = np.array(
    [
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 1, 0],
        [1, 0, 0, 1, 1],
        [1, 1, 0, 0, 1],
    ],
    dtype=np.float64,
)


def _tiny_train(n_items: int = 6, warm: np.ndarray | None = None) -> TrainData:
    u, i = np.nonzero(X_TINY)
    status = np.where(np.arange(len(u)) % 3 == 0, 1, np.where(np.arange(len(u)) % 3 == 1, 2, 3))
    inter = pd.DataFrame({"user_key": u * 10, "item_idx": i, "status": status, "score": 7})
    ignored = pd.DataFrame({"user_key": [0, 30, 50], "item_idx": [2, 0, 3], "status": [4, 6, 4], "score": [3, 0, 2]})
    inter = pd.concat([inter, ignored], ignore_index=True).astype({"status": "int8", "score": "int8"})
    counts = np.bincount(i, minlength=n_items)
    items = pd.DataFrame(
        {"item_idx": np.arange(n_items), "n_train": counts, "is_warm": counts > 0 if warm is None else warm}
    )
    stats = pd.DataFrame({"item_idx": np.arange(n_items), "n_list": counts, "log_pop": np.log1p(counts)})
    return TrainData(interactions=inter, items=items, item_stats=stats, n_items=n_items)


def _direct_ease(X: np.ndarray, l2: float) -> np.ndarray:
    G = X.T @ X + l2 * np.eye(X.shape[1])
    P = np.linalg.inv(G)
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    return B


def test_ease_matches_closed_form():
    model = EASE(l2=2.0, topk_prune=0, max_items=100, device="cpu").fit(_tiny_train())
    B_direct = _direct_ease(X_TINY, 2.0)
    B = model.B.toarray()
    np.testing.assert_allclose(B[:5, :5], B_direct, atol=1e-5)
    assert np.all(B[5] == 0) and np.all(B[:, 5] == 0)
    assert model.scorable.tolist() == [True] * 5 + [False]  # item 5 has no interactions
    # scoring: x_u @ B for consumed items; dropped/PTW history entries ignored; cold item -inf
    h = UserHistory([0, 2, 3], [2, 1, 4], [8, 0, 3])
    s = model.score([h])
    expected = np.array([1, 0, 1, 0, 0.0]) @ B_direct
    np.testing.assert_allclose(s[0, :5], expected, atol=1e-5)
    assert s.dtype == np.float32 and np.isneginf(s[0, 5])


def test_ease_closed_form_minimises_ridge_objective():
    # B solves min ||X - XB||^2 + l2 ||B||^2 s.t. diag(B)=0: the Lagrangian gradient is diagonal
    B = _direct_ease(X_TINY, 3.0)
    grad = -X_TINY.T @ (X_TINY - X_TINY @ B) + 3.0 * B
    off = grad - np.diag(np.diag(grad))
    np.testing.assert_allclose(off, 0.0, atol=1e-9)
    model = EASE(l2=3.0, topk_prune=0, device="cpu").fit(_tiny_train())
    np.testing.assert_allclose(model.B.toarray()[:5, :5], B, atol=1e-5)


def test_ease_pruning_keeps_largest_magnitude_per_column():
    model = EASE(l2=2.0, topk_prune=2, device="cpu").fit(_tiny_train())
    B_direct = _direct_ease(X_TINY, 2.0)
    B = model.B.toarray()[:5, :5]
    assert ((B != 0).sum(axis=0) <= 2).all()
    for j in range(5):
        top = set(np.argsort(-np.abs(B_direct[:, j]))[:2].tolist())
        assert set(np.flatnonzero(B[:, j]).tolist()) == top
        np.testing.assert_allclose(B[list(top), j], B_direct[list(top), j], atol=1e-5)


def test_ease_restricts_to_warm_and_max_items():
    warm = np.array([True, True, True, False, True, False])
    model = EASE(l2=1.0, topk_prune=0, max_items=3, device="cpu").fit(_tiny_train(warm=warm))
    # warm items with data: 0,1,2,4 (counts 4,4,3,2) -> top 3 by n_list: 0,1,2
    assert model.item_ids.tolist() == [0, 1, 2]
    s = model.score([UserHistory([0], [2], [8])])
    assert np.isfinite(s[0, :3]).all() and np.isneginf(s[0, 3:]).all()
    np.testing.assert_allclose(model.B.toarray()[:3, :3], _direct_ease(X_TINY[:, :3], 1.0), atol=1e-5)


def test_torch_inverse_matches_numpy():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(40, 40)).astype(np.float32)
    G = A @ A.T + 5 * np.eye(40, dtype=np.float32)
    P_t = _inverse_torch(G.copy(), "cpu")
    P_n = _inverse_numpy(G.copy())
    assert P_n.dtype == np.float32 and P_t.dtype == np.float32
    np.testing.assert_allclose(P_t, P_n, atol=1e-5)
    np.testing.assert_allclose(P_n @ G, np.eye(40), atol=1e-4)


def test_itemknn_matches_direct_cosine():
    shrink = 1.0
    model = ItemKNN(neighbours=10, shrink=shrink).fit(_tiny_train())
    co = X_TINY.T @ X_TINY
    norms = np.sqrt(np.diag(co))
    sim = co / (np.outer(norms, norms) + shrink)
    np.fill_diagonal(sim, 0.0)
    np.testing.assert_allclose(model.S.toarray()[:5, :5], sim, atol=1e-6)
    h = UserHistory([1, 4], [2, 2], [9, 7])
    np.testing.assert_allclose(model.score([h])[0, :5], sim[1] + sim[4], atol=1e-6)
    assert np.isneginf(model.score([h])[0, 5])
    # top-1 neighbour per item
    m1 = ItemKNN(neighbours=1, shrink=shrink).fit(_tiny_train())
    S1 = m1.S.toarray()[:5, :5]
    assert ((S1 != 0).sum(axis=0) == 1).all()
    assert (S1.argmax(axis=0) == sim.argmax(axis=0)).all()


def test_most_popular_and_seasonal():
    data = _tiny_train()
    mp = MostPopular().fit(data)
    s = mp.score([UserHistory([], [], []), UserHistory([1], [2], [5])])
    # item 5 has no train entry: no signal -> -inf (never ranked by tie-break)
    assert s.shape == (2, 6) and s[0].tolist() == [4, 4, 3, 3, 2, -np.inf]

    # seasonal: only items started within max_age_days before the cutoff are scored
    n = 4
    items = pd.DataFrame(
        {
            "item_idx": np.arange(n),
            "start_ts": pd.to_datetime(["2025-03-01", "2020-01-01", "2025-06-01", "2025-09-01"], utc=True),
        }
    )
    ts = pd.to_datetime(["2025-05-01", "2025-05-02", "2025-06-10", "2024-01-01", "2025-06-15", "2025-08-01"], utc=True)
    inter = pd.DataFrame(
        {"user_key": [1, 2, 3, 4, 5, 6], "item_idx": [0, 0, 2, 2, 1, 3], "status": 2, "score": 0, "updated_at": ts}
    )
    stats = pd.DataFrame({"item_idx": np.arange(n), "log_pop": np.log1p([2, 1, 2, 1])})
    sp_model = SeasonalPopular(window_days=180, max_age_days=200).fit(
        TrainData(inter, items, stats, n, meta={"cutoff": "2025-07-01"})
    )
    sc = sp_model.item_scores
    # item 0: 2 recent rows; item 2: 1 recent row (2024 row outside window); item 1 too old; item 3 unaired
    assert np.isneginf(sc[1]) and np.isneginf(sc[3])
    assert sc[0] > sc[2] > 0
    assert sc[0] == pytest.approx(np.log1p(2) + 1e-3 * np.log1p(2), rel=1e-6)

    anime = pd.DataFrame(
        {
            "anime_id": [10, 11, 12, 13],
            "num_list_users": [100, 5000, 10, 900],
            "start_date": ["2026-10", "2019-01-01", "2026-11-20", None],
        }
    )
    live = SeasonalPopular.from_live(items.assign(anime_id=[10, 11, 12, 13]), anime, ref_date="2026-12-01")
    assert np.isfinite(live.item_scores[[0, 2]]).all() and np.isneginf(live.item_scores[[1, 3]]).all()
    assert live.item_scores[0] > live.item_scores[2]


def test_popularity_scores_items_without_train_rows_neg_inf():
    """Regression: forced-cold items (no train rows) must be -inf, not a tied 0.

    With a tied finite score the harness's tie-break (ascending item_idx) decided the
    cold-start ranking of the popularity baselines.
    """
    n = 4
    items = pd.DataFrame(
        {
            "item_idx": np.arange(n),
            "start_ts": pd.to_datetime(["2025-03-01", "2025-04-01", "2025-05-01", "2025-06-01"], utc=True),
        }
    )
    inter = pd.DataFrame(
        {
            "user_key": [1, 2, 3],
            "item_idx": [0, 0, 2],
            "status": 2,
            "score": 0,
            "updated_at": pd.to_datetime(["2025-05-01", "2025-05-02", "2025-06-10"], utc=True),
        }
    )
    stats = pd.DataFrame({"item_idx": np.arange(n), "n_list": [2, 0, 1, 0], "log_pop": np.log1p([2, 0, 1, 0])})
    data = TrainData(inter, items, stats, n, meta={"cutoff": "2025-07-01"})
    for model in (MostPopular().fit(data), SeasonalPopular().fit(data)):
        sc = model.item_scores
        assert np.isfinite(sc[[0, 2]]).all(), model.name
        assert np.isneginf(sc[[1, 3]]).all(), model.name


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EASE(l2=2.0, topk_prune=3, device="cpu"),
        lambda: ItemKNN(neighbours=2, shrink=1.0),
        MostPopular,
        lambda: SeasonalPopular(max_age_days=10_000),
    ],
)
def test_save_load_roundtrip(tmp_path, factory):
    data = _tiny_train()
    data.items["start_ts"] = pd.Timestamp("2020-01-01", tz="UTC")
    data.interactions["updated_at"] = pd.Timestamp("2025-06-01", tz="UTC")
    data.meta["cutoff"] = "2025-07-01"
    model = factory().fit(data)
    assert isinstance(model, Recommender)
    path = tmp_path / f"{model.name}.npz"
    model.save(str(path))
    loaded = type(model).load(str(path))
    hs = [UserHistory([0, 3], [2, 2], [8, 6]), UserHistory([4], [1], [0])]
    np.testing.assert_array_equal(model.score(hs), loaded.score(hs))
    assert loaded.name == model.name


# ---------------------------------------------------------------------------
# synthetic end-to-end: personalised baselines beat MostPopular
# ---------------------------------------------------------------------------
@dataclass
class FakeSplit:
    """Stand-in for data.splits.Split built directly from the synthetic data (temporal split)."""

    items: pd.DataFrame
    item_stats: pd.DataFrame
    train_df: pd.DataFrame
    hist: dict
    tgt: dict
    meta: dict = field(default_factory=dict)

    @property
    def n_items(self) -> int:
        return len(self.items)

    def train(self) -> pd.DataFrame:
        return self.train_df

    def train_data(self) -> TrainData:
        return TrainData(self.train_df, self.items, self.item_stats, self.n_items, dict(self.meta))

    def histories(self, fold: str) -> list[UserHistory]:
        return self.hist[fold]

    def targets(self, fold: str) -> pd.DataFrame:
        return self.tgt[fold]


def make_fake_split(syn, test_frac=0.25, min_item_users=5, min_history=3, seed=0) -> FakeSplit:
    anime = syn.anime.sort_values("anime_id").reset_index(drop=True)
    idx_of = pd.Series(np.arange(len(anime)), index=anime["anime_id"])
    df = syn.raw.rename(columns={"user_id": "user_key"}).copy()
    df["item_idx"] = idx_of.reindex(df["anime_id"]).to_numpy()
    df = df[["user_key", "item_idx", "status", "score", "updated_at"]].astype(
        {"user_key": "int32", "item_idx": "int32", "status": "int8", "score": "int8"}
    )
    users = df["user_key"].unique()
    test_users = np.random.default_rng(seed).choice(users, int(len(users) * test_frac), replace=False)
    is_test = df["user_key"].isin(test_users).to_numpy()
    pre = (df["updated_at"] < CUTOFF).to_numpy()
    train = df[~is_test & pre].reset_index(drop=True)

    n = len(anime)
    n_train = np.bincount(train["item_idx"], minlength=n)
    start_ts = pd.to_datetime(anime["start_date"], utc=True)
    items = pd.DataFrame(
        {
            "item_idx": np.arange(n),
            "anime_id": anime["anime_id"],
            "n_train": n_train,
            "is_warm": n_train >= min_item_users,
            "aired_before_cutoff": start_ts < CUTOFF,
            "recommendable": ~anime["media_type"].isin(NON_RECOMMENDABLE_MEDIA),
            "start_ts": start_ts,
        }
    )
    recent = train["updated_at"] >= CUTOFF - pd.Timedelta(days=180)
    stats = pd.DataFrame(
        {
            "item_idx": np.arange(n),
            "n_list": n_train,
            "log_pop": np.log1p(n_train),
            "recent_pop": np.log1p(np.bincount(train.loc[recent, "item_idx"], minlength=n)),
        }
    )
    scored = train[train.score > 0]
    global_mean = float(scored["score"].mean())

    ev = df[is_test].copy()
    sc = ev[ev.score > 0].groupby("user_key")["score"].agg(["sum", "size"])
    s = sc.reindex(ev["user_key"]).fillna(0)
    ev["grade"] = grade(
        ev["score"].to_numpy(),
        ev["status"].to_numpy(),
        shrunk_user_mean(s["sum"].to_numpy(), s["size"].to_numpy(), global_mean),
    )
    hist_df = ev[(ev["updated_at"] < CUTOFF).to_numpy()]
    tgt = ev[(ev["updated_at"] >= CUTOFF).to_numpy() & (ev["grade"] >= 1).to_numpy()]
    tgt = tgt[
        items["aired_before_cutoff"].to_numpy()[tgt["item_idx"]] & items["recommendable"].to_numpy()[tgt["item_idx"]]
    ]
    n_hist = hist_df.groupby("user_key").size()
    ok = set(n_hist[n_hist >= min_history].index) & set(tgt["user_key"])
    hist_df = hist_df[hist_df["user_key"].isin(ok)].sort_values(["user_key", "updated_at"])
    tgt = tgt[tgt["user_key"].isin(ok)][["user_key", "item_idx", "status", "score", "grade"]].reset_index(drop=True)
    histories = [
        UserHistory(g["item_idx"].to_numpy(), g["status"].to_numpy(), g["score"].to_numpy(), user_key=int(u))
        for u, g in hist_df.groupby("user_key", sort=True)
    ]
    meta = {"mode": "temporal", "cutoff": CUTOFF.isoformat(), "global_mean": global_mean, "n_items": n}
    return FakeSplit(items, stats, train, {"test": histories}, {"test": tgt}, meta)


@pytest.fixture(scope="module")
def fake_split(synthetic):
    return make_fake_split(synthetic)


def test_personalised_baselines_beat_most_popular(fake_split):
    data = fake_split.train_data()
    models = {
        "pop": MostPopular().fit(data),
        "ease": EASE(l2=50.0, topk_prune=50, max_items=1000, device="cpu").fit(data),
        "knn": ItemKNN(neighbours=50, shrink=10.0).fit(data),
    }
    res = {k: evaluate(m, fake_split, ks=(10, 50), niche_buckets=3) for k, m in models.items()}
    assert res["pop"]["n_users"] > 50
    for k in (10, 50):
        assert res["ease"][f"recall@{k}"] > res["pop"][f"recall@{k}"]
        assert res["knn"][f"recall@{k}"] > res["pop"][f"recall@{k}"]
    assert res["ease"]["ndcg@10"] > res["pop"]["ndcg@10"]
    # personalised models recommend a broader, less popular slice of the catalogue
    assert res["ease"]["coverage@10"] > res["pop"]["coverage@10"]
    assert res["ease"]["pop@10"] < res["pop"]["pop@10"]
    assert len(res["ease"]["recall@50_by_niche"]) == 3


def test_seasonal_popular_on_synthetic(fake_split):
    model = SeasonalPopular().fit(fake_split.train_data())
    start = fake_split.items["start_ts"]
    old = (start < CUTOFF - pd.Timedelta(days=400)).to_numpy()
    assert np.isneginf(model.item_scores[old]).all()
    assert np.isfinite(model.item_scores).sum() > 0
    res = evaluate(model, fake_split, ks=(10,))
    assert 0.0 <= res["recall@10"] <= 1.0
