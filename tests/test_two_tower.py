"""Tests for the two-tower candidate generator (CPU, tiny dims).

The data and feature tables are built directly from the synthetic generator so
these tests do not depend on ``animerec.data.splits`` / ``animerec.data.features``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest
import torch

from animerec.data.schema import grade, shrunk_user_mean
from animerec.data.synthetic import GENRES, STUDIOS
from animerec.models.base import Recommender, TrainData, UserHistory
from animerec.models.two_tower import (
    TwoTowerRecommender,
    _prepare_train,
    _sample_batch,
    multi_positive_softmax_loss,
    resolve_device,
)

TT_CFG = {"dim": 16, "id_dim": 8, "text_dim": 8, "epochs": 2, "batch_users": 64, "max_history": 50,
          "cold_min_interactions": 5, "device": "cpu", "lr": 0.01, "temperature": 0.1, "seed": 0}


@dataclass
class FakeItemFeatures:
    """Same fields as ``animerec.data.features.ItemFeatures``."""

    genre_idx: np.ndarray
    studio_idx: np.ndarray
    cat: dict[str, np.ndarray]
    numeric: np.ndarray
    text: np.ndarray
    vocab: dict[str, list[str]] = field(default_factory=dict)
    numeric_names: list[str] = field(default_factory=list)

    @property
    def n_items(self) -> int:
        return len(self.genre_idx)


@dataclass
class Data:
    train: TrainData
    features: FakeItemFeatures
    eval_histories: list[UserHistory]
    eval_targets: pd.DataFrame


def _codes(s: pd.Series) -> np.ndarray:
    return (pd.factorize(s.fillna("unknown"), sort=True)[0] + 1).astype(np.int64)


def _features(anime: pd.DataFrame, n_train: np.ndarray, seed: int = 0) -> FakeItemFeatures:
    n = len(anime)
    g_of = {g: i + 1 for i, g in enumerate(GENRES)}
    s_of = {s: i + 1 for i, s in enumerate(STUDIOS)}
    genre_idx = np.zeros((n, 4), dtype=np.int64)
    for i, gs in enumerate(anime["genres"]):
        genre_idx[i, :len(gs)] = [g_of[g] for g in gs]
    studio_idx = np.array([[s_of[s[0]]] for s in anime["studios"]], dtype=np.int64)
    year = anime["start_year"].to_numpy()
    cat = {"source": _codes(anime["source"]), "media_type": _codes(anime["media_type"]),
           "rating": _codes(anime["rating"]), "season": _codes(anime["start_season"]),
           "year_bucket": (year - year.min() + 1).astype(np.int64),
           "episodes_bucket": np.digitize(anime["num_episodes"], [2, 7, 14, 27]).astype(np.int64) + 1}
    numeric = np.stack([np.log1p(n_train), np.log1p(anime["num_episodes"].to_numpy())], 1).astype(np.float32)
    numeric = (numeric - numeric.mean(0)) / (numeric.std(0) + 1e-6)
    multi_hot = np.zeros((n, len(GENRES) + 1), dtype=np.float32)
    np.put_along_axis(multi_hot, genre_idx, 1.0, axis=1)
    text = (multi_hot[:, 1:] @ np.random.default_rng(seed).normal(size=(len(GENRES), 8))).astype(np.float32)
    return FakeItemFeatures(genre_idx, studio_idx, cat, numeric, text,
                            vocab={"genres": ["<pad>", *GENRES], "studios": ["<pad>", *STUDIOS]},
                            numeric_names=["log_pop", "log_episodes"])


@pytest.fixture(scope="module")
def data(synthetic) -> Data:
    """Train users (80%) vs held-out eval users whose positives are split 70/30 into history/targets."""
    raw, anime = synthetic.raw, synthetic.anime.sort_values("anime_id").reset_index(drop=True)
    n_items = len(anime)
    item_of = pd.Series(np.arange(n_items), index=anime["anime_id"].to_numpy())
    df = pd.DataFrame({"user_key": (raw["user_id"] - 1).astype(np.int32),
                       "item_idx": item_of.loc[raw["anime_id"]].to_numpy().astype(np.int32),
                       "status": raw["status"].astype(np.int8), "score": raw["score"].astype(np.int8),
                       "updated_at": raw["updated_at"]}).sort_values(["user_key", "updated_at"])
    is_eval = df["user_key"] % 5 == 0
    train = df[~is_eval].reset_index(drop=True)
    ev = df[is_eval].reset_index(drop=True)

    scored = train["score"] > 0
    gm = float(train.loc[scored, "score"].mean())
    s = ev["score"].to_numpy().astype(float)
    sums = ev.assign(sc=np.where(s > 0, s, 0)).groupby("user_key")["sc"].transform("sum").to_numpy()
    ns = ev.assign(n=(s > 0).astype(float)).groupby("user_key")["n"].transform("sum").to_numpy()
    ev["grade"] = grade(ev["score"].to_numpy(), ev["status"].to_numpy(), shrunk_user_mean(sums, ns, gm))
    rng = np.random.default_rng(1)
    is_target = (ev["grade"].to_numpy() >= 1) & (rng.random(len(ev)) < 0.3)
    hist, tgt = ev[~is_target], ev[is_target]
    tgt = tgt[tgt["user_key"].isin(hist["user_key"])]
    histories = [UserHistory(g["item_idx"].to_numpy(), g["status"].to_numpy(), g["score"].to_numpy(), int(u))
                 for u, g in hist.groupby("user_key") if u in set(tgt["user_key"])]

    n_train = np.bincount(train["item_idx"], minlength=n_items)
    items = pd.DataFrame({"item_idx": np.arange(n_items), "anime_id": anime["anime_id"], "n_train": n_train,
                          "is_warm": n_train >= 5, "aired_before_cutoff": True, "recommendable": True})
    item_stats = pd.DataFrame({"item_idx": np.arange(n_items), "n_list": n_train,
                               "log_pop": np.log1p(n_train)})
    td = TrainData(train, items, item_stats, n_items, meta={"global_mean": gm})
    return Data(td, _features(anime, n_train), histories,
                tgt[["user_key", "item_idx", "status", "score", "grade"]].reset_index(drop=True))


@pytest.fixture(scope="module")
def trained(data: Data) -> TwoTowerRecommender:
    cfg = dict(TT_CFG, epochs=12, patience=4, val_k=20)   # recall@100 saturates with 150 items
    return TwoTowerRecommender(cfg, data.features).fit(data.train, data.eval_histories, data.eval_targets)


def _recall_at_k(scores: np.ndarray, data: Data, k: int) -> float:
    scores = scores.copy()
    for r, h in enumerate(data.eval_histories):
        scores[r, h.item_idx] = -np.inf
    top = np.argsort(-scores, axis=1)[:, :k]
    rows = {h.user_key: r for r, h in enumerate(data.eval_histories)}
    rel = np.zeros_like(scores, dtype=bool)
    rel[data.eval_targets["user_key"].map(rows).to_numpy(), data.eval_targets["item_idx"].to_numpy()] = True
    hits = np.take_along_axis(rel, top, 1).sum(1)
    return float(np.mean(hits / np.minimum(k, rel.sum(1))))


# ---------------------------------------------------------------------------
def test_device_resolution(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"
    assert resolve_device("cuda").type == "cpu"     # falls back with a warning
    assert resolve_device("cpu").type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto").type == "cuda"    # resolution only; nothing is allocated


def test_shapes_and_protocol(trained: TwoTowerRecommender, data: Data):
    assert isinstance(trained, Recommender)
    n = data.train.n_items
    iv = trained.item_vectors()
    assert iv.shape == (n, 16) and iv.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(iv, axis=1), 1.0, atol=1e-5)
    uv = trained.user_vectors(data.eval_histories[:7])
    assert uv.shape == (7, 16)
    np.testing.assert_allclose(np.linalg.norm(uv, axis=1), 1.0, atol=1e-5)
    s = trained.score(data.eval_histories[:7])
    assert s.shape == (7, n) and s.dtype == np.float32 and np.isfinite(s).all()
    np.testing.assert_allclose(s, uv @ iv.T, atol=1e-5)


def test_loss_masks_history_and_other_targets():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, requires_grad=True)
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[0, [0, 1, 2]] = True          # row 0: history item 0, targets 1 and 2
    mask[1, [3, 4]] = True             # row 1: history item 3, target 4
    tgt_row, tgt_col = torch.tensor([0, 0, 1]), torch.tensor([1, 2, 4])
    w = torch.tensor([1.0, 0.0, 1.0])  # target (0, 2) weighted 0: must not act as a negative for (0, 1)
    loss = multi_positive_softmax_loss(logits, mask, tgt_row, tgt_col, w)
    loss.backward()
    g = logits.grad
    assert g[0, 0] == 0 and g[1, 3] == 0           # history items: no gradient as negatives
    assert g[0, 2] == 0                            # other target: no gradient as a negative
    assert g[0, 1] < 0 and g[1, 4] < 0             # targets pushed up
    assert (g[0, 3:] > 0).all() and (g[1, [0, 1, 2, 5]] > 0).all()   # negatives pushed down

    # value check: softplus(logsumexp(negatives) - s_t), averaged over weighted targets
    x = logits.detach()
    exp = (torch.nn.functional.softplus(torch.logsumexp(x[0, 3:], 0) - x[0, 1])
           + torch.nn.functional.softplus(torch.logsumexp(x[1, [0, 1, 2, 5]], 0) - x[1, 4])) / 2
    assert torch.isclose(loss.detach(), exp)

    # a row with every item masked contributes zero loss and finite gradients
    logits2 = torch.randn(1, 3, requires_grad=True)
    loss2 = multi_positive_softmax_loss(logits2, torch.ones(1, 3, dtype=torch.bool), torch.tensor([0]),
                                        torch.tensor([1]), torch.tensor([1.0]))
    loss2.backward()
    assert torch.isfinite(loss2) and torch.isfinite(logits2.grad).all()


def test_sample_batch_splits_targets_from_history(data: Data):
    arr = _prepare_train(data.train.interactions, data.train.n_items, data.train.meta["global_mean"])
    users = arr.users[:32]
    b = _sample_batch(arr, users, np.random.default_rng(0), 0.2, 64, 50, grade_weighted=False)
    assert set(np.unique(b.tgt_row)) == set(range(len(users)))          # every user has >= 1 target
    np.testing.assert_allclose(np.bincount(b.tgt_row, weights=b.tgt_weight), 1.0, rtol=1e-6)
    items, _, _, mask = b.hist
    assert mask.shape[1] <= 50
    for r in range(len(users)):
        hist_items = set(items[r][mask[r]].tolist())
        tgt_items = set(b.tgt_item[b.tgt_row == r].tolist())
        assert not hist_items & tgt_items
        assert hist_items | tgt_items <= set(b.all_item[b.all_row == r].tolist())


def test_cold_items_are_content_only(data: Data):
    rec = TwoTowerRecommender(TT_CFG, data.features)
    n_train = data.train.items["n_train"].to_numpy().copy()
    n_train[:10] = 0                                    # force some never-seen items
    rec.set_cold_items(n_train)
    cold = n_train < TT_CFG["cold_min_interactions"]
    assert cold.any() and (~cold).any()
    before = rec.item_vectors()
    assert np.isfinite(before).all()
    with torch.no_grad():
        rec.model.item_tower.id_emb.weight.add_(torch.randn_like(rec.model.item_tower.id_emb.weight))
    rec._item_cache = None
    after = rec.item_vectors()
    np.testing.assert_array_equal(before[cold], after[cold])     # cold: ID embedding ignored
    assert not np.allclose(before[~cold], after[~cold])          # warm: ID embedding used


def test_id_dropout_zeros_ids(data: Data):
    rec = TwoTowerRecommender(dict(TT_CFG, id_dropout=0.5), data.features)
    rec.set_cold_items(np.full(data.train.n_items, 1000))       # all warm
    gen = torch.Generator().manual_seed(0)
    keep = rec._sample_id_keep(gen)
    assert keep.dtype == torch.bool and 0.3 < keep.float().mean() < 0.7
    tower = rec.model.item_tower
    with torch.no_grad():
        dropped = tower(keep)
        full = tower(None)
        tower.id_active.zero_()
        content_only = tower(None)
    torch.testing.assert_close(dropped[~keep], content_only[~keep])
    torch.testing.assert_close(dropped[keep], full[keep])
    assert not torch.allclose(full[~keep], content_only[~keep])
    # the zeroed ID rows receive no gradient
    tower.id_active.fill_(True)
    tower(keep).sum().backward()
    assert (tower.id_emb.weight.grad[~keep] == 0).all()
    assert (tower.id_emb.weight.grad[keep].abs().sum(1) > 0).all()


@pytest.mark.parametrize("mode", ["raw", "masked", "none"])
def test_stats_mode_hides_interaction_stats(data: Data, mode: str):
    rec = TwoTowerRecommender(dict(TT_CFG, stats_mode=mode), data.features)
    n_train = data.train.items["n_train"].to_numpy().copy()
    n_train[:10] = 0
    rec.set_cold_items(n_train)
    cold = n_train < TT_CFG["cold_min_interactions"]
    tower = rec.model.item_tower
    col = data.features.numeric_names.index("log_pop")
    with torch.no_grad():
        before = tower(None).clone()
        tower.numeric[:, col] += 3.0                     # perturb the interaction stat only
        after = tower(None)
        tower.numeric[:, col] -= 3.0
    cold_t = torch.from_numpy(cold)
    cold_same = torch.allclose(before[cold_t], after[cold_t])
    warm_same = torch.allclose(before[~cold_t], after[~cold_t])
    assert cold_same == (mode in ("masked", "none"))
    assert warm_same == (mode == "none")
    # log_episodes is not an interaction stat: never hidden
    ep = data.features.numeric_names.index("log_episodes")
    with torch.no_grad():
        tower.numeric[:, ep] += 3.0
        moved = tower(None)
        tower.numeric[:, ep] -= 3.0
    assert not torch.allclose(before[cold_t], moved[cold_t])


def test_stats_mode_rejects_unknown(data: Data):
    with pytest.raises(ValueError, match="stats_mode"):
        TwoTowerRecommender(dict(TT_CFG, stats_mode="bogus"), data.features)


def test_loss_decreases_and_early_stopping_log(trained: TwoTowerRecommender):
    losses = [r["loss"] for r in trained.history_]
    assert len(losses) >= 3 and losses[-1] < losses[0]
    assert all("val_recall@20" in r for r in trained.history_)
    assert trained.best_epoch_ is not None
    best = max(r["val_recall@20"] for r in trained.history_)
    assert trained.history_[trained.best_epoch_ - 1]["val_recall@20"] == best


def test_beats_random_scorer(trained: TwoTowerRecommender, data: Data):
    k = 10
    model_recall = _recall_at_k(trained.score(data.eval_histories), data, k)
    rng = np.random.default_rng(0)
    rand_recall = np.mean([_recall_at_k(rng.random((len(data.eval_histories), data.train.n_items)), data, k)
                           for _ in range(3)])
    print(f"two-tower recall@{k}={model_recall:.3f}, random={rand_recall:.3f}")
    assert model_recall > 2 * rand_recall, (model_recall, rand_recall)


def test_save_load_roundtrip(trained: TwoTowerRecommender, data: Data, tmp_path):
    trained.save(str(tmp_path / "tt"))
    assert (tmp_path / "tt" / "model.pt").exists() and (tmp_path / "tt" / "config.json").exists()
    loaded = TwoTowerRecommender.load(str(tmp_path / "tt"), data.features, device="cpu")
    hs = data.eval_histories[:20]
    np.testing.assert_array_equal(loaded.score(hs), trained.score(hs))
    np.testing.assert_array_equal(loaded.item_vectors(), trained.item_vectors())
    assert loaded.history_ == trained.history_ and loaded.best_epoch_ == trained.best_epoch_


def test_brand_new_user(trained: TwoTowerRecommender, data: Data):
    n = data.train.n_items
    new = UserHistory(item_idx=[3, 17, 42, 99], status=[2, 2, 1, 4], score=[9, 8, 0, 3])   # user_key -1
    other = UserHistory(item_idx=[5, 6, 7], status=[2, 2, 6], score=[10, 7, 0])
    empty = UserHistory(item_idx=[], status=[], score=[])
    junk = UserHistory(item_idx=[n + 5, -1, 3], status=[2, 2, 2], score=[8, 8, 8])           # unknown ids ignored
    s = trained.score([new, other, empty, junk])
    assert s.shape == (4, n) and np.isfinite(s).all()
    assert not np.allclose(s[0], s[1])
    np.testing.assert_allclose(trained.score([UserHistory([3], [2], [8])])[0], s[3], atol=1e-6)
    # long lists are truncated to the most recent max_history entries
    long = UserHistory(np.arange(n), np.full(n, 2), np.full(n, 7))
    recent = UserHistory(np.arange(n - TT_CFG["max_history"], n), np.full(TT_CFG["max_history"], 2),
                         np.full(TT_CFG["max_history"], 7))
    np.testing.assert_allclose(trained.score([long]), trained.score([recent]), atol=1e-6)


def test_fit_is_deterministic(data: Data):
    cfg = dict(TT_CFG, epochs=1)
    a = TwoTowerRecommender(cfg, data.features).fit(data.train)
    b = TwoTowerRecommender(cfg, data.features).fit(data.train)
    # identical up to float noise from multithreaded scatter-add in embedding backward
    np.testing.assert_allclose(a.item_vectors(), b.item_vectors(), atol=1e-5)
