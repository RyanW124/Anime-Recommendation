"""Tests for animerec.candidates: FranchiseNext, ContentSimilarity, candidate union and recall."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from animerec.candidates import (
    RECENCY_BONUS,
    ContentSimilarity,
    FranchiseNext,
    candidate_recall,
    generate_candidates,
    history_arrays,
)
from animerec.data.schema import Status
from animerec.models.base import UserHistory

C, W, D, P = int(Status.COMPLETED), int(Status.WATCHING), int(Status.DROPPED), int(Status.PLAN_TO_WATCH)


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

    def save(self, path):  # pragma: no cover - not needed
        raise NotImplementedError

    @classmethod
    def load(cls, path):  # pragma: no cover
        raise NotImplementedError


def H(items, statuses, scores, user_key=-1) -> UserHistory:
    return UserHistory(np.array(items), np.array(statuses), np.array(scores), user_key=user_key)


# ---------------------------------------------------------------------------
# FranchiseNext
# ---------------------------------------------------------------------------
@pytest.fixture()
def franchise_setup():
    # franchise 10: 0 -> 1 -> 2 (sequel chain), 3 = side story after 0 (order 3)
    # franchise 20: 4 -> {6 (music, not recommendable, order 1), 5 (order 2)}
    # franchise 30: 7 singleton
    items = pd.DataFrame(
        {"item_idx": np.arange(8), "anime_id": 100 + np.arange(8), "recommendable": [True] * 6 + [False, True]}
    )
    a = lambda i: 100 + i  # noqa: E731
    franchises = pd.DataFrame(
        {
            "anime_id": [a(i) for i in range(8)],
            "franchise_id": [10, 10, 10, 10, 20, 20, 20, 30],
            "order": [0, 1, 2, 3, 0, 2, 1, 0],
            "prequel_ids": [[], [a(0)], [a(1)], [a(0)], [], [a(4)], [a(4)], []],
        }
    )
    return FranchiseNext(franchises, items, global_mean=7.0)


def finite(row: np.ndarray) -> dict[int, float]:
    idx = np.flatnonzero(np.isfinite(row))
    return {int(i): float(row[i]) for i in idx}


def test_franchise_next_rules(franchise_setup):
    fn = franchise_setup
    hs = [
        H([0], [C], [9]),  # completed A -> B (earliest eligible; side story 3 is later)
        H([0], [W], [0]),  # watching A: no prequel of B/3 completed -> nothing
        H([1], [C], [8]),  # completed B but skipped A -> A (no prequels); C gated on B: also ok but later
        H([4], [C], [8]),  # 6 is not recommendable -> 5
        H([0, 1], [C, P], [9, 0]),  # PTW B is not "watched" -> B still the next entry
        H([], [], []),  # empty
        H([0], [D], [3]),  # dropped only: franchise not started
    ]
    s = fn.score(hs)
    assert s.shape == (7, 8) and s.dtype == np.float32
    assert list(finite(s[0])) == [1]
    assert finite(s[0])[1] == pytest.approx(3.0)  # grade 3 (9 vs shrunk mean 7.33), single entry recency 0
    assert finite(s[1]) == {}
    assert list(finite(s[2])) == [0]
    assert list(finite(s[3])) == [5]
    assert list(finite(s[4])) == [1]
    assert finite(s[5]) == {} and finite(s[6]) == {}


def test_franchise_next_recency_bonus(franchise_setup):
    s = franchise_setup.score([H([0, 4], [C, C], [8, 8])])[0]
    got = finite(s)
    assert set(got) == {1, 5}
    assert got[5] - got[1] == pytest.approx(RECENCY_BONUS)  # franchise 20 touched most recently


def test_franchise_next_save_load(franchise_setup, tmp_path):
    hs = [H([0], [C], [9]), H([4, 1], [C, C], [8, 7])]
    path = tmp_path / "fn.npz"
    franchise_setup.save(str(path))
    loaded = FranchiseNext.load(str(path))
    np.testing.assert_array_equal(loaded.score(hs), franchise_setup.score(hs))


# ---------------------------------------------------------------------------
# ContentSimilarity
# ---------------------------------------------------------------------------
def content_features() -> FakeFeatures:
    genre = np.array([[1, 0], [1, 0], [1, 3], [2, 0], [2, 0], [2, 3]])
    studio = np.array([[1], [1], [2], [2], [3], [3]])
    return FakeFeatures(genre_idx=genre, studio_idx=studio, text=np.zeros((6, 4), dtype=np.float32))


def test_content_similarity_prefers_liked_genre():
    cs = ContentSimilarity(content_features())
    s = cs.score([H([0], [C], [10]), H([], [], [])])
    assert s.shape == (2, 6) and np.isfinite(s).all()
    assert min(s[0, 1], s[0, 2]) > max(s[0, 3], s[0, 4], s[0, 5])
    assert np.all(s[1] == 0)


def test_content_similarity_item_vectors_and_roundtrip(tmp_path):
    vec = np.eye(6, dtype=np.float32)
    vec[1] += vec[0]
    cs = ContentSimilarity(item_vectors=vec)
    hs = [H([0], [C], [9])]
    s = cs.score(hs)
    assert s[0, 1] > 0.5 and s[0, 3] == 0
    for model in (cs, ContentSimilarity(content_features())):
        path = tmp_path / "cs.npz"
        model.save(str(path))
        np.testing.assert_allclose(ContentSimilarity.load(str(path)).score(hs), model.score(hs), rtol=1e-6)


def test_history_arrays_grades():
    h = history_arrays([H([0, 1, 2], [C, C, D], [10, 4, 2]), H([], [], [])], global_mean=7.0)
    assert h.row.tolist() == [0, 0, 0]
    assert h.recency.tolist() == [0.0, 0.5, 1.0]
    assert h.grade.tolist()[0] == 3 and h.grade.tolist()[2] == 0
    assert h.user_mean[1] == pytest.approx(7.0)


# ---------------------------------------------------------------------------
# generate_candidates / candidate_recall
# ---------------------------------------------------------------------------
def test_generate_candidates_union_ranks_and_masks():
    n_users, n_items = 5, 12
    rng = np.random.default_rng(0)
    a = rng.normal(size=(n_users, n_items)).astype(np.float32)
    b = rng.normal(size=(n_users, n_items)).astype(np.float32)
    b[:, 0] = -np.inf  # b cannot score item 0
    b[:, 1] = np.nan  # nor item 1
    sources = {"a": FixedScores("a", a), "b": FixedScores("b", b)}
    hs = [H([u, u + 1], [C, C], [8, 7], user_key=u) for u in range(n_users)]
    mask = np.zeros(n_items, dtype=bool)
    mask[11] = True
    k = 4
    cands = generate_candidates(hs, sources, per_source=k, mask=mask, batch_size=2)

    assert list(cands.columns[:4]) == ["row", "user_key", "item_idx", "n_sources"]
    assert (cands[["row", "item_idx"]].sort_values(["row", "item_idx"]).index == cands.index).all()
    assert not cands.duplicated(["row", "item_idx"]).any()
    for u in range(n_users):
        cu = cands[cands.row == u]
        assert cu.user_key.eq(u).all()
        assert not cu.item_idx.isin([u, u + 1, 11]).any()  # history and mask excluded
        for name, m in (("a", a), ("b", b)):
            allowed = np.ones(n_items, dtype=bool)
            allowed[[u, u + 1, 11]] = False
            allowed &= np.isfinite(m[u])
            expect = np.flatnonzero(allowed)[np.argsort(-m[u][allowed], kind="stable")][:k]
            got = cu[cu[f"{name}_score"].notna()].sort_values(f"{name}_rank")
            assert got.item_idx.tolist() == expect.tolist()
            assert got[f"{name}_rank"].tolist() == list(range(1, k + 1))
            np.testing.assert_allclose(got[f"{name}_score"], m[u][expect])
            assert cu.loc[cu[f"{name}_score"].isna(), f"{name}_rank"].eq(k + 1).all()
        assert (cu.n_sources == cu.a_score.notna().astype(int) + cu.b_score.notna().astype(int)).all()
        assert not cu[cu.b_score.notna()].item_idx.isin([0, 1]).any()

    same = generate_candidates(hs, sources, per_source=k, mask=mask, batch_size=100)
    pd.testing.assert_frame_equal(cands, same)


def test_generate_candidates_empty_sources_frame():
    hs = [H([0], [C], [8], user_key=0)]
    m = np.full((1, 3), -np.inf, dtype=np.float32)
    cands = generate_candidates(hs, {"a": FixedScores("a", m)}, per_source=5)
    assert len(cands) == 0 and "a_score" in cands.columns and "a_rank" in cands.columns


def test_candidate_recall():
    cands = pd.DataFrame(
        {
            "row": [0, 0, 1],
            "user_key": [10, 10, 11],
            "item_idx": [1, 2, 5],
            "n_sources": [1, 2, 1],
            "a_score": [0.5, 0.4, np.nan],
            "a_rank": [1, 2, 3],
            "b_score": [np.nan, 0.9, 0.3],
            "b_rank": [3, 1, 1],
        }
    )
    targets = pd.DataFrame(
        {
            "user_key": [10, 10, 11, 11, 99],
            "item_idx": [1, 3, 5, 6, 1],
            "status": [2] * 5,
            "score": [9] * 5,
            "grade": [3] * 5,
        }
    )
    hs = [H([0], [C], [8], user_key=10), H([0], [C], [8], user_key=11)]
    r = candidate_recall(cands, targets, hs)
    assert r["n_users"] == 2
    assert r["union"] == pytest.approx(0.5)  # user 10: 1/2, user 11: 1/2
    assert r["sources"]["a"] == pytest.approx(0.25)  # 1/2, 0
    assert r["sources"]["b"] == pytest.approx(0.25)  # 0, 1/2
    assert r["marginal"]["a"] == pytest.approx(0.25)
    assert r["marginal"]["b"] == pytest.approx(0.25)
