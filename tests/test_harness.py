"""Evaluation harness on a hand-built split stand-in (independent of data.splits)."""

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

from animerec.eval.harness import compare, evaluate, score_in_batches
from animerec.models.base import UserHistory

N_ITEMS = 6
LOG_POP = np.array([3.0, 1.0, 2.0, 0.5, 4.0, 0.0])


@dataclass
class StubSplit:
    """Minimal object with the attributes evaluate() uses from data.splits.Split."""

    items: pd.DataFrame
    item_stats: pd.DataFrame
    hist: list[UserHistory]
    tgt: pd.DataFrame
    meta: dict = field(default_factory=dict)

    @property
    def n_items(self) -> int:
        return len(self.items)

    def histories(self, fold: str) -> list[UserHistory]:
        return self.hist

    def targets(self, fold: str) -> pd.DataFrame:
        return self.tgt


class FixedScores:
    """Same scores for everyone (item 0 best); records how many users it scored."""

    name = "fixed"

    def __init__(self, scores=None, readonly=False):
        self.scores = np.asarray(scores if scores is not None else [6, 5, 4, 3, 2, 1], dtype=np.float32)
        self.readonly = readonly
        self.n_scored = 0

    def fit(self, data):
        return self

    def score(self, histories):
        self.n_scored += len(histories)
        if self.readonly:
            return np.broadcast_to(self.scores, (len(histories), len(self.scores)))
        return np.repeat(self.scores[None], len(histories), axis=0)

    def save(self, path):
        pass

    @classmethod
    def load(cls, path):
        return cls()


@pytest.fixture()
def split():
    items = pd.DataFrame(
        {
            "item_idx": np.arange(N_ITEMS),
            "aired_before_cutoff": [True, True, True, True, True, False],  # item 5 not aired
            "recommendable": [True, True, True, True, False, True],  # item 4 is e.g. a music video
        }
    )
    stats = pd.DataFrame({"item_idx": np.arange(N_ITEMS), "log_pop": LOG_POP})
    hist = [
        UserHistory([0], [2], [8], user_key=10),
        UserHistory([1], [2], [7], user_key=20),
        UserHistory([2], [2], [9], user_key=30),  # no targets -> must not be scored
    ]
    tgt = pd.DataFrame(
        {
            "user_key": [10, 10, 10, 20, 20],
            "item_idx": [2, 3, 5, 0, 4],
            "status": [2, 2, 2, 2, 2],
            "score": [10, 0, 9, 8, 9],
            "grade": [3, 1, 3, 2, 3],
        }
    )
    return StubSplit(items, stats, hist, tgt)


def test_evaluate_hand_computed(split):
    model = FixedScores()
    res = evaluate(model, split, ks=(1, 2, 3), niche_buckets=2)
    # targets on unaired item 5 and non-recommendable item 4 are dropped; user 30 has none
    assert res["n_users"] == 2 and res["n_targets"] == 3 and res["n_items_eval"] == 4
    assert model.n_scored == 2
    # user 10 (history {0}) ranking: 1,2,3 ; targets {2: g3, 3: g1}
    # user 20 (history {1}) ranking: 0,2,3 ; targets {0: g2}
    assert res["recall@1"] == pytest.approx((0.0 + 1.0) / 2)
    assert res["recall@2"] == pytest.approx((0.5 + 1.0) / 2)
    assert res["recall@3"] == pytest.approx(1.0)
    ndcg2_u10 = (7 / math.log2(3)) / (7 + 1 / math.log2(3))
    assert res["ndcg@2"] == pytest.approx((ndcg2_u10 + 1.0) / 2)
    # coverage over the 4 evaluable items
    assert res["coverage@1"] == pytest.approx(2 / 4)  # {1, 0}
    assert res["coverage@3"] == pytest.approx(4 / 4)
    assert res["pop@1"] == pytest.approx((LOG_POP[1] + LOG_POP[0]) / 2)
    # niche buckets: user 20's history (item 1, log_pop 1) is more niche than user 10's (item 0, 3)
    assert res["recall@1_by_niche"] == pytest.approx([1.0, 0.0])
    assert res["niche_sizes"] == [1, 1]


def test_batching_does_not_change_results(split):
    a = evaluate(FixedScores(), split, ks=(1, 2, 3), batch_size=1)
    b = evaluate(FixedScores(readonly=True), split, ks=(1, 2, 3), batch_size=1024)
    for key in ("recall@1", "recall@2", "ndcg@3", "coverage@2", "pop@3"):
        assert a[key] == pytest.approx(b[key])


def test_item_subset_restricts_scoring_and_targets(split):
    res = evaluate(FixedScores(), split, ks=(1, 2), item_subset=np.array([2, 3]))
    # only user 10 has targets in {2, 3}; their ranking within the subset is 2, 3
    assert res["n_users"] == 1 and res["n_items_eval"] == 2
    assert res["recall@1"] == pytest.approx(1.0)
    assert res["ndcg@2"] == pytest.approx(1.0)


def test_franchise_collapsed_recall(split):
    # items 1 and 2 are the same franchise: recommending 1 counts as a hit for target 2
    franchise_of = np.array([0, 7, 7, 3, 4, -1])
    res = evaluate(FixedScores(), split, ks=(1, 2), franchise_of=franchise_of)
    # user 10 target franchises {7, 3}; top1 = [1] -> franchise 7 hit -> 1 / min(1, 2) = 1
    assert res["franchise_recall@1"] == pytest.approx(1.0)
    # top2 = [1, 2] -> franchises {7}; 1 of 2 target franchises -> 0.5; user 20 -> 1
    assert res["franchise_recall@2"] == pytest.approx(0.75)


def test_no_targets_returns_nan(split):
    split.tgt = split.tgt.iloc[:0]
    res = evaluate(FixedScores(), split, ks=(5,))
    assert res["n_users"] == 0 and math.isnan(res["recall@5"])


def test_compare_and_score_in_batches(split):
    df = compare([FixedScores(), FixedScores([1, 2, 3, 4, 5, 6])], split, ks=(1,), niche_buckets=2)
    assert len(df) == 2 and "recall@1" in df.columns and "recall@1_niche0" in df.columns
    batches = list(score_in_batches(FixedScores(), split.hist, 2))
    assert [b[0] for b in batches] == [slice(0, 2), slice(2, 3)]
    assert batches[0][1].dtype == np.float32 and batches[0][1].shape == (2, N_ITEMS)
