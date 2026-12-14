"""Ranking metrics checked against hand-computed values."""
import math

import numpy as np
import pytest

from animerec.eval.metrics import (
    coverage_at_k,
    gains_from_grades,
    mean_popularity_at_k,
    ndcg_at_k,
    rank_of_relevant,
    recall_at_k,
    topk_from_scores,
)

NEG = -np.inf


def test_topk_order_ties_and_nan():
    scores = np.array([[0.1, 0.5, NEG, 0.3],
                       [np.nan, 1.0, 1.0, 0.0]], dtype=np.float32)
    assert topk_from_scores(scores, 2).tolist() == [[1, 3], [1, 2]]      # tie 1.0/1.0 -> lower idx first
    assert topk_from_scores(scores, 3).tolist() == [[1, 3, 0], [1, 2, 3]]


def test_topk_padding_with_infinite_scores():
    scores = np.array([[0.1, 0.5, NEG, 0.3]], dtype=np.float32)
    # default: always valid item indices, -inf item fills the tail only when needed
    assert topk_from_scores(scores, 4).tolist() == [[1, 3, 0, 2]]
    # with fill_value the -inf slot is replaced
    assert topk_from_scores(scores, 4, fill_value=-1).tolist() == [[1, 3, 0, -1]]
    # k larger than the catalogue is clipped
    assert topk_from_scores(scores, 10).shape == (1, 4)
    # -inf never returned when enough finite scores exist
    big = np.random.default_rng(0).normal(size=(5, 50)).astype(np.float32)
    big[:, ::2] = NEG
    top = topk_from_scores(big, 20)
    assert np.isfinite(np.take_along_axis(big, top, axis=1)).all()
    np.testing.assert_array_equal(top, np.argsort(-big, axis=1, kind="stable")[:, :20])


def test_recall_hand_computed():
    topk = np.array([[3, 1, 2],
                     [0, 4, 5],
                     [7, 8, 9]])
    relevant = [np.array([1, 5]), np.array([9]), np.array([7, 8, 1, 2])]
    # user0: 1 hit of 2 relevant -> 1/min(3,2) = 0.5; user1: 0/1; user2: 2 hits / min(3,4) = 2/3
    np.testing.assert_allclose(recall_at_k(topk, relevant, 3), [0.5, 0.0, 2 / 3])
    # k=1: user0 top=[3] -> 0/1; user2 top=[7] -> 1/1
    np.testing.assert_allclose(recall_at_k(topk, relevant, 1), [0.0, 0.0, 1.0])
    # user with no relevant items -> NaN; duplicate relevant entries count once
    rec = recall_at_k(topk[:2], [np.array([], dtype=int), np.array([0, 0])], 3)
    assert math.isnan(rec[0]) and rec[1] == 1.0


def test_recall_ignores_padding():
    topk = np.array([[2, -1, -1]])
    np.testing.assert_allclose(recall_at_k(topk, [np.array([2, 5])], 3), [0.5])


def test_ndcg_hand_computed():
    topk = np.array([[3, 1, 2],
                     [4, 5, 6]])
    gains = [{1: 3.0, 2: 1.0}, {4: 1.0}]
    dcg0 = 3.0 / math.log2(3) + 1.0 / math.log2(4)       # item 1 at rank 2, item 2 at rank 3
    idcg0 = 3.0 / math.log2(2) + 1.0 / math.log2(3)
    out = ndcg_at_k(topk, gains, 3)
    np.testing.assert_allclose(out, [dcg0 / idcg0, 1.0])
    assert out[0] == pytest.approx(0.659002, abs=1e-6)
    # k=1: user0 has no hit at rank 1 -> 0; ideal list truncated to the best gain
    np.testing.assert_allclose(ndcg_at_k(topk, gains, 1), [0.0, 1.0])
    # empty gains -> NaN
    assert math.isnan(ndcg_at_k(topk[:1], [{}], 3)[0])


def test_ndcg_ideal_truncated_at_k():
    # 3 relevant items, k=2: ideal DCG uses only the two best gains
    topk = np.array([[5, 6]])
    gains = [{5: 1.0, 6: 7.0, 7: 3.0}]
    dcg = 1.0 + 7.0 / math.log2(3)
    idcg = 7.0 + 3.0 / math.log2(3)
    np.testing.assert_allclose(ndcg_at_k(topk, gains, 2), [dcg / idcg])


def test_gains_from_grades():
    np.testing.assert_allclose(gains_from_grades(np.array([0, 1, 2, 3])), [0, 1, 3, 7])


def test_coverage_and_popularity():
    topk = np.array([[0, 1, 4],
                     [1, 2, -1]])
    assert coverage_at_k(topk, 10, 2) == pytest.approx(3 / 10)        # {0,1,2}
    assert coverage_at_k(topk, 10, 3) == pytest.approx(4 / 10)        # {0,1,2,4}; padding ignored
    log_pop = np.arange(10, dtype=float)
    assert mean_popularity_at_k(topk, log_pop, 2) == pytest.approx((0 + 1 + 1 + 2) / 4)
    assert mean_popularity_at_k(topk, log_pop, 3) == pytest.approx((0 + 1 + 4 + 1 + 2) / 5)


def test_rank_of_relevant_first_occurrence():
    # duplicates in a row (franchise ids) resolve to the first position
    topk = np.array([[7, 3, 7, -1]])
    ranks = rank_of_relevant(topk, np.array([0, 0, 0]), np.array([7, 3, 9]))
    assert ranks.tolist() == [0, 1, -1]
