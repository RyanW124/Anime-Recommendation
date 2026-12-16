"""Franchise grouping and watch order."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from animerec.data.franchise import build_franchises, load_franchises, save_franchises
from animerec.data.schema import ORDER_RELATIONS


def _anime(rows: list[tuple[int, str | None]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "anime_id": [r[0] for r in rows],
            "start_date": [r[1] for r in rows],
            "start_year": [int(r[1][:4]) if r[1] else -1 for r in rows],
        }
    )


def _rel(edges: list[tuple[int, int, str]]) -> pd.DataFrame:
    return pd.DataFrame(edges, columns=["anime_id", "related_id", "relation_type"])


S1, S2, S3, OVA, RECAP, OTHER, A, B, X, Y = 100, 200, 300, 250, 150, 900, 10, 20, 30, 40


def _hand_built() -> tuple[pd.DataFrame, pd.DataFrame]:
    anime = _anime(
        [
            (S1, "2010-04-02"),
            (S2, "2012-01-08"),
            (S3, "2014-07"),
            (OVA, "2013-03-20"),
            (RECAP, None),
            (OTHER, "2009-01-01"),
            (A, "2001-01-01"),
            (B, "2003-01-01"),
            (X, "2020-01-01"),
            (Y, "2019-01-01"),
        ]
    )
    rel = _rel(
        [
            (S1, S2, "sequel"),
            (S2, S1, "prequel"),
            (S2, S3, "sequel"),  # S3's own 'prequel' edge is missing in the data
            (S2, OVA, "side_story"),
            (OVA, S2, "parent_story"),
            (RECAP, S1, "summary"),
            (S1, OTHER, "character"),
            (OTHER, S1, "character"),  # must not merge
            (A, 999, "sequel"),
            (999, B, "sequel"),  # 999 is not in the catalogue but links A and B
            (X, Y, "sequel"),
            (Y, X, "sequel"),  # inconsistent data: a cycle
        ]
    )
    return rel, anime


def test_hand_built_sequel_chain_with_side_story():
    rel, anime = _hand_built()
    fr = build_franchises(rel, anime).set_index("anime_id")
    assert len(fr) == len(anime)
    main = fr.loc[[S1, S2, S3, OVA, RECAP]]
    assert main["franchise_id"].nunique() == 1
    assert fr.loc[OTHER, "franchise_id"] != fr.loc[S1, "franchise_id"]
    # topological by sequel edges; side story slots in by date; unknown date last
    assert main["order"].to_dict() == {S1: 0, S2: 1, S3: 3, OVA: 2, RECAP: 4}
    assert fr.loc[S1, "prequel_ids"] == [] and fr.loc[S2, "prequel_ids"] == [S1]
    assert fr.loc[S3, "prequel_ids"] == [S2] and fr.loc[OVA, "prequel_ids"] == []
    # an off-catalogue id still connects shows, but is not a usable prequel
    assert fr.loc[A, "franchise_id"] == fr.loc[B, "franchise_id"]
    assert fr.loc[B, "prequel_ids"] == []
    assert (fr.loc[A, "order"], fr.loc[B, "order"]) == (0, 1)
    # cycles are broken deterministically (earliest start first)
    assert fr.loc[X, "franchise_id"] == fr.loc[Y, "franchise_id"]
    assert (fr.loc[Y, "order"], fr.loc[X, "order"]) == (0, 1)
    assert fr.loc[X, "prequel_ids"] == [Y] and fr.loc[Y, "prequel_ids"] == []  # no deadlock
    # singletons and dense ids
    assert fr.loc[OTHER, "order"] == 0
    assert sorted(fr["franchise_id"].unique()) == list(range(fr["franchise_id"].nunique()))
    assert fr["franchise_id"].nunique() == 4  # {A,B}, {X,Y}, main, {OTHER}


def test_dtypes_and_save_load_roundtrip(tmp_path):
    rel, anime = _hand_built()
    fr = build_franchises(rel, anime)
    assert fr.dtypes[["anime_id", "franchise_id", "order"]].tolist() == [np.dtype("int32")] * 3
    save_franchises(fr, tmp_path)
    back = load_franchises(tmp_path)
    pd.testing.assert_frame_equal(back.reset_index(drop=True), fr.reset_index(drop=True))
    assert isinstance(back.loc[0, "prequel_ids"], list)


def test_synthetic_relations(synthetic):
    anime, rel = synthetic.anime, synthetic.relations
    assert (rel["relation_type"] == "character").any()
    fr = build_franchises(rel, anime)
    assert len(fr) == len(anime) and fr["anime_id"].is_unique

    # expected partition: components over sequel/prequel edges only (synthetic has no other franchise types)
    ids = np.sort(anime["anime_id"].to_numpy())
    order_edges = rel[rel["relation_type"].isin(ORDER_RELATIONS)]
    s = np.searchsorted(ids, order_edges["anime_id"].to_numpy())
    d = np.searchsorted(ids, order_edges["related_id"].to_numpy())
    _, expected = connected_components(coo_matrix((np.ones(len(s)), (s, d)), shape=(len(ids),) * 2), directed=False)
    got = fr.set_index("anime_id").loc[ids, "franchise_id"].to_numpy()
    pairs = pd.DataFrame({"e": expected, "g": got}).drop_duplicates()
    assert pairs["e"].is_unique and pairs["g"].is_unique  # identical partitions

    # some character edge links two different franchises (and did not merge them)
    fid = fr.set_index("anime_id")["franchise_id"]
    char = rel[rel["relation_type"] == "character"]
    assert (fid.loc[char["anime_id"]].to_numpy() != fid.loc[char["related_id"]].to_numpy()).any()

    # every sequel comes after its prequel, and lists it as a direct prequel
    fr_idx = fr.set_index("anime_id")
    seq = rel[rel["relation_type"] == "sequel"]
    assert (fr_idx.loc[seq["anime_id"], "order"].to_numpy() < fr_idx.loc[seq["related_id"], "order"].to_numpy()).all()
    for before, after in zip(seq["anime_id"], seq["related_id"], strict=True):
        assert before in fr_idx.loc[after, "prequel_ids"]
    # orders are 0..n-1 within every franchise
    assert (fr.groupby("franchise_id")["order"].agg(lambda o: sorted(o) == list(range(len(o))))).all()


def test_empty_relations():
    anime = _anime([(1, "2020-01-01"), (2, None)])
    fr = build_franchises(_rel([]), anime)
    assert fr["franchise_id"].tolist() == [0, 1] and fr["order"].tolist() == [0, 0]
    assert fr["prequel_ids"].tolist() == [[], []]


def test_crossover_does_not_fuse_franchises():
    # Series A: 1 -> 2 (+ side story 3); series B: 10 -> 11; series C: 20 alone.
    # 30 is a crossover special linked as a side story of both A and B.
    # 40 is an ordinary side story of B only; 50 links A to single-entry C (not "substantial").
    anime = _anime(
        [
            (1, "2000-01-01"),
            (2, "2001-01-01"),
            (3, "2001-06-01"),
            (10, "2005-01-01"),
            (11, "2006-01-01"),
            (20, "2010-01-01"),
            (30, "2008-01-01"),
            (40, "2007-01-01"),
            (50, "2011-01-01"),
        ]
    )
    rel = _rel(
        [
            (1, 2, "sequel"),
            (2, 1, "prequel"),
            (3, 1, "parent_story"),
            (1, 3, "side_story"),
            (10, 11, "sequel"),
            (11, 10, "prequel"),
            (30, 1, "parent_story"),
            (1, 30, "side_story"),
            (30, 10, "parent_story"),
            (10, 30, "side_story"),
            (40, 10, "parent_story"),
            (10, 40, "side_story"),
            (50, 2, "parent_story"),
            (50, 20, "parent_story"),
        ]
    )
    fid = build_franchises(rel, anime).set_index("anime_id")["franchise_id"]
    assert fid[1] == fid[2] == fid[3]  # side story merges as usual
    assert fid[10] == fid[11] == fid[40]
    assert fid[1] != fid[10]  # the crossover does not fuse A and B
    assert fid[30] not in (fid[1], fid[10])  # and is a franchise of its own
    assert fid[50] == fid[1] == fid[20]  # C has one entry: not a crossover partner
