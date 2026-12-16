"""Unit tests for the rule-based re-ranker (animerec.rerank)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from animerec.config import load_config
from animerec.data.schema import Status
from animerec.models.base import UserHistory
from animerec.rerank import ItemLookup, RerankConfig, franchise_entry_points, history_status, mmr_select, rerank

C, W, H, D, P = (int(Status.COMPLETED), int(Status.WATCHING), int(Status.ON_HOLD), int(Status.DROPPED),
                 int(Status.PLAN_TO_WATCH))
N = 14


def _items() -> pd.DataFrame:
    return pd.DataFrame({"item_idx": np.arange(N, dtype=np.int32), "anime_id": (100 + np.arange(N)).astype(np.int32),
                         "recommendable": True})


def _anime(**overrides: dict[int, dict]) -> pd.DataFrame:
    """Catalogue: all TV, aired, safe; item 7 music, 8 rx, 9 not yet aired. ``overrides`` per item idx."""
    rows = []
    for i in range(N):
        row = {"anime_id": 100 + i, "title": f"Show {i}", "media_type": "tv", "rating": "pg_13", "nsfw": "white",
               "airing_status": "finished_airing"}
        if i == 7:
            row["media_type"] = "music"
        if i == 8:
            row.update(rating="rx", nsfw="black")
        if i == 9:
            row["airing_status"] = "not_yet_aired"
        row.update(overrides.get(f"i{i}", {}))
        rows.append(row)
    return pd.DataFrame(rows)


def _franchises() -> pd.DataFrame:
    """F1: 0 -> 1 -> 2 (sequel chain). F2: 10, 11 (alternative versions, no order edges)."""
    return pd.DataFrame({
        "anime_id": [100, 101, 102, 110, 111],
        "franchise_id": [1, 1, 1, 2, 2],
        "order": [0, 1, 2, 0, 1],
        "prequel_ids": [[], [100], [101], [], []],
    })


def _hist(pairs: list[tuple[int, int]], scores: list[int] | None = None) -> UserHistory:
    idx = [p[0] for p in pairs]
    st = [p[1] for p in pairs]
    sc = scores if scores is not None else [0] * len(pairs)
    return UserHistory(np.array(idx, dtype=np.int32), np.array(st, dtype=np.int8), np.array(sc, dtype=np.int8))


def _ranked(order: list[int], scores: list[float] | None = None) -> pd.DataFrame:
    s = scores if scores is not None else list(np.linspace(1.0, 0.1, len(order)))
    return pd.DataFrame({"item_idx": order, "score": s, "sources": "ease"})


def _run(history, ranked, cfg=None, anime=None, franchises="default", vectors=None):
    fr = _franchises() if isinstance(franchises, str) else franchises
    return rerank(history, ranked, _items(), anime if anime is not None else _anime(), fr, vectors,
                  cfg or RerankConfig(top_n=20, mmr_lambda=1.0))


# ---------------------------------------------------------------------------
# on-list items and the PTW shelf
# ---------------------------------------------------------------------------
def test_on_list_items_removed_and_ptw_goes_to_shelf():
    history = _hist([(3, C), (4, P), (5, P), (6, D), (12, P)])
    ranked = _ranked([4, 3, 13, 6, 12, 0], [0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    main, shelf = _run(history, ranked)
    assert main["item_idx"].tolist() == [13, 0]
    # scored PTW items by score, then unscored PTW history items (most recently added first)
    assert shelf["item_idx"].tolist() == [4, 12, 5]
    assert np.isnan(shelf["score"].iloc[2])
    assert shelf["anime_id"].tolist() == [104, 112, 105]


def test_ptw_shelf_size_and_filters():
    history = _hist([(3, P), (4, P), (5, P), (8, P), (9, P)])
    ranked = _ranked([3, 4, 5, 8, 9])
    _, shelf = _run(history, ranked, RerankConfig(ptw_shelf_size=2, mmr_lambda=1.0))
    assert shelf["item_idx"].tolist() == [3, 4]
    _, shelf = _run(history, ranked, RerankConfig(ptw_shelf_size=10, mmr_lambda=1.0))
    assert shelf["item_idx"].tolist() == [3, 4, 5]                     # nsfw 8 and unaired 9 filtered
    _, shelf = _run(history, ranked, RerankConfig(ptw_shelf_size=10, mmr_lambda=1.0, exclude_nsfw=False,
                                                  exclude_unaired=False))
    assert shelf["item_idx"].tolist() == [3, 4, 5, 8, 9]


def test_ptw_items_never_in_main_list():
    history = _hist([(13, P)])
    main, shelf = _run(history, _ranked([13, 12]))
    assert 13 not in main["item_idx"].tolist()
    assert shelf["item_idx"].tolist() == [13]


# ---------------------------------------------------------------------------
# content filters
# ---------------------------------------------------------------------------
def test_nsfw_unaired_and_media_filters():
    ranked = _ranked([7, 8, 9, 12])
    main, _ = _run(_hist([]), ranked)
    assert main["item_idx"].tolist() == [12]
    main, _ = _run(_hist([]), ranked, RerankConfig(exclude_nsfw=False, mmr_lambda=1.0))
    assert main["item_idx"].tolist() == [8, 12]
    main, _ = _run(_hist([]), ranked, RerankConfig(exclude_unaired=False, mmr_lambda=1.0))
    assert main["item_idx"].tolist() == [9, 12]
    main, _ = _run(_hist([]), ranked, RerankConfig(exclude_nsfw=False, exclude_unaired=False, mmr_lambda=1.0))
    assert main["item_idx"].tolist() == [8, 9, 12]                     # music is never recommended


def test_nsfw_by_flag_alone_and_items_recommendable_column():
    anime = _anime(i12={"rating": "r", "nsfw": "black"})
    main, _ = _run(_hist([]), _ranked([12, 13]), anime=anime)
    assert main["item_idx"].tolist() == [13]
    items = _items()
    items.loc[13, "recommendable"] = False
    main, _ = rerank(_hist([]), _ranked([12, 13]), items, _anime(), None, None, RerankConfig(mmr_lambda=1.0))
    assert main["item_idx"].tolist() == [12]


def test_out_of_range_and_duplicate_candidates_are_ignored():
    main, _ = _run(_hist([]), _ranked([12, 12, 99, -1, 13]))
    assert main["item_idx"].tolist() == [12, 13]


# ---------------------------------------------------------------------------
# sequel gate
# ---------------------------------------------------------------------------
def test_sequel_gate_replaces_with_franchise_start():
    main, _ = _run(_hist([]), _ranked([2, 12], [0.9, 0.5]))
    assert main["item_idx"].tolist() == [0, 12]
    assert main["replaced_from"].tolist() == [2, -1]
    assert main["score"].tolist() == [0.9, 0.5]                        # replacement takes the candidate's slot


def test_sequel_gate_replaces_with_next_unwatched_entry():
    main, _ = _run(_hist([(0, C)]), _ranked([2, 12]))
    assert main["item_idx"].tolist() == [1, 12]
    assert main["replaced_from"].tolist() == [2, -1]
    assert main["franchise_started"].tolist() == [True, False]


def test_sequel_passes_when_prequels_completed():
    main, _ = _run(_hist([(0, C), (1, C)]), _ranked([2]))
    assert main["item_idx"].tolist() == [2]
    assert main["replaced_from"].tolist() == [-1]
    assert bool(main["franchise_started"].iloc[0])


@pytest.mark.parametrize("prequel_status", [W, H, D, P])
def test_sequel_dropped_when_prequel_not_completed_and_no_entry(prequel_status):
    # 0 completed, 1 on the list but not completed -> 2 is gated, and no unwatched entry is watchable
    main, _ = _run(_hist([(0, C), (1, prequel_status)]), _ranked([2, 12]))
    assert main["item_idx"].tolist() == [12]


def test_sequel_replacement_must_pass_filters():
    anime = _anime(i0={"rating": "rx"})
    main, _ = _run(_hist([]), _ranked([2, 12]), anime=anime)
    assert main["item_idx"].tolist() == [12]                            # entry point 0 is NSFW -> dropped
    main, _ = _run(_hist([]), _ranked([2, 12]), RerankConfig(exclude_nsfw=False, mmr_lambda=1.0), anime=anime)
    assert main["item_idx"].tolist() == [0, 12]


def _short_special(minutes: float, media: str = "tv_special", episodes: int = 1) -> dict:
    return {"media_type": media, "num_episodes": episodes, "average_episode_duration": minutes * 60 / episodes}


def test_minor_entries_filtered():
    anime = _anime(i3=_short_special(24.5),                              # recap-length TV special
                   i4={"title": "Show 4 Recap"},                          # recap by title
                   i5={"is_recap": True},                                 # recap by relation flag
                   i6=_short_special(66, media="special"),                # long special: kept
                   i12=_short_special(5, media="ova"),                    # short film: kept by default
                   i13=_short_special(27.5, episodes=11))                 # 11 x 2.5 min chibi shorts
    ranked = _ranked([3, 4, 5, 6, 12, 13])
    main, _ = _run(_hist([]), ranked, anime=anime)
    assert main["item_idx"].tolist() == [6, 12]
    main, _ = _run(_hist([]), ranked, RerankConfig(min_total_minutes=15, mmr_lambda=1.0), anime=anime)
    assert main["item_idx"].tolist() == [6]
    main, _ = _run(_hist([]), ranked, RerankConfig(exclude_minor=False, mmr_lambda=1.0), anime=anime)
    assert main["item_idx"].tolist() == [3, 4, 5, 6, 12, 13]


def test_minor_entries_off_the_ptw_shelf():
    anime = _anime(i4={"title": "Show 4 Recap"})
    _, shelf = _run(_hist([(4, P), (5, P)]), _ranked([4, 5]), anime=anime)
    assert shelf["item_idx"].tolist() == [5]


def test_minor_prequel_not_required_and_never_the_entry_point():
    # chain 0 -> 1 -> 2 where 1 is a recap special
    anime = _anime(i1=_short_special(24))
    main, _ = _run(_hist([(0, C)]), _ranked([2]), anime=anime)
    assert main["item_idx"].tolist() == [2]                               # 1 is optional
    assert main["replaced_from"].tolist() == [-1]
    # 0 is minor: the gated sequel 2 is swapped for 1, the first real entry
    anime = _anime(i0=_short_special(20, media="special"))
    main, _ = _run(_hist([]), _ranked([2, 12]), anime=anime)
    assert main["item_idx"].tolist() == [1, 12]
    assert main["replaced_from"].tolist() == [2, -1]


def test_replacement_deduplicates_with_existing_candidate():
    cfg = RerankConfig(one_per_franchise=False, mmr_lambda=1.0)
    main, _ = _run(_hist([]), _ranked([2, 0, 12]), cfg)
    assert main["item_idx"].tolist() == [0, 12]
    assert main["replaced_from"].tolist() == [2, -1]


def test_franchise_entry_points_and_history_status():
    lookup = ItemLookup.build(_items(), _anime(), _franchises())
    status = history_status(_hist([(0, C)]), lookup.n_items)
    entry = franchise_entry_points(lookup, status)
    assert entry[lookup.franchise[2]] == 1
    assert entry[lookup.franchise[10]] == 10
    assert entry[lookup.franchise[12]] == 12                           # singleton franchise
    assert not lookup.has_franchise[12] and lookup.has_franchise[0]


# ---------------------------------------------------------------------------
# one per franchise
# ---------------------------------------------------------------------------
def test_one_per_franchise():
    ranked = _ranked([10, 11, 12])
    main, _ = _run(_hist([]), ranked)
    assert main["item_idx"].tolist() == [10, 12]
    main, _ = _run(_hist([]), ranked, RerankConfig(one_per_franchise=False, mmr_lambda=1.0))
    assert main["item_idx"].tolist() == [10, 11, 12]


def test_without_franchise_table_everything_is_a_singleton():
    main, _ = _run(_hist([]), _ranked([2, 10, 11]), franchises=None)
    assert main["item_idx"].tolist() == [2, 10, 11]
    assert main["replaced_from"].tolist() == [-1, -1, -1]


# ---------------------------------------------------------------------------
# MMR and top_n
# ---------------------------------------------------------------------------
def test_mmr_select_diversifies():
    vecs = np.array([[1, 0], [1, 0.01], [0, 1]], dtype=np.float32)
    scores = np.array([1.0, 0.95, 0.5])
    assert mmr_select(scores, vecs, 2, 1.0).tolist() == [0, 1]
    assert mmr_select(scores, vecs, 2, 0.5).tolist() == [0, 2]
    assert mmr_select(scores, None, 2, 0.5).tolist() == [0, 1]
    assert mmr_select(scores, vecs, 10, 0.5).tolist() == [0, 2, 1]
    assert mmr_select(scores, vecs, 0, 0.5).tolist() == []
    # non-finite scores and zero vectors do not break it
    out = mmr_select(np.array([np.inf, 1.0, -np.inf]), np.zeros((3, 2)), 3, 0.5)
    assert sorted(out.tolist()) == [0, 1, 2]


def test_rerank_applies_mmr_and_top_n():
    vectors = np.zeros((N, 2), dtype=np.float32)
    vectors[3] = [1, 0]
    vectors[4] = [1, 0.01]
    vectors[5] = [0, 1]
    ranked = _ranked([3, 4, 5], [1.0, 0.95, 0.5])
    main, _ = _run(_hist([]), ranked, RerankConfig(top_n=2, mmr_lambda=0.5), vectors=vectors)
    assert main["item_idx"].tolist() == [3, 5]
    assert main["rank"].tolist() == [0, 1]
    main, _ = _run(_hist([]), ranked, RerankConfig(top_n=2, mmr_lambda=1.0), vectors=vectors)
    assert main["item_idx"].tolist() == [3, 4]


def test_output_columns_and_extra_columns_kept():
    main, shelf = _run(_hist([(4, P)]), _ranked([12, 4]))
    for col in ("item_idx", "score", "sources", "anime_id", "franchise_id", "replaced_from",
                "franchise_started", "rank"):
        assert col in main.columns
    assert main["anime_id"].tolist() == [112]
    assert list(shelf.columns) == ["item_idx", "score", "anime_id"]


def test_empty_inputs():
    main, shelf = _run(_hist([]), _ranked([]))
    assert main.empty and shelf.empty


def test_config_from_full_config():
    cfg = load_config({"rerank": {"top_n": 7, "mmr_lambda": 0.5}})
    rc = RerankConfig.from_config(cfg)
    assert rc.top_n == 7 and rc.mmr_lambda == 0.5 and rc.exclude_nsfw is True
    assert rc.with_top_n(3).top_n == 3 and rc.with_top_n(None) is rc


def test_rerank_on_synthetic_catalogue(synthetic):
    """Smoke test with real-shaped tables (franchise builder output, list columns, rx titles)."""
    from animerec.data.franchise import build_franchises

    anime = synthetic.anime
    items = pd.DataFrame({"item_idx": np.arange(len(anime), dtype=np.int32),
                          "anime_id": np.sort(anime["anime_id"].to_numpy())})
    franchises = build_franchises(synthetic.relations, anime)
    rng = np.random.default_rng(0)
    ranked = pd.DataFrame({"item_idx": rng.permutation(len(items)), "score": np.linspace(1, 0, len(items))})
    history = UserHistory(np.arange(0, 40, dtype=np.int32), np.full(40, C, np.int8), np.full(40, 8, np.int8))
    vectors = rng.normal(size=(len(items), 8)).astype(np.float32)
    main, _ = rerank(history, ranked, items, anime, franchises, vectors, RerankConfig(top_n=15))
    assert len(main) == 15
    assert not set(main["item_idx"]) & set(range(40))
    assert main["franchise_id"].is_unique
    merged = main.merge(anime, on="anime_id")
    assert not (merged["rating"] == "rx").any()
    assert not merged["media_type"].isin(["music"]).any()
    assert not (merged["airing_status"] == "not_yet_aired").any()
