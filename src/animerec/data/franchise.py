"""Franchises: connected components of the typed relation graph, with a watch order.

* **Grouping** uses only :data:`~animerec.data.schema.FRANCHISE_RELATIONS` edges,
  treated as undirected. Loose links such as ``character`` or ``other`` would
  snowball unrelated shows into one giant component, so they are ignored.
  Related ids missing from the catalogue still connect the shows around them.
  It runs in two stages. *Core* groups come from :data:`CORE_RELATIONS` (sequels,
  alternative versions/settings, summaries). Side-story links (:data:`SOFT_RELATIONS`)
  then merge cores, except through a *crossover*: a core with side-story links to two
  or more other cores that each have at least two entries and at least its own size
  (e.g. "Lupin III vs. Detective Conan"). A crossover stays a franchise of its own
  instead of fusing the series it connects.
* **Order** is a topological order over ``sequel``/``prequel`` edges
  (``A -sequel-> B`` and ``B -prequel-> A`` both mean "watch A first"), with ties
  broken by start date and then ``anime_id``. Side stories, movies and other
  entries without order edges therefore slot in chronologically. Cycles from
  inconsistent MAL data are broken at the earliest remaining entry.
* **prequel_ids** are the *direct* prequels of an entry that exist in the catalogue
  (always earlier in ``order``; edges of a broken cycle that contradict it are dropped).

Output (``franchises.parquet``): ``anime_id, franchise_id, order, prequel_ids``;
``franchise_id`` is dense (0..F-1, numbered by each franchise's smallest anime_id)
and ``order`` is 0 for the first entry. Every catalogue anime has a row.
"""

from __future__ import annotations

import heapq
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from animerec.data.schema import FRANCHISE_RELATIONS

logger = logging.getLogger(__name__)

FRANCHISE_FILE = "franchises.parquet"
FRANCHISE_SCHEMA = pa.schema(
    [
        ("anime_id", pa.int32()),
        ("franchise_id", pa.int32()),
        ("order", pa.int32()),
        ("prequel_ids", pa.list_(pa.int32())),
    ]
)
_UNKNOWN_DATE = np.int64(99_999_999)
#: Relations that always put two entries in the same franchise.
CORE_RELATIONS = frozenset({"sequel", "prequel", "alternative_version", "alternative_setting", "full_story", "summary"})
#: Side-story links: merge cores unless they come from a crossover.
SOFT_RELATIONS = frozenset(FRANCHISE_RELATIONS) - CORE_RELATIONS


def build_franchises(relations: pd.DataFrame, anime: pd.DataFrame) -> pd.DataFrame:
    """Group the catalogue into franchises and order each one. See the module docstring."""
    anime_ids = anime["anime_id"].to_numpy(dtype=np.int64)
    if len(np.unique(anime_ids)) != len(anime_ids):
        raise ValueError("anime table has duplicate anime_id values")
    rel = relations.loc[
        relations["relation_type"].isin(FRANCHISE_RELATIONS), ["anime_id", "related_id", "relation_type"]
    ]
    src_id = rel["anime_id"].to_numpy(dtype=np.int64)
    dst_id = rel["related_id"].to_numpy(dtype=np.int64)
    rtype = rel["relation_type"].to_numpy(dtype=object)

    # Graph nodes: the catalogue plus any related id it points to (they still connect shows).
    nodes = np.unique(np.concatenate([anime_ids, src_id, dst_id]))
    n = len(nodes)
    src = np.searchsorted(nodes, src_id)
    dst = np.searchsorted(nodes, dst_id)
    comp = _group(n, src, dst, np.isin(rtype, list(CORE_RELATIONS)))

    # Order edges: before -> after.
    is_seq = rtype == "sequel"
    is_pre = rtype == "prequel"
    before = np.concatenate([src[is_seq], dst[is_pre]])
    after = np.concatenate([dst[is_seq], src[is_pre]])
    keep = before != after
    pairs = (
        np.unique(np.stack([before[keep], after[keep]], axis=1), axis=0)
        if keep.any()
        else np.empty((0, 2), dtype=np.int64)
    )

    date_key = np.full(n, _UNKNOWN_DATE, dtype=np.int64)
    date_key[np.searchsorted(nodes, anime_ids)] = _date_keys(anime)
    rank = _topological_rank(n, pairs[:, 0], pairs[:, 1], date_key)

    # Restrict to the catalogue, number franchises densely by their smallest anime_id.
    cat_idx = np.searchsorted(nodes, anime_ids)
    df = pd.DataFrame({"anime_id": anime_ids, "_comp": comp[cat_idx], "_rank": rank[cat_idx]})
    comp_min = df.groupby("_comp")["anime_id"].transform("min")
    df["franchise_id"] = comp_min.rank(method="dense").astype(np.int64) - 1
    df = df.sort_values(["franchise_id", "_rank"], kind="stable")
    df["order"] = df.groupby("franchise_id").cumcount()

    # Direct prequels within the catalogue. Pairs contradicting the final order (only possible
    # in broken cycles) are dropped so the sequel gate can never deadlock.
    in_cat = (
        np.isin(nodes[pairs[:, 0]], anime_ids)
        & np.isin(nodes[pairs[:, 1]], anime_ids)
        & (rank[pairs[:, 0]] < rank[pairs[:, 1]])
    )
    pre = pd.DataFrame({"anime_id": nodes[pairs[in_cat, 1]], "prequel": nodes[pairs[in_cat, 0]]})
    pre_lists = (
        pre.sort_values(["anime_id", "prequel"]).groupby("anime_id")["prequel"].agg(lambda s: s.astype(int).tolist())
    )
    df["prequel_ids"] = df["anime_id"].map(pre_lists)
    df["prequel_ids"] = [v if isinstance(v, list) else [] for v in df["prequel_ids"]]

    out = (
        df[["anime_id", "franchise_id", "order", "prequel_ids"]]
        .astype({"anime_id": "int32", "franchise_id": "int32", "order": "int32"})
        .reset_index(drop=True)
    )
    sizes = out["franchise_id"].value_counts()
    logger.info(
        "Built %d franchises over %d anime (%d multi-entry, largest %d)",
        len(sizes),
        len(out),
        int((sizes > 1).sum()),
        int(sizes.max()) if len(sizes) else 0,
    )
    return out


def save_franchises(franchises: pd.DataFrame, processed_dir: Path) -> Path:
    """Write ``franchises.parquet`` atomically; returns its path."""
    path = Path(processed_dir) / FRANCHISE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(franchises[FRANCHISE_SCHEMA.names], schema=FRANCHISE_SCHEMA, preserve_index=False)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)
    return path


def load_franchises(processed_dir: Path) -> pd.DataFrame:
    """Read ``franchises.parquet`` (``prequel_ids`` as Python lists of int)."""
    df = pd.read_parquet(Path(processed_dir) / FRANCHISE_FILE)
    df["prequel_ids"] = [[] if v is None else [int(x) for x in v] for v in df["prequel_ids"]]
    return df.astype({"anime_id": "int32", "franchise_id": "int32", "order": "int32"})


# ---------------------------------------------------------------------- helpers
def _components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    adj = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n)).tocsr()
    return connected_components(adj, directed=True, connection="weak")[1]


def _group(n: int, src: np.ndarray, dst: np.ndarray, core: np.ndarray) -> np.ndarray:
    """Component label per node: core components merged along non-crossover side-story links."""
    core_comp = _components(n, src[core], dst[core])
    n_core = int(core_comp.max()) + 1 if n else 0
    size = np.bincount(core_comp, minlength=n_core)
    ca, cb = core_comp[src[~core]], core_comp[dst[~core]]
    diff = ca != cb
    pairs = (
        np.unique(np.sort(np.stack([ca[diff], cb[diff]], axis=1), axis=1), axis=0)
        if diff.any()
        else np.empty((0, 2), dtype=np.int64)
    )
    # Directed view of every soft link between distinct cores, to count each core's neighbours.
    me = np.concatenate([pairs[:, 0], pairs[:, 1]])
    other = np.concatenate([pairs[:, 1], pairs[:, 0]])
    big = (size[other] >= 2) & (size[other] >= size[me])
    bridge = np.bincount(me[big], minlength=n_core) >= 2
    if bridge.any():
        logger.info("Franchise grouping: %d crossover core(s) kept apart from the series they link", int(bridge.sum()))
    keep = ~(bridge[pairs[:, 0]] | bridge[pairs[:, 1]])
    merged = _components(n_core, pairs[keep, 0], pairs[keep, 1])
    return merged[core_comp]


def _date_keys(anime: pd.DataFrame) -> np.ndarray:
    """Sortable int keys YYYYMMDD from start_date (partial dates sort first in their year/month).

    Falls back to ``start_year`` when the date is missing; unknown dates sort last.
    """
    s = (
        anime["start_date"].astype("string").fillna("")
        if "start_date" in anime
        else pd.Series([""] * len(anime), dtype="string")
    )
    year = pd.to_numeric(s.str.slice(0, 4), errors="coerce")
    month = pd.to_numeric(s.str.slice(5, 7), errors="coerce").fillna(0)
    day = pd.to_numeric(s.str.slice(8, 10), errors="coerce").fillna(0)
    if "start_year" in anime:
        sy = pd.to_numeric(anime["start_year"], errors="coerce")
        year = year.fillna(sy.where(sy > 0))
    key = year * 10_000 + month * 100 + day
    return key.fillna(_UNKNOWN_DATE).to_numpy(dtype=np.int64)


def _topological_rank(n: int, before: np.ndarray, after: np.ndarray, key: np.ndarray) -> np.ndarray:
    """Global position of each node in a Kahn topological order keyed by ``(key, node)``.

    Edges never cross components, so the order restricted to a component is that
    component's own (key-tie-broken) topological order. When only cycles remain, the
    remaining node with the smallest key is released.
    """
    indeg = np.bincount(after, minlength=n).astype(np.int64)
    perm = np.argsort(before, kind="stable")
    succ = after[perm]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(before, minlength=n), out=indptr[1:])

    heap = [(int(key[i]), int(i)) for i in np.flatnonzero(indeg == 0)]
    heapq.heapify(heap)
    by_key = np.lexsort((np.arange(n), key))
    done = np.zeros(n, dtype=bool)
    rank = np.empty(n, dtype=np.int64)
    ptr = 0
    n_forced = 0
    for r in range(n):
        while heap and done[heap[0][1]]:
            heapq.heappop(heap)
        if heap:
            i = heapq.heappop(heap)[1]
        else:  # only cycles left: release the earliest remaining node
            while done[by_key[ptr]]:
                ptr += 1
            i = int(by_key[ptr])
            n_forced += 1
        done[i] = True
        rank[i] = r
        for j in succ[indptr[i] : indptr[i + 1]]:
            indeg[j] -= 1
            if indeg[j] == 0 and not done[j]:
                heapq.heappush(heap, (int(key[j]), int(j)))
    if n_forced:
        logger.warning("Broke %d sequel/prequel cycle(s) by start date", n_forced)
    return rank
