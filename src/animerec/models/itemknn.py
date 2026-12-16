"""Item-kNN: shrunk cosine similarity between items on the binary interaction matrix.

    sim(i, j) = |U_i ∩ U_j| / (sqrt(|U_i|) * sqrt(|U_j|) + shrink)

For every item ``j`` only its ``neighbours`` most similar items are kept, giving a
sparse ``S`` with ``S[i, j] = sim(i, j)``; a user's scores are ``x_u @ S``. Items with
no train interactions cannot be scored and get ``-inf``.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from animerec.models.base import TrainData, UserHistory
from animerec.models.ease import binary_train_matrix, gram_blocks, histories_matrix, topk_per_row

log = logging.getLogger(__name__)


class ItemKNN:
    """Cosine item-item kNN (implements ``base.Recommender``)."""

    name = "itemknn"

    def __init__(self, neighbours: int = 200, shrink: float = 10.0) -> None:
        self.neighbours = int(neighbours)
        self.shrink = float(shrink)
        self.S: sp.csr_matrix | None = None  # [n_items, n_items]; column j holds j's neighbours
        self.scorable: np.ndarray | None = None  # bool [n_items]
        self.n_items: int = 0

    def fit(self, data: TrainData) -> ItemKNN:
        t0 = time.perf_counter()
        n = int(data.n_items)
        X = binary_train_matrix(data.interactions, n)
        counts = np.asarray(X.sum(axis=0)).ravel()
        item_ids = np.flatnonzero(counts > 0)
        m = len(item_ids)
        if m == 0:
            raise ValueError("ItemKNN: no items with interactions")
        Xs = X[:, item_ids]
        norms = np.sqrt(counts[item_ids]).astype(np.float32)
        k = min(self.neighbours, m - 1) if m > 1 else 1
        log.info(
            "ItemKNN fit: %d users, %d nnz, %d items, neighbours=%d, shrink=%.1f", X.shape[0], X.nnz, m, k, self.shrink
        )

        rows_l, cols_l, vals_l = [], [], []
        for start, stop, block in gram_blocks(Xs):
            # block[:, c] = co-counts of every item with item (start + c); work transposed so each
            # row is one target item and its candidate neighbours.
            sim = np.ascontiguousarray(block.T)
            sim /= norms[start:stop, None] * norms[None, :] + np.float32(self.shrink)
            sim[np.arange(stop - start), np.arange(start, stop)] = 0.0
            r, c, v = topk_per_row(sim, k, by_abs=False)
            cols_l.append(item_ids[r + start])  # target item j
            rows_l.append(item_ids[c])  # neighbour item i
            vals_l.append(v.astype(np.float32))
        self.S = sp.csr_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(n, n), dtype=np.float32
        )
        self.scorable = counts > 0
        self.n_items = n
        log.info("ItemKNN fit done in %.1fs: S has %d nnz", time.perf_counter() - t0, self.S.nnz)
        return self

    def _check_fitted(self) -> None:
        if self.S is None or self.scorable is None:
            raise RuntimeError("ItemKNN is not fitted")

    def score(self, histories: list[UserHistory]) -> np.ndarray:
        """``[len(histories), n_items]`` float32 scores; items unseen in training are ``-inf``."""
        self._check_fitted()
        Xh = histories_matrix(histories, self.n_items)
        S = (Xh @ self.S).toarray().astype(np.float32, copy=False)
        S[:, ~self.scorable] = -np.inf
        return S

    def save(self, path: str) -> None:
        self._check_fitted()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        params = {"name": self.name, "neighbours": self.neighbours, "shrink": self.shrink, "n_items": self.n_items}
        with open(p, "wb") as f:
            np.savez(
                f,
                data=self.S.data,
                indices=self.S.indices,
                indptr=self.S.indptr,
                shape=np.asarray(self.S.shape, dtype=np.int64),
                scorable=self.scorable,
                params=np.asarray(json.dumps(params)),
            )

    @classmethod
    def load(cls, path: str) -> ItemKNN:
        with np.load(path, allow_pickle=False) as z:
            params = json.loads(str(z["params"]))
            model = cls(neighbours=params["neighbours"], shrink=params["shrink"])
            shape = tuple(int(s) for s in z["shape"])
            model.S = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
            model.scorable = z["scorable"].astype(bool)
        model.n_items = int(params["n_items"])
        return model
