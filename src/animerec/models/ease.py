"""EASE (Steck 2019): closed-form linear item-item autoencoder.

    G = X^T X + l2 * I,   P = G^-1,   B = I - P / diag(P)   (i.e. B_ij = -P_ij / P_jj, B_jj = 0)

``X`` is the binary user x item matrix of "consumed" entries (watching, completed,
on-hold; dropped and plan-to-watch are excluded). A user's scores are ``x_u @ B``.

Memory: ``G`` is dense ``n x n`` float32 (2.5 GB at 25k items). It is filled in column
blocks from sparse products (never materialising the full sparse ``X^T X``), inverted
in place (SciPy/LAPACK float32) or on the GPU with torch when allowed, then pruned
column by column to the ``topk_prune`` largest-magnitude weights and stored sparse.
Only warm items (``items.is_warm``), at most ``max_items`` of them by train
popularity, are modelled; every other item scores ``-inf``.

This module also holds the sparse helpers shared with :mod:`animerec.models.itemknn`.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from animerec.data.schema import Status
from animerec.models.base import TrainData, UserHistory

log = logging.getLogger(__name__)

# Statuses that count as a "consumed" interaction in the binary X used by EASE / item-kNN.
CONSUMED_STATUSES: tuple[int, ...] = (int(Status.WATCHING), int(Status.COMPLETED), int(Status.ON_HOLD))

# Budget (bytes) for one dense Gram block; bounds peak memory of block products.
_GRAM_BLOCK_BYTES = 256 * 1024**2


# ---------------------------------------------------------------------------
# Shared sparse helpers
# ---------------------------------------------------------------------------
def binary_train_matrix(
    interactions: pd.DataFrame, n_items: int, statuses: Sequence[int] = CONSUMED_STATUSES
) -> sp.csr_matrix:
    """Binary float32 CSR ``[n_users, n_items]`` from train interactions.

    Rows are a dense re-index of the users that have at least one kept entry (user
    identity does not matter for item-item models). Duplicate (user, item) rows count once.
    """
    status = interactions["status"].to_numpy()
    keep = np.isin(status, np.asarray(statuses, dtype=status.dtype))
    users = interactions["user_key"].to_numpy()[keep]
    items = interactions["item_idx"].to_numpy()[keep].astype(np.int64, copy=False)
    if len(items) and (items.min() < 0 or items.max() >= n_items):
        raise ValueError("item_idx out of range [0, n_items)")
    _, rows = np.unique(users, return_inverse=True)
    n_users = int(rows.max()) + 1 if len(rows) else 0
    X = sp.csr_matrix(
        (np.ones(len(items), dtype=np.float32), (rows.astype(np.int64), items)),
        shape=(n_users, n_items),
        dtype=np.float32,
    )
    X.sum_duplicates()
    X.data[:] = 1.0
    return X


def histories_matrix(
    histories: Sequence[UserHistory], n_items: int, statuses: Sequence[int] = CONSUMED_STATUSES
) -> sp.csr_matrix:
    """Binary float32 CSR ``[len(histories), n_items]`` of the histories' consumed entries.

    Item indices outside ``[0, n_items)`` (e.g. unknown live items) are ignored.
    """
    lens = np.fromiter((len(h) for h in histories), dtype=np.int64, count=len(histories))
    if lens.sum() == 0:
        return sp.csr_matrix((len(histories), n_items), dtype=np.float32)
    rows = np.repeat(np.arange(len(histories), dtype=np.int64), lens)
    items = np.concatenate([h.item_idx for h in histories]).astype(np.int64)
    status = np.concatenate([h.status for h in histories])
    keep = np.isin(status, np.asarray(statuses, dtype=status.dtype)) & (items >= 0) & (items < n_items)
    X = sp.csr_matrix(
        (np.ones(int(keep.sum()), dtype=np.float32), (rows[keep], items[keep])),
        shape=(len(histories), n_items),
        dtype=np.float32,
    )
    X.sum_duplicates()
    X.data[:] = 1.0
    return X


def gram_blocks(X: sp.spmatrix, block_bytes: int = _GRAM_BLOCK_BYTES) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield ``(start, stop, (X^T X)[:, start:stop])`` as dense float32 blocks.

    Computes the item-item co-occurrence matrix a column block at a time so that
    neither the full sparse product nor more than one dense block is in memory.
    """
    n = X.shape[1]
    Xt = X.T.tocsr()
    Xc = X.tocsc()
    block = max(1, min(n, block_bytes // max(1, 4 * n)))
    for start in range(0, n, block):
        stop = min(n, start + block)
        prod = Xt @ Xc[:, start:stop].tocsr()
        yield start, stop, prod.toarray().astype(np.float32, copy=False)


def topk_per_row(M: np.ndarray, k: int, by_abs: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(rows, cols, values)`` of the ``k`` largest entries per row of dense ``M``.

    With ``by_abs`` the magnitude decides. Exact zeros are never returned.
    """
    n_rows, n_cols = M.shape
    key = np.abs(M) if by_abs else M
    if k < n_cols:
        cols = np.argpartition(-key, kth=k - 1, axis=1)[:, :k]
    else:
        cols = np.broadcast_to(np.arange(n_cols), (n_rows, n_cols))
    rows = np.broadcast_to(np.arange(n_rows)[:, None], cols.shape)
    vals = M[rows, cols]
    nz = vals != 0
    if not by_abs:
        nz &= vals > 0
    return rows[nz], cols[nz], vals[nz]


def resolve_device(device: str) -> str:
    """Map ``"auto" | "cpu" | "cuda[:n]"`` to a concrete device, falling back to CPU."""
    if device == "cpu":
        return "cpu"
    try:
        import torch

        available = torch.cuda.is_available()
    except ImportError:  # pragma: no cover - torch is a dependency
        available = False
    if device == "auto":
        return "cuda" if available else "cpu"
    if device.startswith("cuda"):
        if available:
            return device
        log.warning("device=%s requested but CUDA is unavailable; using CPU", device)
        return "cpu"
    raise ValueError(f"unknown device {device!r} (expected auto, cpu or cuda)")


# ---------------------------------------------------------------------------
# Inversion backends
# ---------------------------------------------------------------------------
def _inverse_numpy(G: np.ndarray) -> np.ndarray:
    """In-place float32 LAPACK inverse of the SPD matrix ``G`` (``G`` is overwritten)."""
    import scipy.linalg

    return scipy.linalg.inv(G, overwrite_a=True, check_finite=False)


def _inverse_torch(G: np.ndarray, device: str) -> np.ndarray:
    """Float32 inverse via Cholesky in torch on ``device`` (falls back to LU if not PD)."""
    import torch

    with torch.no_grad():
        g = torch.from_numpy(G).to(device)
        L, info = torch.linalg.cholesky_ex(g)
        if int(info) == 0:
            del g
            P = torch.cholesky_inverse(L)
            del L
        else:
            log.warning("Cholesky failed (info=%d); using LU inverse", int(info))
            del L
            P = torch.linalg.inv(g)
            del g
        out = P.cpu().numpy()
        del P
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return out


def invert_gram(G: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Invert the regularised Gram matrix on ``device`` (``G`` may be overwritten)."""
    if device.startswith("cuda"):
        try:
            return _inverse_torch(G, device)
        except RuntimeError as exc:  # includes torch.cuda.OutOfMemoryError
            log.warning("GPU inverse failed (%s); falling back to CPU", exc)
    return _inverse_numpy(G)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class EASE:
    """EASE candidate source / baseline (implements ``base.Recommender``).

    Parameters
    ----------
    l2:
        Ridge penalty added to the diagonal of the Gram matrix.
    topk_prune:
        Neighbours kept per item (column of ``B``) by absolute weight; ``0``/``None`` keeps all.
    max_items:
        At most this many warm items (most popular by train ``n_list``) are modelled.
    device:
        ``"auto"`` (GPU if available), ``"cpu"`` or ``"cuda"``; only affects the inverse.
    """

    name = "ease"

    def __init__(
        self, l2: float = 500.0, topk_prune: int | None = 200, max_items: int | None = 25000, device: str = "auto"
    ) -> None:
        self.l2 = float(l2)
        self.topk_prune = int(topk_prune) if topk_prune else 0
        self.max_items = int(max_items) if max_items else 0
        self.device = device
        self.B: sp.csr_matrix | None = None  # [n_items, n_items], global item_idx space
        self.item_ids: np.ndarray | None = None  # modelled item_idx (sorted)
        self.scorable: np.ndarray | None = None  # bool [n_items]
        self.n_items: int = 0

    # -- training ---------------------------------------------------------
    def _select_items(self, data: TrainData, counts: np.ndarray) -> np.ndarray:
        n = data.n_items
        warm = np.zeros(n, dtype=bool)
        if "is_warm" in data.items.columns:
            idx = data.items["item_idx"].to_numpy()
            warm[idx] = data.items["is_warm"].fillna(False).to_numpy(dtype=bool)
        else:
            warm[:] = True
        warm &= counts > 0
        pop = counts.astype(np.float64)
        if data.item_stats is not None and "n_list" in data.item_stats.columns:
            pop = np.zeros(n)
            pop[data.item_stats["item_idx"].to_numpy()] = data.item_stats["n_list"].to_numpy(dtype=np.float64)
        cand = np.flatnonzero(warm)
        if self.max_items and len(cand) > self.max_items:
            # most popular first; ties by item_idx (stable sort)
            order = np.argsort(-pop[cand], kind="stable")[: self.max_items]
            cand = np.sort(cand[order])
        return cand

    def fit(self, data: TrainData) -> EASE:
        t0 = time.perf_counter()
        n = int(data.n_items)
        X = binary_train_matrix(data.interactions, n)
        counts = np.asarray(X.sum(axis=0)).ravel()
        item_ids = self._select_items(data, counts)
        m = len(item_ids)
        if m == 0:
            raise ValueError("EASE: no warm items with interactions to model")
        device = resolve_device(self.device)
        log.info(
            "EASE fit: %d users, %d nnz, %d/%d items modelled, l2=%.1f, device=%s, dense Gram %.2f GB",
            X.shape[0],
            X.nnz,
            m,
            n,
            self.l2,
            device,
            m * m * 4 / 1e9,
        )

        Xs = X[:, item_ids]
        G = np.empty((m, m), dtype=np.float32)
        for start, stop, block in gram_blocks(Xs):
            G[:, start:stop] = block
        del Xs, X
        G[np.diag_indices(m)] += np.float32(self.l2)
        P = invert_gram(G, device)
        del G
        log.info("EASE inverse done in %.1fs", time.perf_counter() - t0)

        self.B = self._pruned_b(P, item_ids, n)
        self.item_ids = item_ids
        self.scorable = np.zeros(n, dtype=bool)
        self.scorable[item_ids] = True
        self.n_items = n
        log.info("EASE fit done in %.1fs: B has %d nnz", time.perf_counter() - t0, self.B.nnz)
        return self

    def _pruned_b(self, P: np.ndarray, item_ids: np.ndarray, n: int) -> sp.csr_matrix:
        """Build the pruned B (global index) from P, processing columns in blocks.

        Column j of B is ``-P[:, j] / P[j, j]``; P is symmetric so it is read as the
        contiguous row ``P[j, :]``.
        """
        m = P.shape[0]
        diag = np.diag(P).copy()
        k = self.topk_prune if self.topk_prune and self.topk_prune < m else m
        block = max(1, min(m, _GRAM_BLOCK_BYTES // max(1, 4 * m)))
        rows_l, cols_l, vals_l = [], [], []
        for start in range(0, m, block):
            stop = min(m, start + block)
            Bt = -P[start:stop] / diag[start:stop, None]  # rows = target item j, cols = neighbour i
            Bt[np.arange(stop - start), np.arange(start, stop)] = 0.0
            r, c, v = topk_per_row(Bt, k, by_abs=True)
            cols_l.append(item_ids[r + start])  # target item (column of B)
            rows_l.append(item_ids[c])  # neighbour item (row of B)
            vals_l.append(v.astype(np.float32))
        rows = np.concatenate(rows_l)
        cols = np.concatenate(cols_l)
        vals = np.concatenate(vals_l)
        return sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)

    # -- inference ----------------------------------------------------------
    def _check_fitted(self) -> None:
        if self.B is None or self.scorable is None:
            raise RuntimeError("EASE is not fitted")

    def score(self, histories: list[UserHistory]) -> np.ndarray:
        """``[len(histories), n_items]`` float32 scores; unmodelled items are ``-inf``."""
        self._check_fitted()
        Xh = histories_matrix(histories, self.n_items)
        S = (Xh @ self.B).toarray().astype(np.float32, copy=False)
        S[:, ~self.scorable] = -np.inf
        return S

    def item_neighbours(self, item_idx: int, n: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Items whose score item ``item_idx`` raises most (row of B), best first."""
        self._check_fitted()
        row = self.B.getrow(int(item_idx))
        order = np.argsort(-row.data, kind="stable")[:n]
        return row.indices[order].astype(np.int64), row.data[order]

    # -- persistence ----------------------------------------------------------
    def save(self, path: str) -> None:
        self._check_fitted()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        params = {
            "name": self.name,
            "l2": self.l2,
            "topk_prune": self.topk_prune,
            "max_items": self.max_items,
            "device": self.device,
            "n_items": self.n_items,
        }
        with open(p, "wb") as f:
            np.savez(
                f,
                data=self.B.data,
                indices=self.B.indices,
                indptr=self.B.indptr,
                shape=np.asarray(self.B.shape, dtype=np.int64),
                item_ids=self.item_ids,
                params=np.asarray(json.dumps(params)),
            )

    @classmethod
    def load(cls, path: str) -> EASE:
        with np.load(path, allow_pickle=False) as z:
            params = json.loads(str(z["params"]))
            model = cls(
                l2=params["l2"],
                topk_prune=params["topk_prune"],
                max_items=params["max_items"],
                device=params.get("device", "auto"),
            )
            shape = tuple(int(s) for s in z["shape"])
            model.B = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)
            model.item_ids = z["item_ids"].astype(np.int64)
        model.n_items = int(params["n_items"])
        model.scorable = np.zeros(model.n_items, dtype=bool)
        model.scorable[model.item_ids] = True
        return model
