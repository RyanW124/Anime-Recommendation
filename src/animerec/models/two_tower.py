"""Two-tower candidate generator with an inductive, content-backed user tower.

Item tower
    ID embedding (zeroed for cold items, and for a random ``id_dropout`` fraction
    of items per training step, as in DropoutNet) + mean EmbeddingBags over
    genres and studios + one embedding per categorical field + standardized
    numeric features + a projection of the synopsis text embedding -> MLP ->
    ``dim``, L2-normalized. Cold items therefore get content-only vectors.

User tower (no user-ID table)
    Every history entry is the (shared) item-tower output of its item plus a
    status embedding and a score embedding -> residual MLP -> masked mean over
    the most recent ``max_history`` entries -> residual MLP -> ``dim``,
    L2-normalized. Any list, including one fetched live for a user who was never
    in training, can be encoded.

Training
    Per step, each user in the batch has a random ``target_frac`` of their
    positives (``grade >= 1``) held out as targets; the remaining entries (all
    statuses) are the history. Logits are ``u . v / temperature`` over the whole
    catalogue. Every item on the user's list (history and all targets) is
    masked out of the negatives, and each target contributes
    ``softplus(logsumexp(negatives) - s_target)``. Target weights are
    normalized per user so heavy users do not dominate (optionally weighted by
    grade). AdamW, early stopping on validation recall@``val_k``.

History arrays are assumed to be in chronological order (oldest first); the
user tower keeps the last ``max_history`` entries.
"""

from __future__ import annotations

import copy
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from animerec.data.schema import (
    N_SCORE_EMB,
    N_STATUS_EMB,
    grade,
    score_emb_index,
    shrunk_user_mean,
    status_emb_index,
)
from animerec.models.base import TrainData, UserHistory

if TYPE_CHECKING:  # written by the data owner; only the attribute interface is used here
    from animerec.data.features import ItemFeatures

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
MODEL_FILE = "model.pt"
CONFIG_FILE = "config.json"

#: Defaults mirror ``[two_tower]`` in configs/default.toml; the extra keys below the
#: blank line are optional knobs that the default config does not need to set.
DEFAULTS: dict[str, Any] = {
    "dim": 128,
    "id_dim": 64,
    "text_dim": 384,
    "id_dropout": 0.5,
    "temperature": 0.05,
    "epochs": 10,
    "batch_users": 512,
    "lr": 0.001,
    "weight_decay": 1e-6,
    "max_history": 300,
    "target_frac": 0.2,
    "cold_min_interactions": 20,
    "device": "auto",
    "seed": 42,
    "feat_dim": None,  # genre/studio/text width; None -> id_dim
    "cat_dim": None,  # per categorical field; None -> max(4, feat_dim // 2)
    "hidden": None,  # MLP hidden width; None -> 2 * dim
    "dropout": 0.0,  # MLP dropout
    "max_targets": 64,  # cap on targets per user per step
    "grade_weighted": False,  # weight each target by its grade (1..3)
    "grad_clip": 5.0,  # 0 disables
    "patience": 2,  # early-stopping patience in epochs
    "val_k": 100,
    "val_max_users": 5000,  # deterministic subsample of the validation users
    "score_batch": 1024,  # users per scoring batch
    "stats_mode": "raw",  # interaction-stat inputs: raw | masked (hidden whenever the ID is) | none
}

#: Numeric item features derived from train interactions. A cold item always has the
#: "no interactions" values for these, so ``stats_mode = "masked"`` hides them together
#: with the ID embedding (DropoutNet over every interaction-derived input).
STAT_FIELDS = frozenset({"log_pop", "mean_score", "completion_rate", "drop_rate", "recent_pop"})
STATS_MODES = ("raw", "masked", "none")

# Finite fill for masked logits: an all-masked row then gives zero loss and zero
# gradient instead of NaN (|logits| <= 1 / temperature since vectors are unit-norm).
MASK_VALUE = -1e9


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def resolve_device(device: str | None) -> torch.device:
    """``auto`` -> CUDA when available, else CPU. A CUDA request without CUDA falls back to CPU."""
    name = (device or "auto").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        log.warning("device %r requested but CUDA is not available; using CPU", device)
        return torch.device("cpu")
    return torch.device(name)


def _merge_cfg(cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Accept either the ``[two_tower]`` section or a full config containing it."""
    cfg = dict(cfg or {})
    if isinstance(cfg.get("two_tower"), Mapping):
        cfg = dict(cfg["two_tower"])
    out = dict(DEFAULTS)
    out.update(cfg)
    return out


def _mlp(in_dim: int, hidden: int, out_dim: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.GELU()]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*layers)


def _vocab_size(arr: np.ndarray, vocab: Mapping[str, Sequence[str]], keys: Sequence[str]) -> int:
    """Embedding table size: enough rows for every index present and every vocab entry."""
    n = int(arr.max()) + 1 if arr.size else 1
    for key in keys:
        if key in vocab:
            n = max(n, len(vocab[key]))
    return max(n, 1)


def multi_positive_softmax_loss(
    logits: torch.Tensor, neg_mask: torch.Tensor, tgt_row: torch.Tensor, tgt_col: torch.Tensor, tgt_weight: torch.Tensor
) -> torch.Tensor:
    """Full-softmax loss with several positives per row.

    Args:
        logits: [B, n_items] user-item logits.
        neg_mask: [B, n_items] bool, True for items that must not act as negatives
            (the user's history and *all* of the user's targets).
        tgt_row, tgt_col: [T] row and item index of every target.
        tgt_weight: [T] non-negative weights (normalized per row by the caller).

    Each target contributes ``softplus(logsumexp(unmasked logits of its row) - s_target)``,
    i.e. a softmax over {target} + negatives that ignores the other targets.
    Masked positions receive exactly zero gradient through the negative term.
    """
    neg_logits = logits.masked_fill(neg_mask, MASK_VALUE)
    lse = torch.logsumexp(neg_logits, dim=1)
    s_t = logits[tgt_row, tgt_col]
    per_target = F.softplus(lse[tgt_row] - s_t)
    return (per_target * tgt_weight).sum() / tgt_weight.sum().clamp_min(1e-12)


def _pad_entries(
    row: np.ndarray, item: np.ndarray, status_idx: np.ndarray, score_idx: np.ndarray, n_rows: int, max_history: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack entries grouped by ``row`` (non-decreasing, chronological within a row) into padded
    [n_rows, L] arrays holding the last ``max_history`` entries of each row."""
    counts = np.bincount(row, minlength=n_rows)
    start = np.cumsum(counts) - counts
    pos = np.arange(len(row)) - start[row]
    drop = np.maximum(counts - max_history, 0)
    keep = pos >= drop[row]
    col = (pos - drop[row])[keep]
    r = row[keep]
    width = max(1, int(min(max_history, counts.max() if n_rows and len(row) else 0)))
    items = np.zeros((n_rows, width), dtype=np.int64)
    status = np.zeros((n_rows, width), dtype=np.int64)
    score = np.zeros((n_rows, width), dtype=np.int64)
    mask = np.zeros((n_rows, width), dtype=bool)
    items[r, col] = item[keep]
    status[r, col] = status_idx[keep]
    score[r, col] = score_idx[keep]
    mask[r, col] = True
    return items, status, score, mask


@dataclass
class HistoryBatch:
    """Padded user-tower input on a device."""

    items: torch.Tensor  # [B, L] int64 item_idx
    status: torch.Tensor  # [B, L] int64 status embedding index (0 = padding)
    score: torch.Tensor  # [B, L] int64 score embedding index (0 = padding)
    mask: torch.Tensor  # [B, L] bool

    @classmethod
    def from_numpy(cls, arrays: tuple[np.ndarray, ...], device: torch.device) -> HistoryBatch:
        items, status, score, mask = (torch.from_numpy(a).to(device) for a in arrays)
        return cls(items, status, score, mask)


# ---------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------
@dataclass
class ItemArch:
    """Input shapes the item tower was built for (saved with the weights)."""

    n_items: int
    genre_vocab: int
    studio_vocab: int
    cat_fields: list[str]
    cat_vocab: list[int]
    n_numeric: int
    text_dim: int

    @classmethod
    def from_features(cls, features: ItemFeatures) -> ItemArch:
        vocab = getattr(features, "vocab", {}) or {}
        fields = sorted(features.cat)
        text = np.asarray(features.text) if features.text is not None else np.zeros((features.n_items, 0))
        return cls(
            n_items=int(features.n_items),
            genre_vocab=_vocab_size(np.asarray(features.genre_idx), vocab, ("genres", "genre")),
            studio_vocab=_vocab_size(np.asarray(features.studio_idx), vocab, ("studios", "studio")),
            cat_fields=fields,
            cat_vocab=[_vocab_size(np.asarray(features.cat[f]), vocab, (f,)) for f in fields],
            n_numeric=int(np.asarray(features.numeric).reshape(features.n_items, -1).shape[1]),
            text_dim=int(text.reshape(features.n_items, -1).shape[1]),
        )


class ItemTower(nn.Module):
    """Content + ID item encoder over the whole catalogue (features live in non-persistent buffers)."""

    def __init__(
        self, arch: ItemArch, dim: int, id_dim: int, feat_dim: int, cat_dim: int, hidden: int, dropout: float
    ) -> None:
        super().__init__()
        self.arch = arch
        self.id_emb = nn.Embedding(arch.n_items, id_dim)
        self.genre_bag = nn.EmbeddingBag(arch.genre_vocab, feat_dim, mode="mean", padding_idx=0)
        self.studio_bag = nn.EmbeddingBag(arch.studio_vocab, feat_dim, mode="mean", padding_idx=0)
        self.cat_embs = nn.ModuleList(nn.Embedding(v, cat_dim) for v in arch.cat_vocab)
        self.text_proj = nn.Linear(arch.text_dim, feat_dim) if arch.text_dim > 0 else None
        in_dim = (
            id_dim
            + 2 * feat_dim
            + len(arch.cat_fields) * cat_dim
            + arch.n_numeric
            + (feat_dim if self.text_proj is not None else 0)
        )
        self.mlp = _mlp(in_dim, hidden, dim, dropout)
        for emb in (self.id_emb, self.genre_bag, self.studio_bag, *self.cat_embs):
            nn.init.normal_(emb.weight, std=0.1)
        with torch.no_grad():
            self.genre_bag.weight[0].zero_()
            self.studio_bag.weight[0].zero_()
        # True where the item's ID embedding is used (warm items); saved with the weights.
        self.register_buffer("id_active", torch.zeros(arch.n_items, dtype=torch.bool))
        self.stats_mode = "raw"
        self._has_stats = False

    def set_features(self, features: ItemFeatures) -> None:
        """Load the catalogue's feature arrays as (non-persistent) device buffers."""
        arch = self.arch
        if int(features.n_items) != arch.n_items:
            raise ValueError(f"features have {features.n_items} items, model expects {arch.n_items}")
        if sorted(features.cat) != arch.cat_fields:
            raise ValueError(f"categorical fields {sorted(features.cat)} != model's {arch.cat_fields}")

        def idx(a: np.ndarray, size: int, name: str) -> torch.Tensor:
            a = np.asarray(a, dtype=np.int64)
            if a.ndim == 2 and a.shape[1] == 0:
                a = np.zeros((a.shape[0], 1), dtype=np.int64)
            bad = (a < 0) | (a >= size)
            if bad.any():
                log.warning("%s: %d indices outside the trained vocab (%d) mapped to 0", name, bad.sum(), size)
                a = np.where(bad, 0, a)
            return torch.from_numpy(a)

        n = arch.n_items
        cat = (
            np.stack([np.asarray(features.cat[f], dtype=np.int64) for f in arch.cat_fields], axis=1)
            if arch.cat_fields
            else np.zeros((n, 0), dtype=np.int64)
        )
        cat_t = (
            torch.stack([idx(cat[:, j], v, arch.cat_fields[j]) for j, v in enumerate(arch.cat_vocab)], 1)
            if arch.cat_fields
            else torch.zeros((n, 0), dtype=torch.int64)
        )
        numeric = np.nan_to_num(np.asarray(features.numeric, dtype=np.float32).reshape(n, -1))
        if numeric.shape[1] != arch.n_numeric:
            raise ValueError(f"numeric features have {numeric.shape[1]} columns, model expects {arch.n_numeric}")
        text = (
            np.nan_to_num(np.asarray(features.text, dtype=np.float32).reshape(n, -1))
            if arch.text_dim
            else np.zeros((n, 0), dtype=np.float32)
        )
        if text.shape[1] != arch.text_dim:
            raise ValueError(f"text features have {text.shape[1]} dims, model expects {arch.text_dim}")
        device = self.id_emb.weight.device
        names = list(getattr(features, "numeric_names", None) or [])
        stat_col = (
            np.array([n in STAT_FIELDS for n in names], dtype=bool)
            if len(names) == arch.n_numeric
            else np.zeros(arch.n_numeric, dtype=bool)
        )
        self.register_buffer("stat_col", torch.from_numpy(stat_col).to(device), persistent=False)
        self._has_stats = bool(stat_col.any())
        for name, t in (
            ("genre_idx", idx(features.genre_idx, arch.genre_vocab, "genres")),
            ("studio_idx", idx(features.studio_idx, arch.studio_vocab, "studios")),
            ("cat_idx", cat_t),
            ("numeric", torch.from_numpy(numeric)),
            ("text", torch.from_numpy(text)),
        ):
            self.register_buffer(name, t.to(device), persistent=False)

    def forward(self, id_keep: torch.Tensor | None = None) -> torch.Tensor:
        """L2-normalized vectors for every item. ``id_keep`` ([n_items] bool) further zeros IDs."""
        keep = self.id_active if id_keep is None else (self.id_active & id_keep)
        parts = [
            self.id_emb.weight * keep.unsqueeze(1).to(self.id_emb.weight.dtype),
            self.genre_bag(self.genre_idx),
            self.studio_bag(self.studio_idx),
        ]
        parts += [emb(self.cat_idx[:, j]) for j, emb in enumerate(self.cat_embs)]
        numeric = self.numeric
        if self.stats_mode != "raw" and self._has_stats:
            # standardized 0 = the column mean, i.e. "unknown"
            hide = torch.ones_like(keep) if self.stats_mode == "none" else ~keep
            numeric = numeric.masked_fill(hide.unsqueeze(1) & self.stat_col.unsqueeze(0), 0.0)
        parts.append(numeric)
        if self.text_proj is not None:
            parts.append(self.text_proj(self.text))
        return F.normalize(self.mlp(torch.cat(parts, dim=1)), dim=-1)


class TwoTower(nn.Module):
    """Item tower plus an inductive user tower that pools item-tower outputs."""

    def __init__(
        self, arch: ItemArch, dim: int, id_dim: int, feat_dim: int, cat_dim: int, hidden: int, dropout: float
    ) -> None:
        super().__init__()
        self.item_tower = ItemTower(arch, dim, id_dim, feat_dim, cat_dim, hidden, dropout)
        self.status_emb = nn.Embedding(N_STATUS_EMB, dim, padding_idx=0)
        self.score_emb = nn.Embedding(N_SCORE_EMB, dim, padding_idx=0)
        nn.init.normal_(self.status_emb.weight, std=0.1)
        nn.init.normal_(self.score_emb.weight, std=0.1)
        with torch.no_grad():
            self.status_emb.weight[0].zero_()
            self.score_emb.weight[0].zero_()
        self.entry_mlp = _mlp(dim, hidden, dim, dropout)
        self.user_mlp = _mlp(dim, hidden, dim, dropout)

    def item_vectors(self, id_keep: torch.Tensor | None = None) -> torch.Tensor:
        return self.item_tower(id_keep)

    def user_vectors(self, item_vecs: torch.Tensor, hist: HistoryBatch) -> torch.Tensor:
        """[B, dim] L2-normalized user vectors from padded histories and the current item vectors."""
        x = item_vecs[hist.items] + self.status_emb(hist.status) + self.score_emb(hist.score)
        h = x + self.entry_mlp(x)
        m = hist.mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
        return F.normalize(pooled + self.user_mlp(pooled), dim=-1)


# ---------------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------------
@dataclass
class _TrainArrays:
    """Train interactions grouped by user (CSR layout), chronological within a user."""

    offsets: np.ndarray  # [U+1] int64
    item: np.ndarray  # [N] int64
    status_idx: np.ndarray  # [N] int64 embedding index
    score_idx: np.ndarray  # [N] int64 embedding index
    grade: np.ndarray  # [N] int8
    users: np.ndarray  # compact ids of users with >= 1 positive and >= 2 entries

    @property
    def counts(self) -> np.ndarray:
        return np.diff(self.offsets)


def _global_mean(data: TrainData) -> float:
    gm = (data.meta or {}).get("global_mean")
    if gm is not None:
        return float(gm)
    s = data.interactions["score"].to_numpy()
    s = s[s > 0]
    return float(s.mean()) if s.size else 7.0


def _prepare_train(interactions: pd.DataFrame, n_items: int, global_mean: float) -> _TrainArrays:
    user = interactions["user_key"].to_numpy(np.int64)
    item = interactions["item_idx"].to_numpy(np.int64)
    status = interactions["status"].to_numpy(np.int8)
    score = interactions["score"].to_numpy(np.int8)
    if "updated_at" in interactions:
        ts = (
            pd.to_datetime(interactions["updated_at"], utc=True)
            .dt.tz_convert(None)
            .to_numpy(dtype="datetime64[ns]")
            .view(np.int64)
        )  # NaT -> int64 min (oldest)
    else:
        ts = np.zeros(len(user), dtype=np.int64)
    valid = (item >= 0) & (item < n_items)
    if not valid.all():
        log.warning("dropping %d train rows with item_idx outside [0, %d)", (~valid).sum(), n_items)
        user, item, status, score, ts = user[valid], item[valid], status[valid], score[valid], ts[valid]
    order = np.lexsort((ts, user))
    user, item, status, score = user[order], item[order], status[order], score[order]
    _, uinv = np.unique(user, return_inverse=True)
    counts = np.bincount(uinv)
    scored = score > 0
    sums = np.bincount(uinv, weights=np.where(scored, score, 0).astype(np.float64))
    n_scored = np.bincount(uinv, weights=scored.astype(np.float64))
    umean = shrunk_user_mean(sums, n_scored, global_mean).astype(np.float32)
    g = grade(score, status, umean[uinv])
    n_pos = np.bincount(uinv, weights=(g >= 1).astype(np.float64))
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    users = np.flatnonzero((n_pos >= 1) & (counts >= 2))
    return _TrainArrays(offsets, item, status_emb_index(status), score_emb_index(score), g, users)


@dataclass
class _Batch:
    hist: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    tgt_row: np.ndarray
    tgt_item: np.ndarray
    tgt_weight: np.ndarray
    all_row: np.ndarray
    all_item: np.ndarray


def _sample_batch(
    arr: _TrainArrays,
    users: np.ndarray,
    rng: np.random.Generator,
    target_frac: float,
    max_targets: int,
    max_history: int,
    grade_weighted: bool,
) -> _Batch:
    """Split each user's list into random positive targets and the remaining history (vectorized)."""
    n_rows = len(users)
    lens = arr.counts[users]
    starts = arr.offsets[users]
    row = np.repeat(np.arange(n_rows), lens)
    first = np.cumsum(lens) - lens
    idx = np.arange(int(lens.sum())) - first[row] + starts[row]
    g = arr.grade[idx]
    pos = g >= 1
    n_pos = np.bincount(row, weights=pos, minlength=n_rows).astype(np.int64)
    n_t = np.maximum(np.rint(target_frac * n_pos).astype(np.int64), 1)
    n_t = np.minimum.reduce([n_t, n_pos, lens - 1, np.full(n_rows, max(1, max_targets))])
    key = rng.random(len(idx))
    key[~pos] = 2.0  # non-positives sort last: never targets
    order = np.lexsort((key, row))  # row stays grouped (it is non-decreasing)
    rank = np.empty(len(idx), dtype=np.int64)
    rank[order] = np.arange(len(idx)) - first[row[order]]
    is_t = rank < n_t[row]

    h = ~is_t
    hist = _pad_entries(row[h], arr.item[idx[h]], arr.status_idx[idx[h]], arr.score_idx[idx[h]], n_rows, max_history)
    t_row = row[is_t]
    w = g[is_t].astype(np.float32) if grade_weighted else np.ones(len(t_row), dtype=np.float32)
    w = w / np.bincount(t_row, weights=w, minlength=n_rows).astype(np.float32)[t_row]
    return _Batch(hist, t_row, arr.item[idx[is_t]], w, row, arr.item[idx])


# ---------------------------------------------------------------------------
# Recommender
# ---------------------------------------------------------------------------
class TwoTowerRecommender:
    """``base.Recommender`` wrapper: training loop, batched scoring, persistence."""

    name = "two_tower"

    def __init__(
        self, cfg: Mapping[str, Any], features: ItemFeatures, device: str = "auto", *, arch: ItemArch | None = None
    ) -> None:
        self.cfg = _merge_cfg(cfg)
        self.device = resolve_device(device if device != "auto" else self.cfg.get("device", "auto"))
        self.features = features
        self.arch = arch or ItemArch.from_features(features)
        if self.arch.text_dim != int(self.cfg["text_dim"]):
            log.info(
                "text features have %d dims (config text_dim=%s); using the features' width",
                self.arch.text_dim,
                self.cfg["text_dim"],
            )
        c = self.cfg
        dim, id_dim = int(c["dim"]), int(c["id_dim"])
        feat_dim = int(c["feat_dim"] or id_dim)
        cat_dim = int(c["cat_dim"] or max(4, feat_dim // 2))
        hidden = int(c["hidden"] or 2 * dim)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(c["seed"]))
            self.model = TwoTower(self.arch, dim, id_dim, feat_dim, cat_dim, hidden, float(c["dropout"]))
        if c["stats_mode"] not in STATS_MODES:
            raise ValueError(f"stats_mode must be one of {STATS_MODES}, got {c['stats_mode']!r}")
        self.model.item_tower.stats_mode = str(c["stats_mode"])
        self.model.to(self.device)
        self.model.item_tower.set_features(features)
        self.model.eval()
        self.history_: list[dict[str, float]] = []
        self.best_epoch_: int | None = None
        self._item_cache: torch.Tensor | None = None

    # ------------------------------------------------------------------ fit
    def set_cold_items(self, n_train: np.ndarray) -> None:
        """Use ID embeddings only for items with ``n_train >= cold_min_interactions``."""
        n_train = np.asarray(n_train)
        if len(n_train) != self.arch.n_items:
            raise ValueError("n_train must have one entry per item")
        active = torch.from_numpy(n_train >= int(self.cfg["cold_min_interactions"]))
        self.model.item_tower.id_active.copy_(active.to(self.device))
        self._item_cache = None

    def _item_n_train(self, data: TrainData) -> np.ndarray:
        n_train = np.zeros(self.arch.n_items, dtype=np.int64)
        items = data.items
        if items is not None and "n_train" in items:
            n_train[items["item_idx"].to_numpy(np.int64)] = items["n_train"].to_numpy(np.int64)
        else:
            it = data.interactions["item_idx"].to_numpy(np.int64)
            it = it[(it >= 0) & (it < self.arch.n_items)]
            n_train = np.bincount(it, minlength=self.arch.n_items)
        return n_train

    def _sample_id_keep(self, gen: torch.Generator) -> torch.Tensor | None:
        """DropoutNet: [n_items] bool, False for a random ``id_dropout`` fraction of items."""
        p = float(self.cfg["id_dropout"])
        if p <= 0:
            return None
        return torch.rand(self.arch.n_items, generator=gen, device=self.device) >= p

    def _train_step(self, batch: _Batch, opt: torch.optim.Optimizer, gen: torch.Generator) -> float:
        dev, model = self.device, self.model
        item_vecs = model.item_vectors(self._sample_id_keep(gen))
        users = model.user_vectors(item_vecs, HistoryBatch.from_numpy(batch.hist, dev))
        logits = users @ item_vecs.T / float(self.cfg["temperature"])
        neg_mask = torch.zeros(logits.shape, dtype=torch.bool, device=dev)
        neg_mask[torch.from_numpy(batch.all_row).to(dev), torch.from_numpy(batch.all_item).to(dev)] = True
        loss = multi_positive_softmax_loss(
            logits,
            neg_mask,
            torch.from_numpy(batch.tgt_row).to(dev),
            torch.from_numpy(batch.tgt_item).to(dev),
            torch.from_numpy(batch.tgt_weight).to(dev),
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if float(self.cfg["grad_clip"]) > 0:
            nn.utils.clip_grad_norm_(model.parameters(), float(self.cfg["grad_clip"]))
        opt.step()
        return float(loss.detach())

    def fit(
        self, data: TrainData, val_histories: list[UserHistory] | None = None, val_targets: pd.DataFrame | None = None
    ) -> TwoTowerRecommender:
        c = self.cfg
        if data.n_items != self.arch.n_items:
            raise ValueError(f"TrainData has {data.n_items} items, features have {self.arch.n_items}")
        self.set_cold_items(self._item_n_train(data))
        arr = _prepare_train(data.interactions, self.arch.n_items, _global_mean(data))
        if len(arr.users) == 0:
            raise ValueError("no train user has a positive entry and at least two list entries")
        log.info(
            "two-tower: %d train users, %d rows, %d items (%d warm), device=%s",
            len(arr.users),
            len(arr.item),
            self.arch.n_items,
            int(self.model.item_tower.id_active.sum()),
            self.device,
        )

        val = self._prepare_val(data, val_histories, val_targets)
        seed = int(c["seed"])
        rng = np.random.default_rng(seed)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=float(c["lr"]), weight_decay=float(c["weight_decay"]))
        bs, patience = int(c["batch_users"]), int(c["patience"])
        best, best_state, bad = -np.inf, None, 0
        self.history_, self.best_epoch_ = [], None

        for epoch in range(int(c["epochs"])):
            t0 = time.perf_counter()
            self.model.train()
            perm = rng.permutation(arr.users)
            losses = [
                self._train_step(
                    _sample_batch(
                        arr,
                        perm[i : i + bs],
                        rng,
                        float(c["target_frac"]),
                        int(c["max_targets"]),
                        int(c["max_history"]),
                        bool(c["grade_weighted"]),
                    ),
                    opt,
                    gen,
                )
                for i in range(0, len(perm), bs)
            ]
            self.model.eval()
            self._item_cache = None
            rec = {"epoch": epoch + 1, "loss": float(np.mean(losses)), "seconds": 0.0}
            if val is not None:
                rec[f"val_recall@{int(c['val_k'])}"] = metric = self._val_recall(*val)
                if metric > best:
                    best, bad, self.best_epoch_ = metric, 0, epoch + 1
                    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
                else:
                    bad += 1
            rec["seconds"] = time.perf_counter() - t0
            self.history_.append(rec)
            log.info(
                "two-tower epoch %d: %s", epoch + 1, ", ".join(f"{k}={v:.4f}" for k, v in rec.items() if k != "epoch")
            )
            if val is not None and bad >= patience:
                log.info(
                    "two-tower: early stopping after epoch %d (best epoch %d, %.4f)", epoch + 1, self.best_epoch_, best
                )
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        self._item_cache = None
        return self

    # ------------------------------------------------------------ validation
    def _prepare_val(
        self, data: TrainData, histories: list[UserHistory] | None, targets: pd.DataFrame | None
    ) -> tuple | None:
        if not histories or targets is None or len(targets) == 0:
            return None
        keys = np.array([h.user_key for h in histories], dtype=np.int64)
        tgt_rows = pd.Index(keys).get_indexer(targets["user_key"].to_numpy(np.int64))
        tgt_items = targets["item_idx"].to_numpy(np.int64)
        ok = (tgt_rows >= 0) & (tgt_items >= 0) & (tgt_items < self.arch.n_items)
        tgt_rows, tgt_items = tgt_rows[ok], tgt_items[ok]
        rows = np.unique(tgt_rows)
        if len(rows) == 0:
            log.warning("two-tower: validation targets match no validation history; early stopping disabled")
            return None
        max_users = int(self.cfg["val_max_users"])
        if 0 < max_users < len(rows):
            rows = np.sort(np.random.default_rng(int(self.cfg["seed"])).choice(rows, max_users, replace=False))
        remap = np.full(len(histories), -1, dtype=np.int64)
        remap[rows] = np.arange(len(rows))
        sel = remap[tgt_rows] >= 0
        hists = [histories[i] for i in rows]
        allowed = np.ones(self.arch.n_items, dtype=bool)
        for col in ("aired_before_cutoff", "recommendable"):
            if data.items is not None and col in data.items:
                allowed[data.items["item_idx"].to_numpy(np.int64)] &= data.items[col].to_numpy(bool)
        return hists, remap[tgt_rows[sel]], tgt_items[sel], allowed

    @torch.no_grad()
    def _val_recall(
        self, hists: list[UserHistory], tgt_row: np.ndarray, tgt_item: np.ndarray, allowed: np.ndarray
    ) -> float:
        """Mean recall@k (hits / min(k, |targets|)) with history and disallowed items masked."""
        k = min(int(self.cfg["val_k"]), self.arch.n_items)
        dev, bs = self.device, int(self.cfg["score_batch"])
        item_vecs = self._item_vectors_t()
        disallowed = torch.from_numpy(~allowed).to(dev)
        recalls = []
        for s in range(0, len(hists), bs):
            chunk = hists[s : s + bs]
            scores = self._user_vectors_t(chunk, item_vecs) @ item_vecs.T
            scores.masked_fill_(disallowed, -torch.inf)
            h_row = np.repeat(np.arange(len(chunk)), [len(h) for h in chunk])
            h_item = np.concatenate([h.item_idx for h in chunk]).astype(np.int64)
            okh = (h_item >= 0) & (h_item < self.arch.n_items)
            scores[torch.from_numpy(h_row[okh]).to(dev), torch.from_numpy(h_item[okh]).to(dev)] = -torch.inf
            in_chunk = (tgt_row >= s) & (tgt_row < s + len(chunk))
            rel = torch.zeros(scores.shape, dtype=torch.bool, device=dev)
            rel[torch.from_numpy(tgt_row[in_chunk] - s).to(dev), torch.from_numpy(tgt_item[in_chunk]).to(dev)] = True
            top = torch.topk(scores, k, dim=1).indices
            hits = rel.gather(1, top).sum(1).float()
            n_rel = rel.sum(1).float().clamp(max=k)
            recalls.append((hits / n_rel.clamp_min(1.0))[n_rel > 0].cpu())
        return float(torch.cat(recalls).mean()) if recalls else 0.0

    # --------------------------------------------------------------- scoring
    def _history_batch(self, histories: Sequence[UserHistory]) -> HistoryBatch:
        n = len(histories)
        lens = np.array([len(h) for h in histories], dtype=np.int64)
        if lens.sum() == 0:
            empty = np.zeros((n, 1), dtype=np.int64)
            return HistoryBatch.from_numpy((empty, empty, empty, np.zeros((n, 1), dtype=bool)), self.device)
        row = np.repeat(np.arange(n), lens)
        item = np.concatenate([h.item_idx for h in histories]).astype(np.int64)
        status = np.concatenate([h.status for h in histories])
        score = np.concatenate([h.score for h in histories])
        ok = (item >= 0) & (item < self.arch.n_items)
        arrays = _pad_entries(
            row[ok], item[ok], status_emb_index(status[ok]), score_emb_index(score[ok]), n, int(self.cfg["max_history"])
        )
        return HistoryBatch.from_numpy(arrays, self.device)

    @torch.no_grad()
    def _item_vectors_t(self) -> torch.Tensor:
        if self._item_cache is None:
            self.model.eval()
            self._item_cache = self.model.item_vectors()
        return self._item_cache

    @torch.no_grad()
    def _user_vectors_t(self, histories: Sequence[UserHistory], item_vecs: torch.Tensor | None = None) -> torch.Tensor:
        item_vecs = self._item_vectors_t() if item_vecs is None else item_vecs
        self.model.eval()
        return self.model.user_vectors(item_vecs, self._history_batch(histories))

    def item_vectors(self) -> np.ndarray:
        """[n_items, dim] float32, L2-normalized; cold items are content-only."""
        return self._item_vectors_t().cpu().numpy().astype(np.float32, copy=False)

    def user_vectors(self, histories: Sequence[UserHistory]) -> np.ndarray:
        """[len(histories), dim] float32, L2-normalized."""
        bs = int(self.cfg["score_batch"])
        out = np.empty((len(histories), int(self.cfg["dim"])), dtype=np.float32)
        for s in range(0, len(histories), bs):
            out[s : s + bs] = self._user_vectors_t(histories[s : s + bs]).cpu().numpy()
        return out

    def score(self, histories: list[UserHistory]) -> np.ndarray:
        """[len(histories), n_items] float32 cosine scores. History items are NOT masked (callers do it)."""
        item_vecs = self._item_vectors_t()
        bs = int(self.cfg["score_batch"])
        out = np.empty((len(histories), self.arch.n_items), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(histories), bs):
                u = self._user_vectors_t(histories[s : s + bs], item_vecs)
                out[s : s + bs] = (u @ item_vecs.T).cpu().numpy()
        return out

    # ----------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        """Write ``path/model.pt`` (state dict) and ``path/config.json`` (cfg, input shapes, training log)."""
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
        torch.save(state, out / MODEL_FILE)
        meta = {
            "format_version": FORMAT_VERSION,
            "name": self.name,
            "cfg": self.cfg,
            "arch": asdict(self.arch),
            "history": self.history_,
            "best_epoch": self.best_epoch_,
        }
        (out / CONFIG_FILE).write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, features: ItemFeatures, device: str = "auto") -> TwoTowerRecommender:
        src = Path(path)
        meta = json.loads((src / CONFIG_FILE).read_text(encoding="utf-8"))
        if meta.get("format_version", 1) > FORMAT_VERSION:
            raise ValueError(f"{src} was written by a newer two-tower format ({meta['format_version']})")
        obj = cls(meta["cfg"], features, device=device, arch=ItemArch(**meta["arch"]))
        state = torch.load(src / MODEL_FILE, map_location=obj.device, weights_only=True)
        obj.model.load_state_dict(state)
        obj.model.eval()
        obj.history_ = meta.get("history", [])
        obj.best_epoch_ = meta.get("best_epoch")
        obj._item_cache = None
        return obj
