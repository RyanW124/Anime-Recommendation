"""Model interfaces shared by every candidate source, the ranker and the evaluator.

Items are always addressed by ``item_idx``: the dense index from the split's
``item_index.parquet`` (0..n_items-1). That index covers the whole catalogue,
warm and cold items alike, so content-based models can score new shows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd


@dataclass
class UserHistory:
    """One user's list as model input. Arrays are aligned and of equal length."""

    item_idx: np.ndarray            # int32, indices into the item index
    status: np.ndarray              # int8, canonical Status codes
    score: np.ndarray               # int8, 0 = unscored, 1..10
    user_key: int = -1              # -1 for live users who are not in the dataset

    def __post_init__(self) -> None:
        self.item_idx = np.asarray(self.item_idx, dtype=np.int32)
        self.status = np.asarray(self.status, dtype=np.int8)
        self.score = np.asarray(self.score, dtype=np.int8)
        if not (len(self.item_idx) == len(self.status) == len(self.score)):
            raise ValueError("UserHistory arrays must have equal length")

    def __len__(self) -> int:
        return len(self.item_idx)


@dataclass
class TrainData:
    """Everything a model may learn from. Contains NO data from after the cutoff."""

    interactions: pd.DataFrame      # user_key, item_idx, status, score, updated_at (train users, pre-cutoff)
    items: pd.DataFrame             # item index table: item_idx, anime_id, n_train, is_warm, aired_before_cutoff, ...
    item_stats: pd.DataFrame        # per-item stats computed from `interactions` only (see splits.py)
    n_items: int
    meta: dict = field(default_factory=dict)


@runtime_checkable
class Recommender(Protocol):
    """A candidate source / scorer.

    ``score`` returns a float32 matrix of shape [len(histories), n_items].
    Items the model cannot score at all (e.g. cold items for EASE) must be -inf.
    Callers, not models, mask out items already in the history.
    """

    name: str

    def fit(self, data: TrainData) -> "Recommender": ...

    def score(self, histories: list[UserHistory]) -> np.ndarray: ...

    def save(self, path: str) -> None: ...

    @classmethod
    def load(cls, path: str) -> "Recommender": ...
