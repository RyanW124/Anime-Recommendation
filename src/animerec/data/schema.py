"""Canonical data contracts shared by every stage.

Every module reads and writes these column names and enums. Raw dumps are
mapped onto them once, in ``animerec.data.ingest``; nothing downstream knows
what the raw dump looked like.
"""
from __future__ import annotations

from enum import IntEnum

import numpy as np


class Status(IntEnum):
    """MAL list status, using MAL's own numeric codes (5 is unused by MAL)."""

    WATCHING = 1
    COMPLETED = 2
    ON_HOLD = 3
    DROPPED = 4
    PLAN_TO_WATCH = 6


# MAL API v2 string statuses -> canonical enum
API_STATUS = {
    "watching": Status.WATCHING,
    "completed": Status.COMPLETED,
    "on_hold": Status.ON_HOLD,
    "dropped": Status.DROPPED,
    "plan_to_watch": Status.PLAN_TO_WATCH,
}

# Dense index used for status embeddings (0 is padding)
STATUS_TO_EMB = {Status.WATCHING: 1, Status.COMPLETED: 2, Status.ON_HOLD: 3,
                 Status.DROPPED: 4, Status.PLAN_TO_WATCH: 5}
N_STATUS_EMB = 6          # padding + 5 statuses
N_SCORE_EMB = 12          # padding(0 is reserved -> use score+1), unscored=1, scores 1..10 -> 2..11


def status_emb_index(status: np.ndarray) -> np.ndarray:
    """Map canonical status codes to embedding indices (unknown -> 0)."""
    out = np.zeros(len(status), dtype=np.int64)
    for code, idx in STATUS_TO_EMB.items():
        out[status == int(code)] = idx
    return out


def score_emb_index(score: np.ndarray) -> np.ndarray:
    """Map scores (0 = unscored, 1..10) to embedding indices 1..11 (0 is padding)."""
    return np.clip(score.astype(np.int64), 0, 10) + 1


# ---------------------------------------------------------------------------
# Canonical table columns (all tables are Parquet under data/processed)
# ---------------------------------------------------------------------------

# interactions.parquet — one row per (user, anime) list entry, after ingest
INTERACTION_COLS = {
    "user_key": "int32",       # dense surrogate key 0..U-1 (never the username)
    "anime_id": "int32",       # MAL anime id
    "status": "int8",          # Status enum value
    "score": "int8",           # 0 = unscored, else 1..10
    "num_watched": "int16",    # episodes watched, -1 if unknown
    "updated_at": "datetime64[us, UTC]",  # last edit time of the entry; null if the dump has none
}

# users.parquet — user_key -> optional username (kept local, used only to re-fetch)
USER_COLS = {"user_key": "int32", "username": "string", "n_entries": "int32"}

# anime.parquet — catalogue from the MAL API sweep (or synthetic generator)
ANIME_COLS = {
    "anime_id": "int32",
    "title": "string",
    "media_type": "string",     # tv, movie, ova, ona, special, music, pv, cm, tv_special, unknown
    "airing_status": "string",  # finished_airing, currently_airing, not_yet_aired
    "num_episodes": "int32",    # 0 if unknown
    "start_date": "string",     # ISO date or partial ('2024', '2024-04'); null if unknown
    "start_year": "int32",      # -1 if unknown
    "start_season": "string",   # winter/spring/summer/fall or null
    "source": "string",
    "rating": "string",         # g, pg, pg_13, r, r+, rx
    "nsfw": "string",           # white, gray, black
    "genres": "list<string>",   # includes themes and demographics, as MAL returns them
    "studios": "list<string>",
    "mean": "float32",          # live MAL mean (serving only; NEVER a training feature)
    "num_list_users": "int32",  # live (serving only)
    "num_scoring_users": "int32",
    "popularity": "int32",
    "average_episode_duration": "int32",  # seconds
    "synopsis": "string",
}

# relations.parquet — typed edges from /anime/{id} related_anime
RELATION_COLS = {"anime_id": "int32", "related_id": "int32", "relation_type": "string"}

# Only these relation types define a franchise (others like 'character' snowball).
FRANCHISE_RELATIONS = frozenset({
    "sequel", "prequel", "parent_story", "side_story", "full_story", "summary",
    "alternative_version", "alternative_setting",
})
# Relation types that define watch order (A -sequel-> B means watch A first).
ORDER_RELATIONS = frozenset({"sequel", "prequel"})

# mal_recs.parquet — MAL user-voted item pairs from /anime/{id} recommendations
MAL_REC_COLS = {"anime_id": "int32", "rec_id": "int32", "num_recommendations": "int32"}

# Media types never recommended (still valid as history)
NON_RECOMMENDABLE_MEDIA = frozenset({"music", "pv", "cm", "unknown"})
NSFW_RATINGS = frozenset({"rx"})


# ---------------------------------------------------------------------------
# Labels: shrunk, user-relative grades (shared by training, ranker and eval)
# ---------------------------------------------------------------------------
SHRINK_K = 5.0          # pseudo-count pulling a user's mean towards the global mean
POSITIVE_STATUSES = frozenset({int(Status.WATCHING), int(Status.COMPLETED)})


def shrunk_user_mean(sum_scores: np.ndarray, n_scored: np.ndarray, global_mean: float,
                     k: float = SHRINK_K) -> np.ndarray:
    """(n*mu_user + k*mu_global) / (n + k), computed from scored entries only."""
    return (sum_scores + k * global_mean) / (n_scored + k)


def grade(score: np.ndarray, status: np.ndarray, user_mean: np.ndarray) -> np.ndarray:
    """Graded relevance of a list entry for one user.

    3: scored >= user_mean + 1          (loved)
    2: scored >= user_mean              (liked)
    1: scored >= user_mean - 1, or completed/watching but unscored (weak positive)
    0: everything else, including dropped, on-hold-unscored and plan-to-watch
    Only WATCHING/COMPLETED entries can be positive.
    """
    score = score.astype(np.float32)
    rel = score - user_mean
    positive_status = np.isin(status, list(POSITIVE_STATUSES))
    scored = score > 0
    g = np.zeros(len(score), dtype=np.int8)
    g[positive_status & ~scored] = 1
    g[positive_status & scored & (rel >= -1.0)] = 1
    g[positive_status & scored & (rel >= 0.0)] = 2
    g[positive_status & scored & (rel >= 1.0)] = 3
    return g
