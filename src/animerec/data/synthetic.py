"""Synthetic MAL-like data with planted structure, for tests and the offline demo.

It mimics what the real pipeline sees:
  * a raw list dump in the default ``[ingest]`` column layout (data/raw/ulist_anime.parquet)
  * a catalogue as the API sweep would produce it (anime / relations / mal_recs parquet)

Planted structure the models should recover:
  * users have latent tastes over genres and studios; scores follow taste
  * popularity follows a heavy-tailed bias
  * franchises: sequels share genres/studio, air later, and are mostly watched
    only after the prequel
  * shows keep airing after the default cutoff (2025-07-01), so cold-start and
    temporal splits are exercised
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

GENRES = [
    "Action",
    "Adventure",
    "Comedy",
    "Drama",
    "Fantasy",
    "Romance",
    "Sci-Fi",
    "Slice of Life",
    "Sports",
    "Mystery",
    "Horror",
    "Psychological",
    "Mecha",
    "Music",
    "Supernatural",
    "Isekai",
    "Shounen",
    "Seinen",
    "Shoujo",
    "School",
]
STUDIOS = [f"Studio {c}" for c in "ABCDEFGHIJKLMNOP"]
SOURCES = ["manga", "light_novel", "original", "web_manga", "visual_novel", "game"]
MEDIA = ["tv", "tv", "tv", "tv", "movie", "ova", "ona", "special", "music"]
RATINGS = ["pg_13", "pg_13", "pg_13", "r", "r", "pg", "g", "r+", "rx"]
SEASONS = ["winter", "spring", "summer", "fall"]
DEFAULT_END = pd.Timestamp("2026-12-01", tz="UTC")

# [ingest] settings matching the raw file write_synthetic produces (the default config targets the
# real Kaggle dump, which keys users by "username").
SYNTHETIC_INGEST = {
    "source": "data/raw/ulist_anime.parquet",
    "user_col": "user_id",
    "sample_users": 0,
    "min_user_entries": 3,
}


@dataclass
class SyntheticData:
    raw: pd.DataFrame  # dump-like: user_id, anime_id, score, status, updated_at, num_watched_episodes
    anime: pd.DataFrame  # canonical anime.parquet schema
    relations: pd.DataFrame  # anime_id, related_id, relation_type
    mal_recs: pd.DataFrame  # anime_id, rec_id, num_recommendations
    item_factors: np.ndarray  # ground-truth latent item vectors (for debugging)


def generate(
    n_users: int = 3000,
    n_anime: int = 600,
    k: int = 8,
    seed: int = 0,
    start_year: int = 2008,
    end: pd.Timestamp = DEFAULT_END,
) -> SyntheticData:
    rng = np.random.default_rng(seed)
    n_g, n_s = len(GENRES), len(STUDIOS)
    genre_vec = rng.normal(size=(n_g, k))
    studio_vec = rng.normal(scale=0.5, size=(n_s, k))

    # ---------------- catalogue ----------------
    span_days = (end - pd.Timestamp(f"{start_year}-01-01", tz="UTC")).days
    rows, item_vec, bias = [], np.zeros((n_anime, k)), np.zeros(n_anime)
    relations, prequel_of = [], {}
    for i in range(n_anime):
        anime_id = 1000 + i * 7  # sparse, non-contiguous like real MAL ids
        is_sequel = i > 20 and rng.random() < 0.2
        if is_sequel:
            parent = int(rng.integers(0, i))
            # usually walk to the latest entry of the parent's franchise so chains stay linear
            while True:
                children = [c for c, p in prequel_of.items() if p == parent]
                if not children or rng.random() >= 0.7:
                    break
                parent = children[-1]
            g_idx = rows[parent]["_g"]
            studio = rows[parent]["_s"]
            start = rows[parent]["_start"] + pd.Timedelta(days=int(rng.integers(120, 900)))
            if start > end:
                start = end - pd.Timedelta(days=int(rng.integers(0, 60)))
            prequel_of[i] = parent
        else:
            g_idx = rng.choice(n_g, size=int(rng.integers(1, 5)), replace=False)
            studio = int(rng.integers(0, n_s))
            # more shows in recent years, like MAL
            u = rng.random() ** 0.7
            start = pd.Timestamp(f"{start_year}-01-01", tz="UTC") + pd.Timedelta(days=int(u * span_days))
        vec = genre_vec[g_idx].sum(0) / np.sqrt(len(g_idx)) + studio_vec[studio] + rng.normal(scale=0.3, size=k)
        item_vec[i] = vec
        bias[i] = rng.normal(scale=1.0) + (0.5 if is_sequel else 0.0)
        media = "tv" if is_sequel else str(rng.choice(MEDIA))
        n_eps = {
            "tv": int(rng.choice([12, 13, 24, 25, 50])),
            "movie": 1,
            "ova": int(rng.integers(1, 7)),
            "ona": int(rng.integers(6, 14)),
            "special": int(rng.integers(1, 4)),
            "music": 1,
        }[media]
        season = SEASONS[(start.month - 1) // 3]
        airing = (
            "not_yet_aired"
            if start > end - pd.Timedelta(days=30)
            else "currently_airing"
            if start > end - pd.Timedelta(days=120) and media == "tv"
            else "finished_airing"
        )
        rating = str(rng.choice(RATINGS))
        rows.append(
            {
                "_g": g_idx,
                "_s": studio,
                "_start": start,
                "anime_id": anime_id,
                "title": f"Synthetic Anime {i}" + (" Season 2" if is_sequel else ""),
                "media_type": media,
                "airing_status": airing,
                "num_episodes": n_eps,
                "start_date": start.strftime("%Y-%m-%d"),
                "start_year": start.year,
                "start_season": season,
                "source": str(rng.choice(SOURCES)),
                "rating": rating,
                "nsfw": "black" if rating == "rx" else "white",
                "genres": [GENRES[g] for g in g_idx],
                "studios": [STUDIOS[studio]],
                "average_episode_duration": 1440 if media != "movie" else 6000,
                "synopsis": f"A {' '.join(GENRES[g].lower() for g in g_idx)} story by {STUDIOS[studio]}.",
            }
        )
        if is_sequel:
            relations.append((anime_id, rows[prequel_of[i]]["anime_id"], "prequel"))
            relations.append((rows[prequel_of[i]]["anime_id"], anime_id, "sequel"))
            if rng.random() < 0.3:
                # noisy cross-franchise link that must NOT merge franchises
                relations.append((anime_id, rows[int(rng.integers(0, i))]["anime_id"], "character"))
    starts = np.array([r["_start"].value for r in rows])
    ids = np.array([r["anime_id"] for r in rows])

    # ---------------- users and lists ----------------
    user_taste = rng.normal(size=(n_users, k))
    user_offset = rng.normal(scale=0.8, size=n_users)
    activity = np.clip(rng.lognormal(mean=3.6, sigma=0.8, size=n_users), 8, 450).astype(int)
    join = (
        pd.Timestamp(f"{start_year}-06-01", tz="UTC").value
        + rng.random(n_users) * (end.value - pd.Timestamp(f"{start_year}-06-01", tz="UTC").value) * 0.8
    )
    out = []
    norm = np.sqrt(k)
    for u in range(n_users):
        aff = item_vec @ user_taste[u] / norm
        logits = 1.2 * bias + 1.5 * aff
        # items released before the end; users see items released after they joined plus back catalogue
        avail = starts <= end.value
        p = np.exp(logits - logits.max()) * avail
        n = min(activity[u], int(avail.sum()))
        chosen = rng.choice(n_anime, size=n, replace=False, p=p / p.sum())
        chosen_set = set(chosen.tolist())
        for i in chosen:
            # sequel gate: skip most sequels whose prequel the user has not seen
            if i in prequel_of and prequel_of[i] not in chosen_set and rng.random() < 0.85:
                continue
            lo = max(starts[i], join[u])
            t = lo + rng.random() * max(end.value - lo, 86400e9)
            r = rng.random()
            a = aff[i] + user_offset[u] * 0.3
            if r < 0.10:
                status, score = 6, 0
            elif r < 0.10 + 0.12 * (1 / (1 + np.exp(2 * a))):
                status, score = 4, int(np.clip(round(4 + 1.5 * a + rng.normal()), 1, 6)) if rng.random() < 0.5 else 0
            else:
                airing_now = rows[i]["airing_status"] == "currently_airing"
                status = 1 if airing_now or rng.random() < 0.05 else (3 if rng.random() < 0.04 else 2)
                score = int(np.clip(round(7 + 1.6 * a + 0.4 * bias[i] + user_offset[u] + rng.normal(scale=0.8)), 1, 10))
                if rng.random() < 0.15:
                    score = 0
            n_eps = rows[i]["num_episodes"]
            watched = n_eps if status == 2 else int(rng.integers(0, max(n_eps, 1)))
            out.append((u + 1, ids[i], score, status, pd.Timestamp(int(t), tz="UTC"), watched))
    raw = pd.DataFrame(out, columns=["user_id", "anime_id", "score", "status", "updated_at", "num_watched_episodes"])
    raw["updated_at"] = pd.to_datetime(raw["updated_at"], utc=True)

    anime = pd.DataFrame([{k_: v for k_, v in r.items() if not k_.startswith("_")} for r in rows])
    counts = raw.groupby("anime_id").size()
    scored = raw[raw.score > 0].groupby("anime_id")["score"].agg(["mean", "size"])
    anime["num_list_users"] = anime["anime_id"].map(counts).fillna(0).astype("int32")
    anime["num_scoring_users"] = anime["anime_id"].map(scored["size"]).fillna(0).astype("int32")
    anime["mean"] = anime["anime_id"].map(scored["mean"]).astype("float32")
    anime["popularity"] = anime["num_list_users"].rank(ascending=False, method="first").astype("int32")
    for col, dtype in [
        ("anime_id", "int32"),
        ("num_episodes", "int32"),
        ("start_year", "int32"),
        ("average_episode_duration", "int32"),
    ]:
        anime[col] = anime[col].astype(dtype)

    rel = pd.DataFrame(relations, columns=["anime_id", "related_id", "relation_type"]).drop_duplicates()
    rel = rel[rel.anime_id != rel.related_id].astype({"anime_id": "int32", "related_id": "int32"})

    # MAL-style user recommendations: top co-loved pairs
    loved = raw[(raw.score >= 8)][["user_id", "anime_id"]]
    pairs = loved.merge(loved, on="user_id")
    pairs = pairs[pairs.anime_id_x != pairs.anime_id_y]
    co = pairs.groupby(["anime_id_x", "anime_id_y"]).size().rename("num_recommendations").reset_index()
    co = co.sort_values(["anime_id_x", "num_recommendations"], ascending=[True, False]).groupby("anime_id_x").head(10)
    mal_recs = co.rename(columns={"anime_id_x": "anime_id", "anime_id_y": "rec_id"}).astype("int32")
    mal_recs["num_recommendations"] = np.maximum(1, mal_recs["num_recommendations"] // 5).astype("int32")

    return SyntheticData(
        raw=raw.reset_index(drop=True),
        anime=anime,
        relations=rel.reset_index(drop=True),
        mal_recs=mal_recs.reset_index(drop=True),
        item_factors=item_vec,
    )


def write_synthetic(root: Path | str, **kwargs) -> SyntheticData:
    """Write the synthetic dump to ``root/data/raw`` and the catalogue to ``root/data/processed``."""
    root = Path(root)
    data = generate(**kwargs)
    (root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (root / "data" / "processed").mkdir(parents=True, exist_ok=True)
    data.raw.to_parquet(root / "data" / "raw" / "ulist_anime.parquet", index=False)
    data.anime.to_parquet(root / "data" / "processed" / "anime.parquet", index=False)
    data.relations.to_parquet(root / "data" / "processed" / "relations.parquet", index=False)
    data.mal_recs.to_parquet(root / "data" / "processed" / "mal_recs.parquet", index=False)
    return data
