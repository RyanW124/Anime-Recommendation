"""Item feature tables (content + as-of train statistics) aligned to ``item_idx``.

``ItemFeatures`` is what the two-tower item tower, the content-similarity source
and the ranker consume. Every array has one row per item of the split's item
index, so cold items (no interactions) still have features.

Persistence: ``save(path.npz)`` writes the arrays to ``path.npz`` and the
vocabularies / names / standardisation stats to ``path.json`` next to it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

__all__ = ["ItemFeatures", "build_item_features", "embed_synopses", "CAT_FIELDS", "NUMERIC_FIELDS", "PAD", "UNK"]

PAD = "<pad>"
UNK = "<unk>"
CAT_FIELDS = ("source", "media_type", "rating", "year_bucket", "season", "episodes_bucket")
NUMERIC_FIELDS = ("log_pop", "mean_score", "completion_rate", "drop_rate", "recent_pop", "log_episodes")
_FORMAT_VERSION = 1
# (upper bound inclusive, label) for episode-count buckets; 0 / unknown -> UNK
_EPISODE_BUCKETS = ((1, "1"), (6, "2-6"), (13, "7-13"), (26, "14-26"), (52, "27-52"), (100, "53-100"))


@dataclass
class ItemFeatures:
    """Per-item model features. Row ``i`` is ``item_idx == i``."""

    genre_idx: np.ndarray  # int64 [n_items, max_genres], 0 = padding, vocab from 1
    studio_idx: np.ndarray  # int64 [n_items, max_studios]
    cat: dict[str, np.ndarray]  # int64 [n_items] per field in CAT_FIELDS (0 = unknown)
    numeric: np.ndarray  # float32 [n_items, n_numeric], standardised
    text: np.ndarray  # float32 [n_items, text_dim]; zeros when no embeddings
    vocab: dict[str, list[str]]  # field -> index -> value ("genres", "studios", each cat field)
    numeric_names: list[str]
    meta: dict[str, Any] = field(default_factory=dict)  # numeric_mean / numeric_std, has_text, ...

    @property
    def n_items(self) -> int:
        return int(self.numeric.shape[0])

    @property
    def text_dim(self) -> int:
        return int(self.text.shape[1])

    def vocab_size(self, name: str) -> int:
        """Embedding table size for a categorical field (including index 0)."""
        return len(self.vocab[name])

    def save(self, path_npz: Path | str) -> None:
        """Write ``<path>.npz`` (arrays) and ``<path>.json`` (vocab, names, meta) atomically."""
        path_npz = Path(path_npz)
        path_npz.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "genre_idx": self.genre_idx,
            "studio_idx": self.studio_idx,
            "numeric": self.numeric,
            "text": self.text,
        }
        arrays.update({f"cat__{k}": v for k, v in self.cat.items()})
        tmp = path_npz.with_name(path_npz.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, path_npz)
        sidecar = {
            "version": _FORMAT_VERSION,
            "vocab": self.vocab,
            "numeric_names": list(self.numeric_names),
            "cat_fields": list(self.cat),
            "meta": self.meta,
        }
        json_path = _json_path(path_npz)
        tmp_json = json_path.with_name(json_path.name + ".tmp")
        tmp_json.write_text(json.dumps(sidecar, indent=1), encoding="utf-8")
        os.replace(tmp_json, json_path)

    @classmethod
    def load(cls, path_npz: Path | str) -> ItemFeatures:
        path_npz = Path(path_npz)
        sidecar = json.loads(_json_path(path_npz).read_text(encoding="utf-8"))
        with np.load(path_npz) as z:
            cat = {k: z[f"cat__{k}"].astype(np.int64) for k in sidecar["cat_fields"]}
            return cls(
                genre_idx=z["genre_idx"].astype(np.int64),
                studio_idx=z["studio_idx"].astype(np.int64),
                cat=cat,
                numeric=z["numeric"].astype(np.float32),
                text=z["text"].astype(np.float32),
                vocab={k: list(v) for k, v in sidecar["vocab"].items()},
                numeric_names=list(sidecar["numeric_names"]),
                meta=dict(sidecar.get("meta", {})),
            )


def _json_path(path_npz: Path) -> Path:
    return path_npz.with_suffix(".json")


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


def _align(items: pd.DataFrame, anime: pd.DataFrame) -> pd.DataFrame:
    """Catalogue rows in item_idx order (missing anime -> NaN row)."""
    items = items.sort_values("item_idx", kind="stable").reset_index(drop=True)
    if not np.array_equal(items["item_idx"].to_numpy(), np.arange(len(items))):
        raise ValueError("items.item_idx must be exactly 0..n_items-1")
    cat = anime.drop_duplicates("anime_id").set_index("anime_id")
    return cat.reindex(items["anime_id"].to_numpy()).reset_index()


def _as_list(v: Any) -> list[str]:
    if v is None or v is pd.NA:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, float):
        return [] if np.isnan(v) else [str(v)]
    return [str(x) for x in v if x is not None and str(x) != ""]


def _multi_hot_idx(values: pd.Series, pad: str = PAD) -> tuple[np.ndarray, list[str]]:
    """Padded index matrix for a list column; vocab ordered by frequency then name."""
    n = len(values)
    lists = pd.Series([_as_list(v) for v in values], index=np.arange(n), dtype=object)
    ex = lists.explode().dropna()
    ex = ex[~pd.Series(list(zip(ex.index, ex, strict=True)), index=ex.index).duplicated()]  # unique per item
    if ex.empty:
        return np.zeros((n, 1), dtype=np.int64), [pad]
    freq = ex.value_counts()
    vocab_vals = sorted(freq.index, key=lambda x: (-freq[x], x))
    vocab = [pad] + vocab_vals
    lookup = {v: i + 1 for i, v in enumerate(vocab_vals)}
    codes = ex.map(lookup).to_numpy(np.int64)
    rows = ex.index.to_numpy(np.int64)
    slot = ex.groupby(level=0).cumcount().to_numpy(np.int64)
    mat = np.zeros((n, int(slot.max()) + 1), dtype=np.int64)
    mat[rows, slot] = codes
    return mat, vocab


def _encode_cat(values: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Codes for a single-valued categorical (0 = unknown / missing), vocab sorted by value."""
    s = values.astype("string").str.strip().str.lower()
    s = s.mask(s.isin(["", "unknown", "nan", "none"]))
    uniq = sorted(s.dropna().unique().tolist())
    lookup = {v: i + 1 for i, v in enumerate(uniq)}
    codes = s.map(lookup).fillna(0).to_numpy(np.int64)
    return codes, [UNK] + uniq


def _year_bucket(year: pd.Series) -> pd.Series:
    """Coarse buckets for old shows, one bucket per year from 2005 (unknown -> NA)."""
    y = pd.to_numeric(year, errors="coerce")
    out = pd.Series(pd.NA, index=year.index, dtype="string")
    valid = y >= 1900
    old = valid & (y < 1990)
    mid = valid & (y >= 1990) & (y < 2005)
    new = valid & (y >= 2005)
    out[old] = ((y[old] // 10) * 10).astype(int).astype(str) + "s"
    lo = ((y[mid] // 5) * 5).astype(int)
    out[mid] = lo.astype(str) + "-" + (lo + 4).astype(str)
    out[new] = y[new].astype(int).astype(str)
    return out


def _episodes_bucket(eps: pd.Series) -> pd.Series:
    e = pd.to_numeric(eps, errors="coerce").fillna(0)
    out = pd.Series(pd.NA, index=eps.index, dtype="string")
    out[e > _EPISODE_BUCKETS[-1][0]] = f">{_EPISODE_BUCKETS[-1][0]}"
    for hi, label in reversed(_EPISODE_BUCKETS):
        out[(e >= 1) & (e <= hi)] = label
    return out


def _start_year(cat: pd.DataFrame) -> pd.Series:
    year = pd.to_numeric(cat.get("start_year", pd.Series(np.nan, index=cat.index)), errors="coerce")
    year = year.where(year >= 1900)
    if "start_date" in cat:
        from_date = pd.to_numeric(cat["start_date"].astype("string").str[:4], errors="coerce")
        year = year.astype("float64").fillna(
            pd.Series(from_date.to_numpy(dtype="float64", na_value=np.nan), index=cat.index)
        )
    return year


def build_item_features(
    items: pd.DataFrame,
    anime: pd.DataFrame,
    item_stats: pd.DataFrame,
    text: np.ndarray | None = None,
    text_dim: int = 384,
) -> ItemFeatures:
    """Content and as-of statistics features for every item of the split's item index.

    ``items`` is the split's item index (item_idx, anime_id, ...), ``anime`` the
    catalogue, ``item_stats`` the split's train-only stats (never the live
    catalogue ``mean`` / ``num_list_users``). ``text`` ([n_items, d] synopsis
    embeddings aligned to item_idx) is optional; without it ``text`` is zeros of
    width ``text_dim``.
    """
    cat_df = _align(items, anime)
    n = len(cat_df)

    genre_idx, genre_vocab = _multi_hot_idx(cat_df["genres"] if "genres" in cat_df else pd.Series([None] * n))
    studio_idx, studio_vocab = _multi_hot_idx(cat_df["studios"] if "studios" in cat_df else pd.Series([None] * n))
    vocab: dict[str, list[str]] = {"genres": genre_vocab, "studios": studio_vocab}

    def col(name: str) -> pd.Series:
        return cat_df[name] if name in cat_df else pd.Series(pd.NA, index=cat_df.index, dtype="string")

    raw_cat = {
        "source": col("source"),
        "media_type": col("media_type"),
        "rating": col("rating"),
        "year_bucket": _year_bucket(_start_year(cat_df)),
        "season": col("start_season"),
        "episodes_bucket": _episodes_bucket(col("num_episodes")),
    }
    cats: dict[str, np.ndarray] = {}
    for name in CAT_FIELDS:
        cats[name], vocab[name] = _encode_cat(raw_cat[name])

    stats = item_stats.set_index("item_idx").reindex(np.arange(n))
    eps = pd.to_numeric(col("num_episodes"), errors="coerce")
    raw_num = (
        np.column_stack(
            [
                stats["log_pop"].to_numpy(np.float64),
                stats["mean_score"].to_numpy(np.float64),
                stats["completion_rate"].to_numpy(np.float64),
                stats["drop_rate"].to_numpy(np.float64),
                stats["recent_pop"].to_numpy(np.float64),
                np.log1p(eps.where(eps > 0).to_numpy(np.float64)),
            ]
        )
        if n
        else np.zeros((0, len(NUMERIC_FIELDS)))
    )
    numeric, mean, std = _standardize(raw_num)

    if text is None:
        text_arr = np.zeros((n, int(text_dim)), dtype=np.float32)
        has_text = False
    else:
        text_arr = np.asarray(text, dtype=np.float32)
        if text_arr.ndim != 2 or text_arr.shape[0] != n:
            raise ValueError(f"text must be [n_items={n}, d], got {text_arr.shape}")
        has_text = True

    meta = {
        "numeric_mean": mean.tolist(),
        "numeric_std": std.tolist(),
        "has_text": has_text,
        "anime_id_checksum": _checksum(cat_df["anime_id"].to_numpy(np.int64)),
    }
    log.info(
        "item features: %d items, %d genres, %d studios, numeric %s, text %s",
        n,
        len(genre_vocab) - 1,
        len(studio_vocab) - 1,
        numeric.shape,
        text_arr.shape,
    )
    return ItemFeatures(
        genre_idx=genre_idx,
        studio_idx=studio_idx,
        cat=cats,
        numeric=numeric,
        text=text_arr,
        vocab=vocab,
        numeric_names=list(NUMERIC_FIELDS),
        meta=meta,
    )


def _standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column-wise z-score; NaNs are imputed with the column mean (-> 0 after scaling)."""
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(x, axis=0) if len(x) else np.zeros(x.shape[1])
    mean = np.nan_to_num(mean, nan=0.0)
    filled = np.where(np.isnan(x), mean, x)
    std = filled.std(axis=0) if len(x) else np.ones(x.shape[1])
    std = np.where(std < 1e-8, 1.0, std)
    return ((filled - mean) / std).astype(np.float32), mean, std


def _checksum(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Synopsis embeddings
# ---------------------------------------------------------------------------


def _item_texts(items: pd.DataFrame, anime: pd.DataFrame) -> list[str]:
    cat = _align(items, anime)
    title = cat["title"].astype("string").fillna("").str.strip() if "title" in cat else pd.Series([""] * len(cat))
    syn = cat["synopsis"].astype("string").fillna("").str.strip() if "synopsis" in cat else pd.Series([""] * len(cat))
    joined = (title + ". " + syn).where((title != "") & (syn != ""), title + syn)
    return joined.str.strip().tolist()


def embed_synopses(
    items: pd.DataFrame,
    anime: pd.DataFrame,
    model_name: str,
    cache_path: Path | str,
    device: str = "cpu",
    batch_size: int = 256,
) -> np.ndarray:
    """``[n_items, d]`` float32 L2-normalised sentence embeddings of "title. synopsis".

    Uses ``sentence-transformers`` (optional dependency, imported lazily). Results
    are cached at ``cache_path`` (.npy) with a ``.json`` sidecar recording the model
    name and a hash of the input texts; a matching cache is returned without
    loading the model. Items without any text get a zero vector.
    """
    cache_path = Path(cache_path)
    texts = _item_texts(items, anime)
    digest = hashlib.sha256("\x1e".join(texts).encode("utf-8")).hexdigest()
    sidecar_path = cache_path.with_suffix(".json")
    if cache_path.exists() and sidecar_path.exists():
        try:
            info = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if info.get("model_name") == model_name and info.get("text_sha256") == digest:
                emb = np.load(cache_path)
                if emb.shape[0] == len(texts):
                    log.info("embed_synopses: using cache %s", cache_path)
                    return emb.astype(np.float32, copy=False)
        except (OSError, ValueError):
            log.warning("embed_synopses: unreadable cache at %s; recomputing", cache_path)

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError(
            "embed_synopses needs the optional 'sentence-transformers' package: pip install 'animerec[text]'"
        ) from e

    has_text = np.array([bool(t) for t in texts])
    log.info("embed_synopses: encoding %d texts with %s on %s", int(has_text.sum()), model_name, device)
    model = SentenceTransformer(model_name, device=device)
    to_encode = [t for t, h in zip(texts, has_text, strict=True) if h]
    if to_encode:
        enc = np.asarray(
            model.encode(
                to_encode,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ),
            dtype=np.float32,
        )
        dim = enc.shape[1]
    else:
        enc = np.zeros((0, 0), dtype=np.float32)
        dim = int(model.get_sentence_embedding_dimension() or 0)
    emb = np.zeros((len(texts), dim), dtype=np.float32)
    emb[has_text] = enc

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(cache_path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, emb)
    os.replace(tmp, cache_path)
    sidecar_path.write_text(
        json.dumps({"model_name": model_name, "text_sha256": digest, "n_items": len(texts), "dim": dim}),
        encoding="utf-8",
    )
    return emb
