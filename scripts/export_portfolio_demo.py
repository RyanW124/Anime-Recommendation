"""Export a browser-sized slice of the trained animerec models for the portfolio demo.

Run from the repo root after training (needs artifacts/ and data/processed/):
    python scripts/export_portfolio_demo.py <out_dir> [n_items]

Writes (all small, static files):
  catalogue.json   columnar metadata for the demo shows (title, year, type, genres, score, members, cover)
  model.bin        float32 user-tower weights | int8 item vectors | float32 row scales | EASE neighbours
  model.json       manifest: shapes and byte offsets into model.bin, plus constants
  map.json         2-D t-SNE layout of the item vectors (uint16-quantised)
  results.json     offline evaluation tables (warm test fold and cold start)
  presets.json     a few hand-picked taste profiles
  check.json       reference top-10 lists computed from the exported (quantised) arrays, for testing the TS port
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.manifold import TSNE

from animerec.data.features import ItemFeatures
from animerec.data.schema import STATUS_TO_EMB, Status
from animerec.models.base import UserHistory
from animerec.models.two_tower import TwoTowerRecommender
from animerec.rerank import ItemLookup, RerankConfig

OUT = Path(sys.argv[1])
N_DEMO = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
EASE_K = 50
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- catalogue / demo subset
anime = pd.read_parquet("data/processed/anime.parquet")
rel = pd.read_parquet("data/processed/relations.parquet")
anime = anime.assign(is_recap=anime["anime_id"].isin(rel.loc[rel.relation_type == "full_story", "anime_id"].unique()))
items = pd.read_parquet("data/processed/split/item_index.parquet")
fr = pd.read_parquet("data/processed/franchises.parquet")
lookup = ItemLookup.build(items, anime, fr)
allowed = lookup.allowed(RerankConfig())

cat = items[["item_idx", "anime_id"]].merge(anime, on="anime_id", how="left")
cat = cat[allowed[cat["item_idx"].to_numpy()]]
cat = cat.sort_values("num_list_users", ascending=False).head(N_DEMO).reset_index(drop=True)
gidx = cat["item_idx"].to_numpy(np.int64)  # global item_idx of each demo item
n = len(cat)
print("demo items:", n, "min members:", int(cat["num_list_users"].min()))

# English titles and cover URLs from the API cache
con = sqlite3.connect("data/cache/mal_api.sqlite")
extra = {}
for _key, js in con.execute("select key, json from cache where key like 'anime/%'"):
    try:
        d = json.loads(js)
    except Exception:
        continue
    if isinstance(d, dict) and "id" in d:
        extra[int(d["id"])] = d
PREFIX = "https://cdn.myanimelist.net/images/anime/"


def english(aid: int, fallback: str) -> str:
    alt = (extra.get(aid) or {}).get("alternative_titles") or {}
    en = (alt.get("en") or "").strip()
    return en or fallback


def cover(aid: int) -> str:
    pic = (extra.get(aid) or {}).get("main_picture") or {}
    url = pic.get("medium") or pic.get("large") or ""
    return url[len(PREFIX) :] if url.startswith(PREFIX) else ""


genre_names: list[str] = []
genre_of: dict[str, int] = {}


def genres(gs) -> list[int]:
    out = []
    for g in list(gs) if gs is not None else []:
        g = str(g)
        if g not in genre_of:
            genre_of[g] = len(genre_names)
            genre_names.append(g)
        out.append(genre_of[g])
    return out


def year(r) -> int:
    y = pd.to_numeric(r.get("start_year"), errors="coerce")
    if pd.isna(y) and isinstance(r.get("start_date"), str):
        y = pd.to_numeric(r["start_date"][:4], errors="coerce")
    return int(y) if pd.notna(y) else 0


rows = cat.to_dict("records")
catalogue = {
    "id": [int(r["anime_id"]) for r in rows],
    "title": [str(r["title"]) for r in rows],
    "en": [english(int(r["anime_id"]), "") for r in rows],
    "year": [year(r) for r in rows],
    "season": [str(r.get("start_season") or "") for r in rows],
    "type": [str(r.get("media_type") or "") for r in rows],
    "eps": [int(r["num_episodes"]) if pd.notna(r.get("num_episodes")) else 0 for r in rows],
    "genres": [genres(r.get("genres")) for r in rows],
    "score": [round(float(r["mean"]), 2) if pd.notna(r.get("mean")) else 0 for r in rows],
    "members": [int(r["num_list_users"]) if pd.notna(r.get("num_list_users")) else 0 for r in rows],
    "img": [cover(int(r["anime_id"])) for r in rows],
    "imgPrefix": PREFIX,
    "genreNames": genre_names,
}
print("covers:", sum(bool(x) for x in catalogue["img"]), "english titles:", sum(bool(x) for x in catalogue["en"]))
(OUT / "catalogue.json").write_text(json.dumps(catalogue, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

# ---------------------------------------------------------------- model weights
sd = torch.load("artifacts/two_tower/model.pt", map_location="cpu", weights_only=False)
sd = sd.get("state_dict", sd)
names = [
    "status_emb.weight",
    "score_emb.weight",
    "entry_mlp.0.weight",
    "entry_mlp.0.bias",
    "entry_mlp.2.weight",
    "entry_mlp.2.bias",
    "user_mlp.0.weight",
    "user_mlp.0.bias",
    "user_mlp.2.weight",
    "user_mlp.2.bias",
]
tower = {k: sd[k].float().numpy() for k in names}

all_vecs = np.load("artifacts/item_vectors.npy").astype(np.float32)
V = all_vecs[gidx]  # [n, 128], unit norm
scale = np.abs(V).max(1) / 127.0
Vq = np.clip(np.round(V / scale[:, None]), -127, 127).astype(np.int8)
Vd = Vq.astype(np.float32) * scale[:, None]  # what the browser will see

# EASE: row j of B = how much consuming j raises each item i; keep top-K positive neighbours inside the demo set
z = np.load("artifacts/ease.npz")

B = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
pos_of = np.full(B.shape[0], -1, dtype=np.int64)
pos_of[gidx] = np.arange(n)
Bd = B[gidx][:, gidx].tocsr()  # [n, n] demo-local
nb_idx = np.zeros((n, EASE_K), dtype=np.uint16)
nb_q = np.zeros((n, EASE_K), dtype=np.int8)
nb_scale = np.zeros(n, dtype=np.float32)
ease_ok = np.zeros(n, dtype=np.uint8)
for j in range(n):
    s, e = Bd.indptr[j], Bd.indptr[j + 1]
    cols, vals = Bd.indices[s:e], Bd.data[s:e]
    keep = vals > 0
    cols, vals = cols[keep], vals[keep]
    if len(vals) == 0:
        continue
    order = np.argsort(-vals)[:EASE_K]
    cols, vals = cols[order], vals[order]
    sc = float(vals.max()) / 127.0
    nb_idx[j, : len(cols)] = cols
    nb_q[j, : len(cols)] = np.clip(np.round(vals / sc), 0, 127).astype(np.int8)
    nb_scale[j] = sc
    ease_ok[j] = 1
print("EASE rows with neighbours:", int(ease_ok.sum()))

# pack everything into one binary, 4-byte aligned sections
blobs, manifest, off = [], {"tensors": {}}, 0


def add(name: str, arr: np.ndarray) -> None:
    global off
    b = arr.tobytes()
    pad = (-len(b)) % 4
    manifest["tensors"][name] = {"dtype": str(arr.dtype), "shape": list(arr.shape), "offset": off}
    blobs.append(b + b"\0" * pad)
    off += len(b) + pad


for k in names:
    add(k, tower[k].astype(np.float32))
add("item_q", Vq)
add("item_scale", scale.astype(np.float32))
add("ease_idx", nb_idx)
add("ease_q", nb_q)
add("ease_scale", nb_scale)
add("ease_ok", ease_ok)
(OUT / "model.bin").write_bytes(b"".join(blobs))
manifest.update(
    n_items=n,
    dim=int(V.shape[1]),
    ease_k=EASE_K,
    bytes=off,
    status_to_emb={
        "watching": STATUS_TO_EMB[Status.WATCHING],
        "completed": STATUS_TO_EMB[Status.COMPLETED],
        "on_hold": STATUS_TO_EMB[Status.ON_HOLD],
        "dropped": STATUS_TO_EMB[Status.DROPPED],
        "plan_to_watch": STATUS_TO_EMB[Status.PLAN_TO_WATCH],
    },
    score_index="score 0 (unscored) -> 1, scores 1..10 -> 2..11",
    gelu="exact (erf)",
)
(OUT / "model.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
print("model.bin bytes:", off)

# ---------------------------------------------------------------- 2-D map

xy = TSNE(n_components=2, metric="cosine", perplexity=40, init="pca", random_state=0).fit_transform(V)
xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
(OUT / "map.json").write_text(
    json.dumps({"q": np.round(xy * 65535).astype(int).ravel().tolist()}, separators=(",", ":")), encoding="utf-8"
)


# ---------------------------------------------------------------- results
def table(path: str) -> dict:
    r = json.loads(Path(path).read_text(encoding="utf-8"))["results"]
    keys = ["recall@20", "ndcg@20", "recall@100", "recall@300", "coverage@20"]
    return {m: {k: round(float(v[k]), 4) for k in keys if k in v} | {"n_users": v.get("n_users")} for m, v in r.items()}


(OUT / "results.json").write_text(
    json.dumps(
        {"warm": table("artifacts/eval_report.json"), "cold": table("artifacts/eval_report_cold4.json")}, indent=1
    ),
    encoding="utf-8",
)

# ---------------------------------------------------------------- presets + reference outputs
PRESETS = {
    "Shonen action": [40748, 38000, 31964, 16498, 44511],
    "Cozy slice of life": [5680, 34798, 17549, 22789, 47917],
    "Mind games": [1535, 9253, 1575, 19, 13601],
    "Romance": [4224, 37999, 23273, 42897, 38680],
    "Auteur classics": [1, 30, 43, 339, 437],
}
local = {aid: i for i, aid in enumerate(catalogue["id"])}
presets = {}
for name, ids in PRESETS.items():
    keep = [a for a in ids if a in local]
    missing = [a for a in ids if a not in local]
    if missing:
        print("preset", name, "missing", missing)
    presets[name] = [{"id": a, "score": 9} for a in keep]
(OUT / "presets.json").write_text(json.dumps(presets, indent=1), encoding="utf-8")


def gelu(x):
    from scipy.special import erf

    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def mlp(x, p):
    h = gelu(x @ tower[f"{p}.0.weight"].T + tower[f"{p}.0.bias"])
    return h @ tower[f"{p}.2.weight"].T + tower[f"{p}.2.bias"]


def user_vec(entries, vecs):
    """entries: list of (local_idx, status_code, score)."""
    x = np.stack(
        [
            vecs[i]
            + tower["status_emb.weight"][STATUS_TO_EMB[Status(s)]]
            + tower["score_emb.weight"][min(max(sc, 0), 10) + 1]
            for i, s, sc in entries
        ]
    )
    h = x + mlp(x, "entry_mlp")
    pooled = h.mean(0)
    u = pooled + mlp(pooled[None], "user_mlp")[0]
    return u / np.linalg.norm(u)


def ease_scores(entries):
    s = np.zeros(n, dtype=np.float32)
    for i, st, _ in entries:
        if st in (int(Status.WATCHING), int(Status.COMPLETED), int(Status.ON_HOLD)) and ease_ok[i]:
            k = nb_q[i] > 0
            s[nb_idx[i][k]] += nb_q[i][k].astype(np.float32) * nb_scale[i]
    return s


check = {}
for name, lst in presets.items():
    entries = [(local[e["id"]], int(Status.COMPLETED), e["score"]) for e in lst]
    hist = {i for i, _, _ in entries}
    exact = Vd @ user_vec(entries, Vd)
    full = V @ user_vec(entries, V)
    for arr in (exact, full):
        arr[list(hist)] = -np.inf
    top_q = np.argsort(-exact)[:10]
    top_f = np.argsort(-full)[:10]
    es = ease_scores(entries)
    es[list(hist)] = -np.inf
    top_e = np.argsort(-es)[:10]
    check[name] = {"two_tower": [catalogue["id"][i] for i in top_q], "ease": [catalogue["id"][i] for i in top_e]}
    print(
        f"{name}: quantised vs fp32 top-10 overlap {len(set(top_q) & set(top_f))}/10 |",
        ", ".join((catalogue["en"][i] or catalogue["title"][i])[:22] for i in top_q[:5]),
    )
(OUT / "check.json").write_text(json.dumps(check, indent=1), encoding="utf-8")

# cross-check the numpy user tower against the PyTorch model on one preset (fp32, full catalogue vectors)

feats = ItemFeatures.load("artifacts/item_features.npz") if hasattr(ItemFeatures, "load") else None
if feats is not None:
    rec = TwoTowerRecommender.load("artifacts/two_tower", feats, device="cpu")
    lst = next(iter(presets.values()))
    ent = [(local[e["id"]], int(Status.COMPLETED), e["score"]) for e in lst]
    h = UserHistory(
        np.array([gidx[i] for i, _, _ in ent], np.int32),
        np.array([s for _, s, _ in ent], np.int8),
        np.array([sc for _, _, sc in ent], np.int8),
    )
    ut = rec.user_vectors([h])[0]
    un = user_vec(ent, V)
    print("torch vs numpy user vector max abs diff:", float(np.abs(ut - un).max()))
print("done ->", OUT)
