# animerec design spec (implementation contract)

Multi-stage recommender for MyAnimeList users. This file is the contract the
modules are built against, kept in step with the code. The [README](../README.md)
covers usage and results. The original reasoning behind the choices, including
rejected alternatives, is in [upgrade-brainstorm.md](upgrade-brainstorm.md), a
historical planning document that predates parts of this design.

```
offline:  raw dump --ingest--> interactions --split--> train / ranker fold / test fold
          MAL API --sweep--> anime, relations, mal_recs --> franchises, item features
          train --> EASE, item-kNN, two-tower, content (candidate sources) --> LightGBM ranker (ranker fold)
online:   username --MAL API--> list --> candidates (union of sources) --> ranker --> re-rank --> top N + PTW shelf
```

## Ground rules (all modules)

- **Python 3.11, src layout**, package `animerec` under `src/`. Dependencies are in `pyproject.toml` (ruff for lint/format in the dev extra).
- **Shared contracts:** `animerec/data/schema.py`, `animerec/models/base.py`, `animerec/config.py`, `animerec/data/synthetic.py`, `configs/default.toml`. Every module builds on them.
- **Items are addressed by `item_idx`** (dense index from `split/item_index.parquet`) everywhere except raw/catalogue tables, which use MAL `anime_id`.
- **No leakage.** Anything a model or ranker learns from must come from pre-cutoff train data (`TrainData`, `item_stats`). Live catalogue stats (`anime.mean`, `num_list_users`, `popularity`, `mal_recs`) are serving/display-only and must never be training or evaluation features.
- **No GPU in tests, no network in tests.** `tests/conftest.py` hides CUDA. Mock HTTP with `httpx.MockTransport`. Live API tests get `@pytest.mark.network` and are deselected by default.
- **Scale targets:** ~25k items, up to ~300k users, ~50M interactions on a 31 GB RAM machine with a 12 GB GPU. Use DuckDB/NumPy/SciPy sparse, never Python loops over interactions. Tests use tiny synthetic data (600 users, 150 items) and must each run in a few seconds.
- **Determinism:** every random step takes a seed from config.
- Use `logging` (logger per module), not print, except in `cli.py`.

## Data layout

```
data/raw/                     user-supplied dumps (gitignored)
data/processed/
  interactions.parquet        schema.INTERACTION_COLS
  users.parquet               schema.USER_COLS (optional)
  anime.parquet               schema.ANIME_COLS (catalogue)
  relations.parquet           schema.RELATION_COLS
  mal_recs.parquet            schema.MAL_REC_COLS
  franchises.parquet          anime_id, franchise_id, order, prequel_ids (list<int32>)
  split/                      (split_cold{N}/ has the same layout, for cold-start evaluation)
    meta.json                 {mode, cutoff, seed, global_mean, n_items, n_train_users, n_ranker_users, n_test_users, cold_seasons, created_at}
    item_index.parquet        item_idx, anime_id, n_train, is_warm, aired_before_cutoff, recommendable, start_ts (UTC, nullable)
    item_stats.parquet        item_idx, n_list, n_scored, mean_score, completion_rate, drop_rate, ptw_rate, log_pop, recent_pop
    train.parquet             user_key, item_idx, status, score, updated_at        (train users, pre-cutoff rows)
    ranker_history.parquet    same columns                                          (ranker users, pre-cutoff rows)
    ranker_targets.parquet    user_key, item_idx, status, score, grade              (ranker users, post-cutoff, grade >= 1)
    test_history.parquet / test_targets.parquet                                    (test users, same layout)
data/cache/
  mal_api.sqlite              raw API JSON cache (key -> json, fetched_at)
  mal_token.json              OAuth token for @me (from `animerec auth`)
artifacts/
  item_features.npz + item_features.json   features.ItemFeatures
  text_emb.npy                synopsis embeddings aligned to item_idx
  ease.npz, itemknn.npz       pruned item-item matrices (scipy sparse)
  two_tower/                  model.pt, config.json
  ranker/                     model.txt, features.json
  item_vectors.npy            two-tower item vectors (for MMR / content kNN at serving)
  provenance.json             split each artifact was trained on; evaluate / train-ranker refuse mismatches
  eval_report.json            last evaluation
  eval_report_cold{N}.json    last cold-start evaluation (evaluate --cold-seasons N)
```

## Labels (schema.py, already implemented)

`grade(score, status, user_mean)` gives 0..3. Positives are `grade >= 1`
(watching/completed only). `user_mean` is `shrunk_user_mean(...)` over the
user's scored entries with `SHRINK_K = 5` and the split's `global_mean`.
For eval targets the mean uses all of that user's scored entries (it is a
label, not a feature). For features at inference time, only history is used.

## Module areas and interfaces

| Area | Files |
|---|---|
| **api** | `mal_api.py`, `auth.py`, `data/catalogue.py`, `data/franchise.py`, tests `test_mal_api.py`, `test_catalogue.py`, `test_franchise.py` |
| **data** | `data/ingest.py`, `data/splits.py`, `data/features.py`, tests `test_ingest.py`, `test_splits.py`, `test_features.py` |
| **baselines** | `eval/metrics.py`, `eval/harness.py`, `models/popularity.py`, `models/itemknn.py`, `models/ease.py`, tests `test_metrics.py`, `test_harness.py`, `test_baselines.py` |
| **twotower** | `models/two_tower.py`, tests `test_two_tower.py` |
| **ranker** | `candidates.py`, `ranker.py`, tests `test_candidates.py`, `test_ranker.py` |
| **serving** | `rerank.py`, `serve.py`, `cli.py`, tests `test_rerank.py`, `test_serve.py`, `test_cli_demo.py` |

### api — `animerec.mal_api`, `animerec.auth`, `animerec.data.catalogue`, `animerec.data.franchise`

```python
class MalApiError(Exception): ...
class UserNotFound(MalApiError): ...          # 404 on a user list
class PrivateList(MalApiError): ...           # 403 that is not throttling (probe a public endpoint to tell)
class Throttled(MalApiError): ...             # gave up after retries on 403/429/5xx

class MalClient:
    def __init__(self, client_id: str, *, base_url=..., requests_per_second=0.6, max_retries=6,
                 backoff_seconds=30.0, cooldown_seconds=600.0, timeout_seconds=30.0,
                 cache_path: str | Path | None = None, transport: httpx.BaseTransport | None = None,
                 sleep=time.sleep, access_token: str | None = None,
                 token_provider: Callable[[], str | None] | None = None): ...
    @classmethod
    def from_config(cls, cfg: Config, **overrides) -> "MalClient": ...   # client id from env via config.mal_client_id()
    def get_user_animelist(self, username: str, nsfw: bool = True) -> list[dict]
        # pages through /users/{u}/animelist?fields=list_status&limit=1000&nsfw=true
        # each dict: anime_id:int, title:str, status:int (schema.Status), score:int, num_watched:int,
        #            updated_at: pd.Timestamp | None (UTC)
        # username "@me" uses the OAuth access_token (Authorization: Bearer) instead of the client id
    def get_anime(self, anime_id: int, fields: Sequence[str] = DETAIL_FIELDS, use_cache=True,
                  max_age: float | None = None, unfinished_max_age: float | None = 86400.0) -> dict  # raw JSON
        # cached details older than max_age, or unfinished shows older than unfinished_max_age, are re-fetched
    def iter_ranking(self, ranking_type="bypopularity", fields=LIST_FIELDS, page_size=500,
                     max_items: int | None = None) -> Iterator[dict]          # raw node dicts
    def get_season(self, year: int, season: str, fields=LIST_FIELDS, sort="anime_num_list_users",
                   nsfw: bool = True, limit: int = 500) -> list[dict]       # raw node dicts, all pages
```
- Rate limiting: minimum interval `1/requests_per_second` between requests (injectable `sleep` for tests).
- Retries: on 429/5xx/403 back off `backoff_seconds * 2**attempt` capped at `cooldown_seconds`, up to `max_retries`, then raise `Throttled`. On a 403 for a user list, first probe `GET /anime/1?fields=id`; if the probe succeeds, raise `PrivateList` immediately instead of retrying.
- Cache: SQLite table `cache(key TEXT PRIMARY KEY, json TEXT, fetched_at TEXT)`; `get_anime` uses it; user lists are never cached (privacy, freshness).
- Never log the client id or tokens.

`animerec.auth`: PKCE OAuth flow (plain code challenge, as MAL requires) replacing the old `get_token.py`. `authorize_url(client_id, verifier) -> str`, `exchange_code(client_id, client_secret, code, verifier) -> dict`, `refresh(client_id, client_secret, refresh_token) -> dict`, `load_token(cfg) -> str | None` (refreshes if expired), `save_token(cfg, token_json)`. Secret from env `MAL_CLIENT_SECRET`. Token file `data/cache/mal_token.json`.

`animerec.data.catalogue`:
```python
LIST_FIELDS: tuple[str, ...]      # everything available on list endpoints (see brainstorm: id,title,start_date,...,genres,studios,source,rating,nsfw,synopsis,...)
DETAIL_FIELDS: tuple[str, ...]    # LIST_FIELDS + related_anime, recommendations, statistics
def anime_row_from_api(node: dict) -> dict          # -> schema.ANIME_COLS (genres/studios as list[str] of names)
def relations_from_api(node: dict) -> list[tuple[int, int, str]]
def mal_recs_from_api(node: dict) -> list[tuple[int, int, int]]
def sweep_catalogue(client: MalClient, out_dir: Path, *, anime_ids: Iterable[int] | None = None,
                    max_items: int | None = None, details: bool = True, progress: bool = True,
                    flush_every: int = 500, max_age_seconds: float | None = None) -> dict
    # 1) list ids via iter_ranking('bypopularity') (or use anime_ids), 2) if details: get_anime for each id
    #    (cached, resumable: an interrupted sweep restarts where it stopped), 3) write anime.parquet,
    #    relations.parquet, mal_recs.parquet atomically (write tmp then replace). Returns counts.
    #    Must periodically flush partial parquet output (every ~500 items) so a long overnight sweep is usable early.
```

`animerec.data.franchise`:
```python
def build_franchises(relations: pd.DataFrame, anime: pd.DataFrame) -> pd.DataFrame
    # grouping over schema.FRANCHISE_RELATIONS edges only (undirected), in two stages:
    #   1) core groups = connected components over CORE_RELATIONS (sequel, prequel, alternative_version,
    #      alternative_setting, full_story, summary)
    #   2) side_story / parent_story links (SOFT_RELATIONS) merge cores, except through a crossover: a core
    #      linked to >= 2 other cores that each have >= 2 entries and >= its own size stays its own franchise
    #      (keeps e.g. "Lupin III vs. Detective Conan" from fusing Lupin, Conan and Yaiba into one group)
    # order: topological order by sequel/prequel edges, ties broken by start_date then anime_id; 0 = first
    # prequel_ids: direct prequels (from 'prequel' edges of the item and 'sequel' edges pointing at it)
    # every anime in `anime` gets a row (singletons are their own franchise)
def load_franchises(processed_dir: Path) -> pd.DataFrame
```

### data — `animerec.data.ingest`, `animerec.data.splits`, `animerec.data.features`

```python
def inspect_raw(path: str | Path, n: int = 5) -> str
    # human-readable report via DuckDB: schema, row count, sample rows, null rates, and for low-cardinality
    # columns the value counts (so the status encoding and score range are visible). Works on a 12 GB parquet quickly.
def ingest(cfg: Config) -> dict
    # DuckDB SQL from cfg['ingest'] mapping -> data/processed/interactions.parquet (+ users.parquet when
    # username_source set). Maps statuses with status_map (unknown -> dropped row, counted), scores to 0..10,
    # filters min/max_user_entries, deterministic user sample (hash(user, seed)), dense user_key.
    # Must stream (DuckDB COPY ... TO parquet), set memory_limit and temp_directory under data/cache.
    # Returns summary counts; logs them.

@dataclass
class Split:
    root: Path
    meta: dict
    items: pd.DataFrame
    item_stats: pd.DataFrame
    def train(self) -> pd.DataFrame
    def train_data(self) -> TrainData
    def histories(self, fold: str) -> list[UserHistory]        # fold in {"ranker", "test"}; ordered by user_key
    def targets(self, fold: str) -> pd.DataFrame
    @property
    def n_items(self) -> int

def build_split(cfg: Config, cold_seasons: int = 0, out_dir: Path | None = None) -> Split
    # see "Splits" below. Reads interactions.parquet + anime.parquet from cfg paths.
def load_split(split_dir: Path) -> Split
def compute_item_stats(train: pd.DataFrame, n_items: int, ref_ts: pd.Timestamp | None,
                       shrink: float = 10.0, recent_days: int = 180, global_mean: float | None = None) -> pd.DataFrame
```
**Splits.** Item index = every anime in `anime.parquet`, `item_idx` assigned by ascending `anime_id`; interactions whose anime is not in the catalogue are dropped (count logged). Users are hashed into folds: test (`test_user_frac`, default 0.10), ranker (`ranker_user_frac`, default 0.20), rest train. Only eval users with post-cutoff targets are kept (about 16% of held-out users on the 2026-02 dump: 9,810 ranker and 4,947 test users next to 205,082 train users).
- *temporal* (default): cutoff T. Train rows = train users' rows with `updated_at < T` (null timestamps count as pre-T). Eval users' history = rows `< T` (or null); targets = rows `>= T` with `grade >= 1` and whose item is `aired_before_cutoff` and `recommendable`. Eval users need `>= min_history` history rows and `>= 1` target.
- *random* (for dumps without timestamps): eval users' positive entries are split, `random_holdout_frac` to targets.
- `is_warm = n_train >= min_item_users`. `aired_before_cutoff`: `start_ts < T`; unknown start -> `n_train > 0`. `recommendable`: media_type not in `NON_RECOMMENDABLE_MEDIA`.
- `cold_seasons=N`: items whose start is within the N*3 months before T lose all their train rows (forced cold), are marked `is_warm=False`, and `meta["cold_items"]` lists their item_idx. Used to measure cold-start quality. Default out dir `split_cold{N}`.
- `item_stats` from train rows only: `n_list`, `n_scored`, `mean_score` (shrunk to global mean, k=10), `completion_rate`, `drop_rate`, `ptw_rate`, `log_pop = log1p(n_list)`, `recent_pop` = log1p of train rows in the 180 days before T.

```python
@dataclass
class ItemFeatures:
    genre_idx: np.ndarray     # int64 [n_items, max_genres], 0 = padding, vocab from 1
    studio_idx: np.ndarray    # int64 [n_items, max_studios]
    cat: dict[str, np.ndarray]  # int64 [n_items] each: source, media_type, rating, year_bucket, season, episodes_bucket
    numeric: np.ndarray       # float32 [n_items, n_numeric], standardized: log_pop, mean_score, completion_rate, drop_rate, recent_pop, log_episodes
                              # (the first five are interaction stats; the two-tower hides them per [two_tower] stats_mode)
    text: np.ndarray          # float32 [n_items, text_dim]; zeros when no embeddings
    vocab: dict[str, list[str]]  # per categorical field, index -> value (index 0 = padding/unknown)
    numeric_names: list[str]
    def save(self, path_npz: Path) -> None
    @classmethod
    def load(cls, path_npz: Path) -> "ItemFeatures"
    @property
    def n_items(self) -> int

def build_item_features(items: pd.DataFrame, anime: pd.DataFrame, item_stats: pd.DataFrame,
                        text: np.ndarray | None = None, text_dim: int = 384) -> ItemFeatures
def embed_synopses(items: pd.DataFrame, anime: pd.DataFrame, model_name: str, cache_path: Path,
                   device: str = "cpu", batch_size: int = 256) -> np.ndarray
    # sentence-transformers (optional dep, import lazily with a clear error); title + synopsis; cached .npy
```

### baselines — `animerec.eval.metrics`, `animerec.eval.harness`, `animerec.models.{popularity,itemknn,ease}`

```python
# metrics.py — pure numpy
def topk_from_scores(scores: np.ndarray, k: int) -> np.ndarray     # [n_users, k] item_idx, descending, -inf never returned unless row has < k finite
def recall_at_k(topk, relevant: list[np.ndarray], k) -> np.ndarray  # per user: hits / min(k, |relevant|)
def ndcg_at_k(topk, gains: list[dict[int, float]], k) -> np.ndarray # graded gains 2**grade - 1
def coverage_at_k(topk, n_items, k) -> float
def mean_popularity_at_k(topk, log_pop, k) -> float

# harness.py
def evaluate(model: Recommender, split: Split, fold: str = "test", ks=(20, 100, 300),
             item_subset: np.ndarray | None = None, batch_size: int = 1024,
             franchise_of: np.ndarray | None = None, niche_buckets: int = 3) -> dict
    # scores users in batches; masks (-inf) history items, items not aired_before_cutoff, non-recommendable items;
    # item_subset restricts both scoring and targets (cold-start eval); franchise_of (item_idx -> franchise id) adds
    # franchise-collapsed recall (a hit on any entry of the target's franchise counts once).
    # Returns {"model": name, "n_users": ..., "recall@k": ..., "ndcg@k": ..., "coverage@k": ..., "pop@k": ...,
    #          "recall@k_by_niche": [...], ...}
def compare(models: list[Recommender], split: Split, **kw) -> pd.DataFrame
def score_in_batches(model, histories, batch_size) -> Iterator[tuple[slice, np.ndarray]]
```
Models (all implement `base.Recommender`, with `save/load`):
- `MostPopular` — `item_stats.n_list`.
- `SeasonalPopular(window_days=180, max_age_days=400)` — `recent_pop` among items that started within `max_age_days` of the reference date (T offline). `SeasonalPopular.from_live(items, anime, ref_date)` builds the serving variant from live `num_list_users` and `start_date`.
- `ItemKNN(neighbours, shrink)` — cosine item-item on binary X (status watching/completed/on_hold), top-N neighbours per item, scipy sparse.
- `EASE(l2, topk_prune, max_items, device="auto")` — closed form on warm items (top `max_items` by n_list), `B = -P/diag(P)`, zero diagonal, pruned to top-k per column, saved sparse. Use torch (GPU if available and allowed) or numpy float32 for the inverse. Score cold / excluded items `-inf`.
Binary X for EASE/kNN: entries with status in {watching, completed, on_hold}; dropped and PTW excluded.

### twotower — `animerec.models.two_tower`

```python
class TwoTower(nn.Module): ...            # item tower + user tower
class TwoTowerRecommender:                # implements base.Recommender
    name = "two_tower"
    def __init__(self, cfg: dict, features: ItemFeatures, device: str = "auto"): ...
    def fit(self, data: TrainData, val_histories: list[UserHistory] | None = None,
            val_targets: pd.DataFrame | None = None) -> "TwoTowerRecommender"
    def score(self, histories: list[UserHistory]) -> np.ndarray
    def item_vectors(self) -> np.ndarray                 # [n_items, dim], L2-normalized, cold items content-only
    def user_vectors(self, histories) -> np.ndarray
    def save(self, path: str) -> None                    # dir with model.pt + config.json
    @classmethod
    def load(cls, path: str, features: ItemFeatures, device="auto") -> "TwoTowerRecommender"
```
- **Item tower:** ID embedding (`id_dim`, zeroed for items with `n_train < cold_min_interactions` and, during training, for a random `id_dropout` fraction of items per step: DropoutNet) + EmbeddingBag(genres) + EmbeddingBag(studios) + embeddings for each `cat` field + numeric + Linear(text) -> MLP -> `dim`, L2-normalized.
- **`stats_mode`** (`raw | masked | none`, config default `none`) controls the interaction-stat numeric inputs (`log_pop`, `mean_score`, `completion_rate`, `drop_rate`, `recent_pop`). `raw` feeds them as-is; `masked` sets them to 0 (the standardized mean, i.e. "unknown") whenever the ID embedding is zeroed; `none` always does, so the tower sees only content features and `log_episodes`. Cold items always carry the "no interactions" values, and with `raw` the tower learned to bury them (cold-start recall@20 0.079); `none` gives 0.206 (`masked` 0.195) for a small warm loss (0.204 -> 0.200). The ranker keeps these stats as its own features. (`TwoTowerRecommender`'s built-in default is `raw`; `configs/default.toml` sets `none`.)
- **User tower (inductive, no user-ID table):** for each history entry, item-tower output (shared weights) + status embedding + score embedding (`schema.status_emb_index`, `score_emb_index`) -> MLP -> masked mean pooling over the most recent `max_history` entries -> MLP -> `dim`, L2-normalized.
- **Training:** each step, per train user sample `target_frac` of their positives (grade >= 1, using the split's global mean and the user's shrunk mean) as targets (>= 1), the rest of their entries (all statuses) as history. Full softmax over all items: logits = u·v / temperature, history and other targets masked; loss per target = `softplus(logsumexp(negatives) - s_target)`, optionally weighted by grade. AdamW. Item tower is recomputed for all items each step (n_items ~25k is fine on GPU).
- Early stopping on val recall@100 when val data given. Logs per-epoch loss and val metric.
- Must work on CPU for tests (tiny dims via cfg override) and use CUDA when `device="auto"` and available.

### ranker — `animerec.candidates`, `animerec.ranker`

```python
class FranchiseNext:      # Recommender: for each franchise the user has watched/completed entries of, score the
                          # earliest unwatched entry whose prequels are all completed by the user; score = max grade
                          # the user gave within the franchise (+ small bonus for recency). Others -inf.
    def __init__(self, franchises: pd.DataFrame, items: pd.DataFrame, global_mean: float = 7.0): ...
class ContentSimilarity:  # Recommender: cosine between item content vectors (genre/studio multi-hot + text, or two-tower
                          # item vectors if provided) and the user's grade-weighted profile; works for cold items.
    def __init__(self, features: ItemFeatures | None = None, item_vectors: np.ndarray | None = None,
                 global_mean: float = 7.0, batch_size: int = 1024): ...

def generate_candidates(histories: list[UserHistory], sources: dict[str, Recommender], per_source: int,
                        mask: np.ndarray | None = None, batch_size: int = 1024) -> pd.DataFrame
    # union of each source's top `per_source` (after masking history items and `mask` [n_items] bool = not allowed)
    # columns: row (index into histories), user_key, item_idx, n_sources, and for each source s: f"{s}_score"
    # (NaN if not retrieved by s) and f"{s}_rank" (rank within s, per_source+1 if not retrieved)
    # default sources ([candidates] sources): ease, two_tower, content, seasonal_popular, franchise_next; per_source 300
def candidate_recall(cands: pd.DataFrame, targets: pd.DataFrame, histories) -> dict   # recall of the union and per source

FEATURE_VERSION = 1
def build_features(cands: pd.DataFrame, histories: list[UserHistory], items: pd.DataFrame,
                   item_stats: pd.DataFrame, features: ItemFeatures,
                   franchises: pd.DataFrame | FranchiseIndex | None, global_mean: float, ref_ts: pd.Timestamp,
                   *, context: FeatureContext | None = None, batch_size: int = 1024) -> pd.DataFrame
    # one row per candidate; source scores/ranks; item stats (as-of, from item_stats only); item age in days at ref_ts;
    # media_type/source codes; user stats from history only (n entries, n scored, shrunk mean, score std, drop rate,
    # mean log_pop of history); user-item genre affinity and studio affinity (grade-weighted profiles), content
    # cosine, franchise flags (in a franchise the user has started, all prequels completed, max user score in franchise)
class Ranker:
    def __init__(self, cfg: dict): ...
    def fit(self, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, X_val=None, y_val=None, groups_val=None) -> "Ranker"
    def predict(self, X: pd.DataFrame) -> np.ndarray
    def save(self, path: str) -> None; @classmethod def load(cls, path: str) -> "Ranker"
    feature_names: list[str]
def make_training_frame(split: Split, sources: dict[str, Recommender], features: ItemFeatures,
                        franchises: pd.DataFrame | None, per_source: int, fold: str = "ranker") -> tuple[pd.DataFrame, np.ndarray, np.ndarray]
    # candidates for the fold's users, labels = target grade (0 if not a target), groups = candidates per user (rows sorted by user)
def train_ranker(split, sources, features, franchises, cfg) -> Ranker      # 80/20 user split of the ranker fold for early stopping
class RankedPipeline:     # Recommender wrapper: candidates -> features -> ranker score (non-candidates -inf); used by evaluate()
```
LightGBM `LGBMRanker(objective="lambdarank", label_gain=[0,1,3,7])`, `eval_at=[20]`. `build_features` also adds a per-source `{s}_gap` (best score in the user's candidates minus this score); the current build has 54 features. `RankedPipeline` (what `evaluate` reports as `ranked`) stops at the ranker score: the re-rank rules are serving-only.

### serving — `animerec.rerank`, `animerec.serve`, `animerec.cli`

```python
@dataclass
class RerankConfig: top_n=20; mmr_lambda=0.8; one_per_franchise=True; exclude_nsfw=True; exclude_unaired=True; ptw_shelf_size=10
                    exclude_minor=True; minor_special_minutes=60.0; min_total_minutes=0.0
def rerank(history: UserHistory, ranked: pd.DataFrame, items: pd.DataFrame, anime: pd.DataFrame,
           franchises: pd.DataFrame | None, item_vectors: np.ndarray | None, cfg: RerankConfig) -> tuple[pd.DataFrame, pd.DataFrame]
    # ranked: item_idx, score (+ optional source columns) best-first. Returns (main, ptw_shelf).
    # Drop items on the list except plan-to-watch (those go to the PTW shelf, ordered by score); drop nsfw
    # (rating rx or nsfw black) and not_yet_aired per cfg; drop non-recommendable media; with exclude_minor drop
    # minor entries (below); sequel gate: an item whose prequels are not all completed is replaced by the
    # earliest unwatched entry of its franchise (if that passes the filters) or dropped; at most one per
    # franchise; then MMR over item_vectors.
    # Minor entries: recaps (catalogue flag is_recap = the show has a MAL full_story relation, set by
    # Pipeline.load from relations.parquet; or "recap"/"digest" in the title), media_type special / tv_special
    # with total runtime < minor_special_minutes, and (if min_total_minutes > 0) anything shorter than that in
    # total. Unknown runtimes are never minor. The sequel gate does not require minor prequels and never picks
    # a minor entry as a franchise entry point.

class Pipeline:
    @classmethod
    def load(cls, cfg: Config, *, device: str = "cpu") -> "Pipeline"   # loads whatever artifacts exist; missing stages are skipped with a warning
    def history_from_api_list(self, entries: list[dict]) -> tuple[UserHistory, dict]   # maps anime_id -> item_idx; stats on unknown ids
    def recommend(self, history: UserHistory, top_n: int | None = None) -> Recommendations
    def recommend_username(self, username: str, client: MalClient | None = None,
                           top_n: int | None = None) -> Recommendations
        # PrivateList / UserNotFound / too few rated entries -> fallback (seasonal popular + content similarity),
        # flagged in the result
@dataclass
class Recommendations: items: pd.DataFrame  # anime_id, title, score, sources, reason
                       ptw_shelf: pd.DataFrame; fallback: str | None; stats: dict
    # reason: "next in franchise (after X)" / "earlier entry in the franchise of X" / "popular this season" /
    #         "because you liked X" (most similar liked history item)
```
Serving uses the training-time `item_stats` for ranker features (no train/serve skew); live catalogue stats only for `SeasonalPopular.from_live` and display.

`cli.py` — `animerec <command>` (argparse), global `--config PATH` and `--root DIR`:
`inspect-raw PATH [-n N]`, `ingest`,
`sweep-catalogue [--max-items N] [--no-details] [--ids-from-interactions] [--refresh-older-than DAYS]`,
`build-franchises`, `build-split [--cold-seasons N]`, `embed-text [--device]`, `build-features`,
`train-baselines` (item-kNN, EASE; popularity is refitted on demand), `train-two-tower [--device] [--epochs N]`,
`train-ranker [--device]`,
`evaluate [--models ease,two_tower,...] [--fold test|ranker] [--split DIR] [--ks 20,100] [--cold-seasons N] [--device]`,
`recommend USERNAME [--top-n N] [--json] [--device]`, `auth`, and
`demo [--workdir DIR] [--n-users N] [--n-anime N] [--seed S] [--cold-seasons N]`: writes synthetic data (`data.synthetic.write_synthetic`) to a work dir and runs
ingest -> franchises -> split -> features -> baselines -> two-tower (CPU, tiny) -> ranker -> evaluate -> recommends for
one synthetic test user, printing the eval table (plus a cold-start table on a `split_cold{N}` split unless `--cold-seasons 0`). `demo` is the end-to-end integration test (`test_cli_demo.py`).
