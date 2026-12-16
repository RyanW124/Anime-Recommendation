# animerec

`animerec` recommends anime for any MyAnimeList (MAL) username. It trains offline on a
public MAL list dump and the official MAL API catalogue. At query time it makes one API
call to fetch the user's list and runs a multi-stage pipeline: several candidate sources,
a LightGBM learning-to-rank model, and rule-based re-ranking that handles lists, sequels
and franchises the way a MAL user expects. On a held-out set of 4,947 users, the full
pipeline reaches recall@20 0.403, against 0.210 for EASE, the strongest single model at @20. It
can also recommend shows that nobody in the training data has watched yet.

- [How it works](#how-it-works)
- [Results](#results)
- [Quickstart](#quickstart)
- [Options and behaviour](#options-and-behaviour)
- [Tests](#tests)
- [Project layout](#project-layout)
- [Data, terms of use and privacy](#data-terms-of-use-and-privacy)

## How it works

```mermaid
flowchart LR
    dump[("MAL list dump<br/>(Kaggle, 2026-02)")] --> ingest["ingest<br/>interactions"]
    api[("MAL API v2")] --> sweep["sweep-catalogue<br/>anime, relations"]
    sweep --> fr["build-franchises"]
    ingest --> split["build-split<br/>train / ranker / test"]
    sweep --> split
    split --> feats["embed-text,<br/>build-features"]
    fr --> cands
    feats --> cands
    subgraph cands ["Candidate sources"]
        direction TB
        ease["EASE"]
        tt["two-tower"]
        content["content similarity"]
        seasonal["seasonal popularity"]
        fnext["next in franchise"]
    end
    cands --> ranker["LightGBM<br/>lambdarank ranker"]
    ranker --> rerank["re-rank rules"]
    rerank --> recs["top N + plan-to-watch shelf"]
    user(["username"]) -->|"MAL API: user list"| cands
```

1. **Data.** User lists come from a Kaggle dump of MAL lists. The catalogue (titles,
   genres, studios, relations, synopses) comes from the official MAL API v2. `ingest`
   samples 300k users with 10 to 5,000 list entries each.
2. **Split.** A temporal cutoff (2025-07-01) separates history from targets. Users are
   hashed into train, ranker and test groups (70/20/10). Models train on the train users'
   pre-cutoff rows. The ranker learns on the ranker group, and the test group is used only
   for evaluation.
3. **Candidate sources.** Each source proposes up to 300 shows per user:
   - **EASE**: a closed-form item-to-item model.
   - **Two-tower**: a neural retrieval model. The item tower embeds an ID together with
     genres, studios, categorical fields and a MiniLM synopsis embedding. The user tower has
     no per-user ID table; it pools the user's last 300 list entries. So it serves any
     username without retraining, and it can place new shows from their content alone.
   - **Content similarity**: genre, studio and synopsis similarity to the shows the user
     rated well.
   - **Seasonal popularity**: what is popular in recent seasons.
   - **Next in franchise**: the next entry of a franchise the user has started.
4. **Ranker.** A LightGBM `lambdarank` model scores the candidates with 54 features: each
   source's score and rank, item statistics computed from pre-cutoff training rows, the
   user's genre and studio affinity, and franchise progress. Labels are graded 0 to 3
   against each user's own (shrunk) mean score.
5. **Re-rank rules.**
   - Shows already on the list are removed, except plan-to-watch shows, which go to a
     separate shelf.
   - NSFW, not-yet-aired and minor entries (recaps and short specials) are filtered out.
   - A sequel gate offers a sequel only once its prequels are completed. Otherwise it offers
     the earliest unwatched entry of the franchise.
   - Each franchise gets at most one slot, and MMR adds diversity.
6. **Serving.** Each recommendation has a reason: "because you liked X", "next in franchise
   (after X)", "earlier entry in the franchise of X" or "popular this season". Private
   lists, unknown users and lists with fewer than 5 rated entries fall back to seasonal
   popularity plus content similarity.

Franchises are built from MAL's typed relations. Sequels, prequels, alternative versions
and summaries always share a franchise. Side stories join franchises together, except
through crossovers such as "Lupin III vs. Detective Conan", which stay separate. The current
catalogue of 24,678 anime forms 16,549 franchises.

[docs/DESIGN.md](docs/DESIGN.md) is the implementation contract: module interfaces, data
layout, labels and split rules. [docs/upgrade-brainstorm.md](docs/upgrade-brainstorm.md) is
the original research and planning document, including the alternatives that were rejected.

## Results

These numbers use the default config on the Kaggle dump from February 2026: 300k sampled
users and a cutoff of 2025-07-01. Of the held-out users, only those active after the
cutoff can be evaluated. That leaves 205,082 train, 9,810 ranker and 4,947 test users.
Targets are each test user's post-cutoff watching and completed entries that count as
positive (unscored, or scored no more than 1 point below the user's own shrunk mean),
graded 1-3 by score, on shows that aired before the cutoff. Every model ranks the full catalogue, with the user's history and unaired shows
masked out. `ranked` is the candidate sources plus the ranker. The evaluation does not
apply the re-rank rules.

**Test fold** (`artifacts/eval_report.json`, 4,947 users):

| Model | recall@20 | NDCG@20 | recall@100 | recall@300 | coverage@20 |
|---|---:|---:|---:|---:|---:|
| most_popular | 0.122 | 0.090 | 0.237 | 0.412 | 0.014 |
| seasonal_popular | 0.134 | 0.101 | 0.216 | 0.280 | 0.005 |
| itemknn | 0.145 | 0.108 | 0.323 | 0.519 | 0.100 |
| ease | 0.210 | 0.158 | 0.394 | 0.579 | 0.166 |
| two_tower | 0.200 | 0.151 | 0.396 | 0.598 | 0.129 |
| content | 0.029 | 0.020 | 0.079 | 0.166 | 0.141 |
| franchise_next | 0.064 | 0.047 | 0.096 | 0.099 | 0.138 |
| **ranked** (sources + ranker) | **0.403** | **0.341** | **0.620** | **0.769** | 0.082 |

**Cold start** (`artifacts/eval_report_cold4.json`, from `evaluate --cold-seasons 4`). The
939 shows that started in the four seasons before the cutoff get no training rows, and the
models are refitted. Only those shows are scored: 704 of them appear in the targets of
3,457 test users.

| Model | recall@20 | NDCG@20 | recall@100 | recall@300 | coverage@20 |
|---|---:|---:|---:|---:|---:|
| most_popular | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| seasonal_popular | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ease | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| two_tower | 0.206 | 0.120 | 0.417 | 0.880 | 0.357 |
| content | 0.163 | 0.080 | 0.451 | 0.855 | 0.609 |
| **ranked** | **0.287** | **0.283** | 0.293 | 0.293 | 0.597 |

What the numbers mean:

- **The ranker roughly doubles EASE, and the gain is not leakage.** Its two strongest
  features (about half of the total split gain) are an item's recent popularity and its
  mean score. Both are computed only from train rows dated before the cutoff, and unaired
  shows are masked out. They add the "what is airing and well liked" signal that the
  ID-based sources lack. Live MAL statistics are never used as features.
- **Cold start needs content.** Models that rely only on interaction IDs score 0 on shows
  with no training rows. The two-tower and content similarity can still place them, and the
  ranker combines the two. The ranker scores only its candidate set, so on the cold subset
  its recall stops growing after @20.
- **Hiding interaction stats from the item tower (`[two_tower] stats_mode = "none"`)
  matters.** New shows always had "no interactions" values for popularity, mean score and
  completion and drop rates. The tower learned to bury them, and its cold recall@20 was
  0.079. Hiding the stats raised it to 0.206, at a small cost on known shows (warm
  recall@20 0.204 to 0.200). Raising `id_dropout` to 0.8 instead did not help, and
  `stats_mode = "masked"`, which hides the stats only when the ID is hidden, reached 0.195.
  The ranker still uses these stats as its own features.
- **Accuracy costs some breadth.** The ranked pipeline's top 20s cover a smaller part of the
  catalogue than EASE's (coverage@20 0.082 against 0.166). Its picks are not more popular
  on average: the mean log-popularity at @20 is 9.32, against 9.97 for EASE. More likely,
  the recent-popularity feature pushes many users towards the same recent shows.

## Quickstart

### Setup

You need Python 3.11 or newer. A CUDA GPU is optional. It speeds up EASE and two-tower
training on the full dump, but everything also runs on CPU.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[text,dev]"
```

The `text` extra installs `sentence-transformers`, which only `embed-text` needs for the
synopsis embeddings. Without it, the text features are zeros.

### MAL API credentials

Create an API client at <https://myanimelist.net/apiconfig>, copy `.env.example` to `.env`,
and fill it in:

```
MAL_CLIENT_ID=...        # required: catalogue sweep and public user lists
MAL_CLIENT_SECRET=...    # only for `animerec auth` (OAuth, needed for `recommend @me`)
```

`.env` is gitignored, and the client never logs the ID or tokens. Public lists need only
the client ID. To read your own list, including a private one, run `animerec auth` once,
then use the username `@me`.

### Try it on synthetic data

```bash
animerec demo --workdir demo-run
```

The demo writes a synthetic MAL-like dataset to `demo-run/`. The data includes users with
planted tastes, franchises with sequels, and shows that air after the cutoff. The demo
then runs every stage on CPU in under a minute. It prints the evaluation table, a
cold-start table (`--cold-seasons 0` skips it) and recommendations for one held-out user.
The demo needs no credentials and makes no network calls.

### Train on the real dump

The default config expects the **dousitekounarundarou "Largest MyAnimeList User Dataset"**
from Kaggle (February 2026, CC BY-NC-SA 4.0, non-commercial). Put its `ulist_anime.parquet`
(about 12.5 GB) at `data/raw/dousite/ulist_anime.parquet`. The `[ingest]` column mapping in
[configs/default.toml](configs/default.toml) already matches this file.

The older [svanoo dataset](https://www.kaggle.com/datasets/svanoo/myanimelist-dataset)
(CC0, ends March 2022) also works as a fallback. Run
`animerec inspect-raw <file>` to see its columns and status encoding. Then set the
`[ingest]` mapping and an earlier `[split] cutoff` in your own config.

Run the stages in this order. The times are for an RTX 5070 with 300k users.

| # | Command | What it does | Time |
|---|---|---|---|
| 1 | `animerec ingest` | Dump to `data/processed/interactions.parquet` (DuckDB, streaming, samples 300k users) | ~30 min, ~10 GB RAM peak |
| 2 | `animerec sweep-catalogue` | MAL API to `anime`, `relations` and `mal_recs` parquet for the whole popularity ranking, including shows newer than the dump. Rate-limited to ~0.6 req/s, cached and resumable | ~11 h for ~24.7k anime |
| 3 | `animerec build-franchises` | Franchise groups and watch order from the typed relations | |
| 4 | `animerec build-split` | Temporal split at `[split] cutoff` into train / ranker / test users | 17 s |
| 5 | `animerec embed-text` | Optional: MiniLM synopsis embeddings | ~2.5 min on CPU |
| 6 | `animerec build-features` | Item features for the two-tower and the ranker | |
| 7 | `animerec train-baselines` | Item-kNN and EASE | 42 s (EASE on CPU: 21 s) |
| 8 | `animerec train-two-tower` | Two-tower retrieval (GPU if available, `--device cpu` to force) | ~35 s per epoch, early-stops around epoch 8-9, ~5-6 min |
| 9 | `animerec train-ranker` | LightGBM ranker on the ranker fold | ~80 s, ~7 GB RAM peak |
| 10 | `animerec evaluate` | Full-catalogue metrics on the test fold | ~35 s |
| 11 | `animerec evaluate --cold-seasons 4` | Optional: cold-start evaluation (refits the models) | ~6 min |

The sweep is the slow step, so start it early. It needs only the catalogue, not the dump,
and can run while `ingest` works. It caches responses in `data/cache/mal_api.sqlite` and
writes partial results every ~500 shows, so you can stop it and run it again to resume.

Every command takes the global options `--config my.toml` (merged over
`configs/default.toml`), `--root DIR`, `-v` and `-q`. Put them before the command, for
example `animerec --config my.toml evaluate`.

### Get recommendations

```bash
animerec recommend <username>
animerec recommend @me            # your own list, after `animerec auth`
```

## Options and behaviour

**`evaluate`**

- `--models ease,two_tower,ranked` compares a subset of models. The full list is
  `most_popular`, `seasonal_popular`, `itemknn`, `ease`, `two_tower`, `content`,
  `franchise_next` and `ranked`. The table reports recall, NDCG, franchise-collapsed
  recall, catalogue coverage and the mean popularity of the recommendations. Results go to
  `artifacts/eval_report.json`. `--ks 20,100` overrides the cutoffs, and `--fold ranker`
  evaluates on the ranker fold.
- `--cold-seasons N` measures cold-start quality. It builds `data/processed/split_coldN/`,
  in which shows that started in the N seasons before the cutoff have no train rows. It
  then refits the models on that split, because the regular artifacts have already seen
  those shows, and scores only the cold shows. Results go to
  `artifacts/eval_report_coldN.json`. The default models are `most_popular`,
  `seasonal_popular`, `ease`, `two_tower`, `content` and `ranked`. With `--cold-seasons`,
  `--split DIR` sets where the cold split is written; it may not be the main split.
- Every training command records the split it used in `artifacts/provenance.json`.
  `evaluate` and `train-ranker` refuse to pair artifacts with a different split, for
  example a plain `evaluate --split data/processed/split_cold4`.

**`recommend`**

- `--top-n 30` sets the list length, and `--json` prints machine-readable output.
- The `[rerank]` config section controls the filters, the franchise cap, MMR and the
  plan-to-watch shelf: `exclude_nsfw`, `exclude_unaired`, `exclude_minor`,
  `minor_special_minutes` (default 60), `min_total_minutes` (default 0, off),
  `one_per_franchise`, `mmr_lambda` and `ptw_shelf_size`. A recap is any show that has a
  MAL `full_story` relation to its original, or that has "recap" or "digest" in its title. The sequel gate neither requires minor entries nor offers them as entry points.
- `recommend` loads whatever artifacts exist and skips missing stages with a warning. With
  only the catalogue it serves seasonal popularity. Without the ranker it fuses the
  sources by reciprocal rank.

**`sweep-catalogue`**

- `--max-items 200` runs a quick partial sweep.
- `--no-details` skips relations and MAL recommendations. It rewrites only
  `anime.parquet` and keeps the relations and recommendations from an earlier detailed
  sweep.
- Cached details of shows that had not finished airing are re-fetched once they are a day
  old. `--refresh-older-than DAYS` re-fetches every cached entry older than that, for
  example to refresh member counts and scores before retraining.
- `--ids-from-interactions` sweeps exactly the anime in the dump, most-listed first,
  instead of the popularity ranking. This misses shows released after the dump.

## Tests

```bash
pytest                 # synthetic data only, CPU only, no network
pytest -m network      # opt-in tests that call the live MAL API (needs .env)
```

`tests/test_cli_demo.py` runs the whole demo pipeline as an end-to-end test. Tests that need
the network are deselected by default.

## Project layout

```
configs/default.toml        all settings: paths, ingest mapping, split, models, ranker, re-rank, serving, API
src/animerec/
  data/                     schema, ingest, catalogue sweep, franchises, splits, item features, synthetic data
  models/                   popularity, item-kNN, EASE, two-tower
  eval/                     metrics and the evaluation harness
  mal_api.py, auth.py       rate-limited, cached MAL API client; OAuth (PKCE) login
  candidates.py, ranker.py  candidate union, extra sources, ranker features, LightGBM ranker
  rerank.py, serve.py       re-ranking rules and the online pipeline
  cli.py                    the `animerec` command
tests/                      pytest suite on synthetic data
docs/DESIGN.md              implementation contract (interfaces, data layout, labels, split rules)
docs/upgrade-brainstorm.md  original research and planning document
data/                       raw dumps, processed tables, API cache (gitignored)
artifacts/                  trained models and evaluation reports (gitignored)
```

## Data, terms of use and privacy

- **No scraping.** The project uses only the official MAL API v2: the catalogue, and the
  list of the user being recommended for. It does not scrape MAL or use Jikan. MAL's API
  agreement forbids API licensees from scraping.
- **Personal, local, non-commercial use only.** The training dump is licensed CC BY-NC-SA
  4.0 (non-commercial). MAL's Terms of Use restrict collecting its content for use
  elsewhere. Keep the data, the trained models and any embeddings on your own machine. Do
  not publish them or run a public service without MAL's permission.
- **User lists are never cached.** Only catalogue responses go into the SQLite cache. The
  dump is stored under surrogate `user_key`s, and usernames are kept only if you set
  `[ingest] username_source`.
- **No leakage in evaluation.** Live catalogue statistics, such as MAL mean score and
  member counts, are used only for display and for the serving-time seasonal source, never
  as training or evaluation features. Item statistics are recomputed from training rows
  before the cutoff.
