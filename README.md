# animerec: anime recommendations for MyAnimeList users

`animerec` recommends anime for any MyAnimeList (MAL) username. It trains offline on a
public list dump. At query time it makes one MAL API call to fetch the user's list, then
runs a multi-stage pipeline in well under a second of CPU time:

```
offline:  raw dump --ingest--> interactions --split--> train / ranker fold / test fold
          MAL API --sweep--> anime, relations, MAL recs --> franchises, item features
          train --> EASE, item-kNN, two-tower (candidate sources) --> LightGBM ranker
online:   username --MAL API--> list --> candidates --> ranker --> re-rank --> top N + PTW shelf
```

The pipeline has four stages:

1. **Candidate generation.** The union of EASE, a two-tower model, seasonal popularity
   and "next in franchise". The two-tower user tower has no per-user ID table: it reads the
   list itself, so it can serve any username without retraining. Its item tower uses
   content features, so new shows can be recommended before anyone has rated them.
2. **Ranking.** A LightGBM `lambdarank` model scores the candidates using each source's
   scores and ranks, item statistics, the user's genre and studio affinity, and franchise
   flags. Labels are graded against each user's own (shrunk) mean score.
3. **Re-ranking rules.** Titles already on the list are removed. Plan-to-watch titles go
   to a separate shelf. NSFW, not-yet-aired and music/PV entries are filtered out. A
   **sequel gate** only offers a sequel once its prequels are completed; otherwise it
   offers the earliest unwatched entry of the franchise instead. Each franchise gets at
   most one slot, and MMR adds diversity.
4. **Serving.** Each recommendation comes with a reason: "because you liked X", "next
   in franchise", or "popular this season". Private lists, unknown users and lists with
   fewer than 5 rated entries fall back to seasonal popularity plus content similarity.

The design contract is [docs/DESIGN.md](docs/DESIGN.md). The research and reasoning behind
it, including the rejected alternatives, are in
[docs/upgrade-brainstorm.md](docs/upgrade-brainstorm.md).

## Setup

You need Python 3.11. A CUDA GPU is optional; it speeds up EASE and two-tower training on
the full dump, but everything also runs on CPU.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -e ".[dev,text]"
```

The `text` extra installs `sentence-transformers`. It is only needed for `embed-text`, which
creates synopsis embeddings for the item tower. Without it, text features are zero.

### MAL API credentials

Create an API client at <https://myanimelist.net/apiconfig>. Then copy `.env.example` to
`.env` and fill it in:

```
MAL_CLIENT_ID=...        # required: catalogue sweep and fetching public lists
MAL_CLIENT_SECRET=...    # only for `animerec auth` (OAuth, needed for `recommend @me`)
```

`.env` is gitignored, and the client never logs the ID or tokens. Public lists need only the
client ID. To read your own list, including a private one, run `animerec auth` once and use
the username `@me`.

## Try it without any data: the demo

```bash
animerec demo --workdir demo-run
```

The demo writes a synthetic MAL-like dataset (users with planted tastes, franchises with
sequels, shows airing after the cutoff) to `demo-run/`. It then runs every stage on CPU in
about 20 seconds: ingest, franchises, split, features, baselines, two-tower, ranker and
evaluation. It prints the evaluation table, then a cold-start table on a `split_cold4` split
(see `evaluate --cold-seasons` below; `--cold-seasons 0` skips it), and finally
recommendations for one held-out user.
It makes no network calls.

## Running on the real dump

Training needs a MAL user-list dump. Put the file in `data/raw/`. Two candidates:

- the svanoo Kaggle dataset (CC0, up to March 2022)
- the newer dumps listed in
  [docs/upgrade-brainstorm.md](docs/upgrade-brainstorm.md), which have non-commercial
  licences

The catalogue (titles, genres, studios, relations) comes from the official API. Run the
commands in this order. Every command accepts `--config my.toml`, which is merged over
[configs/default.toml](configs/default.toml), and `--root DIR`.

```bash
animerec inspect-raw data/raw/<dump>.parquet   # 1. look at columns, status encoding, score range
#    -> set the [ingest] column mapping and status_map in your config to match
animerec ingest                                # 2. dump -> data/processed/interactions.parquet (DuckDB, streaming)
animerec sweep-catalogue
#    3. MAL API -> anime / relations / mal_recs parquet for the whole popularity ranking, which
#       includes shows newer than the dump. Rate-limited (~0.6 req/s), so it runs overnight
#       for ~20k anime. Responses are cached in data/cache/mal_api.sqlite and partial results
#       are flushed every ~500 items, so you can stop it and run it again to resume.
animerec build-franchises                      # 4. franchise groups + watch order from sequel/prequel relations
animerec build-split                           # 5. temporal split at [split] cutoff: train / ranker / test users
animerec embed-text                            # 6. optional: synopsis embeddings (sentence-transformers)
animerec build-features                        # 7. item features for the two-tower and the ranker
animerec train-baselines                       # 8. item-kNN and EASE
animerec train-two-tower                       # 9. two-tower retrieval (GPU if available; --device cpu to force)
animerec train-ranker                          # 10. LightGBM ranker on the ranker fold
animerec evaluate                              # 11. full-catalogue metrics on the test fold
animerec recommend <username>                  # 12. recommendations for a MAL user
```

### Useful options

- `animerec evaluate --cold-seasons 4` measures cold-start quality. It builds
  `data/processed/split_cold4/`, in which shows that started in the four seasons before the
  cutoff have no train rows. It then refits the models on that split, because the regular
  artifacts have seen those shows, and scores only those cold shows. Results go to
  `artifacts/eval_report_cold4.json`. The default models are `most_popular`,
  `seasonal_popular`, `ease`, `two_tower`, `content` and `ranked`. This retrains the two-tower
  and the ranker, so it takes about as long as training them. `--ks 20,100` overrides the cutoffs.
  Every training command records the split it used in `artifacts/provenance.json`, and
  `evaluate` (and `train-ranker`) refuse to pair artifacts with a different split, such as a
  plain `evaluate --split data/processed/split_cold4`. With `--cold-seasons`, `--split DIR`
  names where the cold split is written; it may never be the main split.
- `animerec evaluate --models ease,two_tower,ranked` compares a subset of models. The full
  list is `most_popular`, `seasonal_popular`, `itemknn`, `ease`, `two_tower`, `content`,
  `franchise_next` and `ranked`. Results are also written to `artifacts/eval_report.json`.
  The table reports recall, NDCG, franchise-collapsed recall, catalogue coverage and the
  mean popularity of recommendations.
- `animerec recommend <username> --top-n 30 --json` prints machine-readable output. NSFW
  and unaired filtering, the franchise cap and the MMR strength live in the `[rerank]`
  config section.
- `animerec sweep-catalogue --max-items 200` runs a quick partial sweep, and
  `--no-details` skips relations and MAL recommendations (it only rewrites `anime.parquet`
  and keeps relations and recommendations from an earlier detailed sweep).
  Cached details of shows that had not finished airing are re-fetched once they are a day
  old; `--refresh-older-than DAYS` re-fetches everything older than that (for example to
  refresh list counts and scores before retraining).
  `--ids-from-interactions` sweeps exactly the anime in the dump, most-listed first,
  instead of the ranking; that misses shows released after the dump.

`animerec recommend` loads whatever artifacts exist. If some are missing, it skips those
stages with a warning: with only the catalogue it serves seasonal popularity, and with the
ranker missing it fuses the sources by reciprocal rank.

## Tests

```bash
pytest                 # all tests; tiny synthetic data, CPU only, no network
pytest -m network      # opt-in tests that call the live MAL API (needs .env)
```

`tests/test_cli_demo.py` runs the whole demo pipeline as an end-to-end integration test.

## Project layout

```
configs/default.toml        all settings (paths, ingest mapping, split, model and serving parameters)
src/animerec/
  data/                     schema, ingest, catalogue sweep, franchises, splits, item features, synthetic data
  models/                   popularity, item-kNN, EASE, two-tower
  eval/                     metrics and the evaluation harness
  mal_api.py, auth.py       rate-limited, cached MAL API client; OAuth (PKCE) login
  candidates.py, ranker.py  candidate union, extra sources, ranker features and LightGBM ranker
  rerank.py, serve.py       re-ranking rules and the online pipeline
  cli.py                    the `animerec` command
data/                       raw dumps, processed tables, API cache (gitignored)
artifacts/                  trained models and the last evaluation (gitignored)
```

## Data, terms of use and privacy

- **No scraping.** The project uses only the official MAL API v2: catalogue details and the
  list of the user being recommended for. It does not scrape or use Jikan. MAL's API
  agreement forbids scraping for API licensees.
- **Personal, local, non-commercial use only.** Kaggle dump licences are whatever the
  uploader declared, and some are non-commercial (CC BY-NC-SA). MAL's Terms of Use restrict
  collating its content for use elsewhere. Keep the data, the trained models and any
  embeddings on your own machine. Do not publish them or run a public service without
  MAL's permission.
- **User lists are never cached.** Only catalogue responses go into the SQLite cache. The
  dump is stored under surrogate `user_key`s, and usernames are kept only if you configure
  `username_source`.
- **No leakage in evaluation.** Live catalogue statistics such as MAL mean and member
  counts are used only for display and the serving-time seasonal source, never as training
  features. Item statistics are recomputed from training rows before the cutoff.
