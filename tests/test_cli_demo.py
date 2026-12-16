"""End-to-end integration test: ``animerec demo`` on tiny synthetic data, then CLI commands on its output.

CPU only, no network (the MAL client is replaced by a fake).
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

import pytest

from animerec import cli
from animerec.data.schema import Status

DEMO_ARGS = ["--n-users", "600", "--n-anime", "150", "--seed", "0"]
COMMANDS = {
    "inspect-raw",
    "ingest",
    "sweep-catalogue",
    "build-franchises",
    "build-split",
    "embed-text",
    "build-features",
    "train-baselines",
    "train-two-tower",
    "train-ranker",
    "evaluate",
    "recommend",
    "auth",
    "demo",
}


class FakeClient:
    def __init__(self, entries=None, exc=None):
        self.entries, self.exc = entries or [], exc

    def get_user_animelist(self, username, nsfw=True):
        if self.exc is not None:
            raise self.exc
        return list(self.entries)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """Run the demo once; returns (workdir, stdout)."""
    workdir = tmp_path_factory.mktemp("demo")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(["-q", "demo", "--workdir", str(workdir), *DEMO_ARGS])
    assert code == 0
    return workdir, buf.getvalue()


def test_parser_has_every_command():
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if a.dest == "command")
    assert set(sub.choices) == COMMANDS
    args = parser.parse_args(["--root", "x", "evaluate", "--models", "ease,two_tower", "--fold", "ranker"])
    assert args.models == "ease,two_tower" and args.fold == "ranker" and args.root == "x"
    args = parser.parse_args(["sweep-catalogue", "--max-items", "5", "--no-details", "--ids-from-interactions"])
    assert args.max_items == 5 and args.no_details and args.ids_from_interactions
    args = parser.parse_args(["evaluate", "--cold-seasons", "4", "--ks", "5,10"])
    assert args.cold_seasons == 4 and args.ks == "5,10"


def test_demo_runs_end_to_end(demo):
    workdir, out = demo
    art = workdir / "artifacts"
    for name in (
        "item_features.npz",
        "ease.npz",
        "itemknn.npz",
        "two_tower",
        "ranker",
        "item_vectors.npy",
        "eval_report.json",
    ):
        assert (art / name).exists(), name
    assert (workdir / "data/processed/franchises.parquet").exists()
    cfg = cli.load_config(workdir / cli.DEMO_CONFIG_NAME, root=workdir)
    assert cfg["candidates"]["per_source"] == cli.DEMO_OVERRIDES["candidates"]["per_source"]
    report = json.loads((art / "eval_report.json").read_text(encoding="utf-8"))
    assert {"most_popular", "ease", "two_tower", "ranked"} <= set(report["results"])
    assert report["results"]["ease"]["recall@10"] > 0
    assert "Evaluation (test fold):" in out and "Recommendations:" in out
    assert "ndcg@10" in out
    # cold-start evaluation on split_cold4: models refitted, scored on the forced-cold items only
    assert "Cold-start evaluation" in out
    cold = json.loads((art / "eval_report_cold4.json").read_text(encoding="utf-8"))
    assert cold["n_cold_evaluable"] > 0 and cold["ks"] == [5, 10]
    res = cold["results"]
    assert {"most_popular", "ease", "two_tower", "content", "ranked"} <= set(res)
    assert res["ease"]["recall@10"] == 0  # EASE cannot score items without train rows
    assert res["content"]["recall@10"] > 0 and res["two_tower"]["recall@10"] > 0
    assert (workdir / "data/processed/split_cold4/meta.json").exists()


def test_evaluate_command_subset(demo, capsys):
    workdir, _ = demo
    code = cli.main(["-q", *_on(workdir), "evaluate", "--models", "most_popular,ease"])
    assert code == 0
    out = capsys.readouterr().out
    assert "most_popular" in out and "ease" in out and "two_tower" not in out


def _on(workdir: Path) -> list[str]:
    """Global options that point a command at the demo workdir with the demo's own settings."""
    return ["--root", str(workdir), "--config", str(workdir / cli.DEMO_CONFIG_NAME)]


def _api_entries(workdir: Path) -> list[dict]:
    import pandas as pd

    raw = pd.read_parquet(workdir / "data/raw/ulist_anime.parquet")
    counts = raw.groupby("user_id").size()
    user = raw[raw.user_id == counts[counts >= 20].index[0]]
    return [
        {
            "anime_id": int(r.anime_id),
            "status": int(r.status),
            "score": int(r.score),
            "num_watched": 0,
            "updated_at": r.updated_at,
        }
        for r in user.itertuples()
    ]


def test_recommend_command_json(demo, capsys, monkeypatch):
    workdir, _ = demo
    entries = _api_entries(workdir)
    monkeypatch.setattr(
        "animerec.mal_api.MalClient.from_config", classmethod(lambda cls, cfg, **kw: FakeClient(entries))
    )
    code = cli.main(["-q", *_on(workdir), "recommend", "someone", "--top-n", "5", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["fallback"] is None
    assert 0 < len(payload["items"]) <= 5
    on_list = {e["anime_id"] for e in entries if e["status"] != int(Status.PLAN_TO_WATCH)}
    assert not on_list & {it["anime_id"] for it in payload["items"]}
    assert all(it["reason"] for it in payload["items"])
    assert payload["stats"]["ranker"] is True


def test_recommend_command_private_list(demo, capsys, monkeypatch):
    from animerec.mal_api import PrivateList

    workdir, _ = demo
    monkeypatch.setattr(
        "animerec.mal_api.MalClient.from_config",
        classmethod(lambda cls, cfg, **kw: FakeClient(exc=PrivateList("private"))),
    )
    code = cli.main(["-q", *_on(workdir), "recommend", "someone"])
    assert code == 0
    out = capsys.readouterr().out
    assert "fallback: private list" in out


def test_missing_inputs_give_a_clean_error(tmp_path, capsys):
    code = cli.main(["-q", "--root", str(tmp_path), "build-features"])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def _demo_cfg(workdir: Path):
    return cli.load_config(workdir / cli.DEMO_CONFIG_NAME, root=workdir)


def test_serving_sources_match_ranker_training(demo):
    """Regression: serving fed the ranker live-catalogue seasonal popularity, an unfitted
    FranchiseNext (global mean 7.0) and two-tower-vector content scores, none of which match
    the sources the ranker was trained on."""
    import copy

    import numpy as np
    import scipy.sparse as sp

    from animerec.serve import Pipeline

    workdir, _ = demo
    cfg = _demo_cfg(workdir)
    split = cli._load_split(cfg)
    offline = cli.build_offline_models(cfg, split, ["seasonal_popular", "franchise_next", "content"])
    pipe = Pipeline.load(cfg)
    assert pipe.ranker is not None
    np.testing.assert_array_equal(pipe.sources["seasonal_popular"].item_scores, offline["seasonal_popular"].item_scores)
    assert pipe.sources["franchise_next"].global_mean == pytest.approx(split.meta["global_mean"])
    hs = split.histories("test")[:50]
    np.testing.assert_array_equal(pipe.sources["franchise_next"].score(hs), offline["franchise_next"].score(hs))
    # the fallback still uses live popularity (no ranker there)
    assert pipe.fallback_sources["seasonal_popular"] is not pipe.sources["seasonal_popular"]

    with_content = copy.deepcopy(cfg)
    with_content.root = cfg.root
    with_content["candidates"]["sources"] = [*cfg["candidates"]["sources"], "content"]
    pipe = Pipeline.load(with_content)
    assert (workdir / "artifacts/item_vectors.npy").exists()
    assert sp.issparse(pipe.sources["content"].vectors)  # item features, as in training
    np.testing.assert_allclose(pipe.sources["content"].score(hs), offline["content"].score(hs), atol=1e-6)


def test_artifacts_record_their_split(demo):
    workdir, _ = demo
    prov = json.loads((workdir / "artifacts" / cli.PROVENANCE_FILE).read_text(encoding="utf-8"))
    assert {"item_features", "itemknn", "ease", "two_tower", "ranker"} <= set(prov)
    assert all(p["cold_seasons"] == 0 for p in prov.values())


def test_evaluate_refuses_a_split_the_artifacts_were_not_trained_on(demo, capsys):
    """Regression: `evaluate --split split_cold4` silently scored artifacts that had seen the cold items."""
    workdir, _ = demo
    cold_dir = workdir / "data/processed/split_cold4"
    assert (cold_dir / "meta.json").exists()
    code = cli.main(["-q", *_on(workdir), "evaluate", "--split", str(cold_dir), "--models", "ease"])
    assert code == 1
    assert "--cold-seasons" in capsys.readouterr().err
    # popularity is refitted from whatever split it is given: still allowed
    assert cli.main(["-q", *_on(workdir), "evaluate", "--split", str(cold_dir), "--models", "most_popular"]) == 0


def test_evaluate_cold_never_overwrites_the_main_split(demo, capsys):
    """Regression: `evaluate --split <main split> --cold-seasons N` rebuilt the cold split over it."""
    workdir, _ = demo
    main_split = workdir / "data/processed/split"
    before = (main_split / "meta.json").read_text(encoding="utf-8")
    code = cli.main(["-q", *_on(workdir), "evaluate", "--split", str(main_split), "--cold-seasons", "4"])
    assert code == 1 and "main split" in capsys.readouterr().err
    assert (main_split / "meta.json").read_text(encoding="utf-8") == before
    other = workdir / "data/processed/split_cold4"
    code = cli.main(["-q", *_on(workdir), "evaluate", "--split", str(other), "--cold-seasons", "2"])
    assert code == 1 and "cold_seasons=4" in capsys.readouterr().err


def test_two_tower_validates_on_ranker_validation_users_only(demo):
    """Regression: the two-tower early-stopped on the whole ranker fold, whose labels the ranker trains on."""
    import numpy as np

    from animerec.ranker import validation_users

    workdir, _ = demo
    cfg = _demo_cfg(workdir)
    split = cli._load_split(cfg)
    val_h, val_t = cli.two_tower_validation(cfg, split)
    all_keys = np.array([h.user_key for h in split.histories("ranker")])
    held = set(all_keys[validation_users(all_keys, cfg)].tolist())
    assert val_h and {h.user_key for h in val_h} == held
    assert set(val_t["user_key"]) <= held
    assert len(held) < len(all_keys)
