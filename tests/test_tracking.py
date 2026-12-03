"""W&B tracking (D99), with a fake wandb module: no network, no key."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from hbench.config import load_config
from hbench.metrics import METRICS

ROOT = Path(__file__).resolve().parents[1]


class FakeRun:
    def __init__(self, store, kw):
        self.store, self.kw, self.summary, self.logged, self.artifacts, self.finished = store, kw, {}, [], [], False
        store["runs"].append(self)

    def log(self, d):
        self.logged.append(d)

    def log_artifact(self, art):
        self.artifacts.append(art)

    def finish(self):
        self.finished = True


class FakeArtifact:
    def __init__(self, name, type, metadata=None):
        self.name, self.type, self.metadata, self.files = name, type, metadata, {}

    def add_file(self, local_path, name=None, skip_cache=False, policy="mutable"):
        assert skip_cache and policy == "immutable"
        self.files[name] = local_path


@pytest.fixture
def fake_wandb(monkeypatch, tmp_path):
    store = {"runs": []}
    mod = types.ModuleType("wandb")
    mod.init = lambda **kw: FakeRun(store, kw)
    mod.Artifact = FakeArtifact
    mod.Table = lambda dataframe: ("table", dataframe)
    mod.Image = lambda path: ("image", path)
    monkeypatch.setitem(sys.modules, "wandb", mod)
    for v in ("WANDB_DIR", "WANDB_CACHE_DIR", "WANDB_DATA_DIR", "WANDB_ARTIFACT_DIR"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("WANDB_MODE", "disabled")  # as after importing CHARM: must not stop the logging
    return store


def _touch(p: Path, text: str = "x") -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _metrics(root: Path, cfg, dets=("lapeigvals", "icr_probe")) -> None:
    for i, det in enumerate(dets):
        for g in cfg.generators:
            for d in cfg.datasets:
                rows = [{"detector": det, "generator": g.name, "dataset": d.name, "repeat": 0, "fold": f, "labels_hash": "h",
                         **{m: 0.6 + 0.1 * i + 0.01 * f for m in METRICS}} for f in range(5)]
                p = root / "metrics" / det / g.name / f"{d.name}.parquet"
                p.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_parquet(p)


@pytest.fixture
def run(tmp_path):
    cfg = load_config(ROOT / "configs" / "full.yaml").model_copy(update={"output_dir": str(tmp_path / "runs")})
    r = cfg.run_dir
    for f in ("features/gemma-3-12b-it/triviaqa/lapeigvals.h5", "samples/triviaqa.parquet",
              "generations/gemma-3-12b-it/triviaqa/part-0.parquet", "votes/j/g/d/part-0.parquet",
              "bleurt_scores/g/d.parquet", "superseded_D93/x.parquet",
              "labels/g/d.parquet", "folds/g/d.parquet", "predictions/lapeigvals/g/d.parquet", "report/summary.md",
              "labelsets/bleurt/labels/g/d.parquet", "labelsets/bleurt/report/summary.md", ".hidden"):
        _touch(r / f)
    _touch(r / "provenance" / "report-20261201T000000Z.json", json.dumps({"git": {"commit": "abc123", "dirty": False}}))
    _metrics(r, cfg)
    _metrics(r / "labelsets" / "bleurt", cfg, dets=("lapeigvals",))
    return cfg


def test_log_run_judges(fake_wandb, run):
    from hbench.tracking import log_run

    assert log_run(run) == "full_001-judges"
    (r,) = fake_wandb["runs"]
    assert r.kw["mode"] == "online" and r.kw["resume"] == "allow" and r.kw["id"] == "full_001-judges"
    assert r.kw["name"] == "full_001" and r.kw["group"] == "n1000-judges" and r.kw["job_type"] == "run"
    assert r.kw["config"]["meta/git_commit"] == "abc123" and r.kw["config"]["seed"] == 0
    assert r.finished
    data, res = r.artifacts
    assert (data.name, data.type, res.name, res.type) == ("full_001-data", "run-data", "full_001-judges", "results")
    # features, labelsets, label-dependent dirs and hidden files are not in the data artifact
    assert not any(k.startswith(("features", "labelsets", "labels/", "metrics", "report", "predictions", "folds", ".")) for k in data.files)
    assert {"samples/triviaqa.parquet", "generations/gemma-3-12b-it/triviaqa/part-0.parquet", "votes/j/g/d/part-0.parquet",
            "bleurt_scores/g/d.parquet", "superseded_D93/x.parquet", "provenance/report-20261201T000000Z.json"} <= set(data.files)
    assert "report/summary.md" in res.files and "predictions/lapeigvals/g/d.parquet" in res.files
    assert not any(k.startswith(("features", "labelsets", "samples")) for k in res.files)
    # summary: mean over cells and folds per detector
    assert r.summary["auroc/lapeigvals"] == pytest.approx(0.62)
    assert r.summary["auroc/icr_probe"] == pytest.approx(0.72)
    (table,) = [d["metrics_by_cell"][1] for d in r.logged if "metrics_by_cell" in d]
    assert len(table) == 2 * len(run.generators) * len(run.datasets) and set(table["n_folds"]) == {5}
    # W&B files stay under the output dir, not HOME
    assert Path(r.kw["dir"]).is_relative_to(Path(run.output_dir))


def test_log_run_labelset(fake_wandb, run):
    from hbench.tracking import log_run

    cfg = run.model_copy(update={"labelling": run.labelling.model_copy(update={"method": "bleurt"})})
    assert log_run(cfg) == "full_001-bleurt"
    (r,) = fake_wandb["runs"]
    assert r.kw["name"] == "full_001 [bleurt]" and r.kw["group"] == "n1000-bleurt"
    data, res = r.artifacts
    assert data.name == "full_001-data"  # the same shared artifact as the judge run
    assert set(res.files) == {"labels/g/d.parquet", "report/summary.md",
                              *[f"metrics/lapeigvals/{g.name}/{d.name}.parquet" for g in cfg.generators for d in cfg.datasets]}
    assert set(r.summary) == {f"{m}/lapeigvals" for m in METRICS}


def test_log_seeds(fake_wandb, run, tmp_path):
    from hbench.tracking import log_seeds

    out = tmp_path / "runs" / "full_001_seeds"
    _touch(out / "summary.md")
    (out / "tables").mkdir()
    pd.DataFrame([{"detector": "lapeigvals", "generator": "all cells", "dataset": "mean", "metric": "auroc", "mean": 0.7, "std": 0.01, "n_seeds": 5},
                  {"detector": "lapeigvals", "generator": "g", "dataset": "d", "metric": "auroc", "mean": 0.6, "std": 0.02, "n_seeds": 5}]
                 ).to_csv(out / "tables" / "mean_std_over_seeds.csv", index=False)
    cfgs = [run, run.model_copy(update={"seed": 1, "run_id": "full_001_seed1"})]
    assert log_seeds(cfgs, out) == "seeds-full_001_seeds"
    (r,) = fake_wandb["runs"]
    assert r.kw["job_type"] == "seeds" and r.kw["config"]["runs"] == ["full_001", "full_001_seed1"]
    assert r.summary == {"auroc/lapeigvals": 0.7, "auroc_std/lapeigvals": 0.01}
    assert set(r.artifacts[0].files) == {"summary.md", "tables/mean_std_over_seeds.csv"}


def test_log_analysis(fake_wandb, tmp_path):
    from hbench.tracking import log_analysis

    d = tmp_path / "ranking_impact"
    for f in ("plots/rank_bump.png", "plots/rank_bump.pdf", "analyse.py", "auroc_long.parquet"):
        _touch(d / f)
    assert log_analysis(d, "ranking_impact") == "analysis-ranking_impact"
    (r,) = fake_wandb["runs"]
    assert r.kw["job_type"] == "analysis"
    assert set(r.logged[0]) == {"plots/rank_bump.png"}
    assert set(r.artifacts[0].files) == {"plots/rank_bump.png", "plots/rank_bump.pdf", "analyse.py", "auroc_long.parquet"}


def test_log_plots(fake_wandb, tmp_path, monkeypatch):
    from hbench.tracking import log_plots

    d = tmp_path / "question_type"
    _touch(d / "plots" / "a.png")
    monkeypatch.setenv("HBENCH_WANDB", "0")
    assert log_plots(d) is None and fake_wandb["runs"] == []
    monkeypatch.delenv("HBENCH_WANDB")
    assert log_plots(d) == "analysis-question_type"
    (r,) = fake_wandb["runs"]
    assert set(r.artifacts[0].files) == {"plots/a.png"}


def test_tracking_default_off_but_every_config_enables_it():
    from hbench.config import TrackingCfg

    assert TrackingCfg().enabled is False and TrackingCfg().project == "hbench" and TrackingCfg().entity is None
    # D100: every run logs automatically (the example is a template that does not validate).
    for f in sorted(p for p in (ROOT / "configs").glob("*.yaml") if p.name != "experiment.example.yaml"):
        t = load_config(f).tracking
        assert t.enabled and t.project == "hbench", f.name
