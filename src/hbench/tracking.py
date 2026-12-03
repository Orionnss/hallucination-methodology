"""Weights & Biases logging of finished runs (D99). Nothing is recomputed: everything comes from disk.

One W&B run per (run_id, labelling method), with a deterministic ID, so logging the same run again
updates it instead of creating a duplicate. It carries:
- config: the resolved experiment config, plus seed, n, labelling method and the git commit of the report;
- summary: per detector, the mean over cells of each metric (`auroc/<detector>`, …), for charts across runs;
- table `metrics_by_cell`: detector × generator × dataset, mean and std over the outer folds of every metric;
- artifact `<run_id>-data` (type run-data): everything of the run directory that does not depend on the
  labelling (samples, generations, votes, BLEURT scores, provenance, …), shared by all labelling methods;
- artifact `<run_id>-<method>` (type results): labels, folds, metrics, predictions and report of the method.
Features are never uploaded. W&B deduplicates identical artifact contents, so a re-log adds no version.

A `seeds` output directory and an analysis directory (figures, tables) are logged the same way, as runs of
job type "seeds" and "analysis". The key comes from ~/.netrc; `mode="online"` is passed explicitly because
importing CHARM sets WANDB_MODE=disabled (pool/methods/charm, D71).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

from hbench.config import ExperimentCfg
from hbench.paths import RunPaths

NEVER = {"features"}  # never uploaded
LABEL_DIRS = ("labels", "folds", "metrics", "predictions", "report")  # depend on the labelling method
METRIC_COLS = ("auroc", "mcc", "accuracy", "precision", "recall", "f1", "wacc")
IMAGE_EXT = {".png", ".jpg", ".jpeg"}  # also shown as W&B media; PDFs and the rest go in the artifact only


def _wandb():
    import wandb  # imported late: only needed when logging

    return wandb


def _run_id(*parts: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", "-".join(parts)).strip("-")[:128]


def _set_dirs(base: Path) -> None:
    """Keep W&B's local files out of HOME (full on MeluXina); respect values already set."""
    d = base / ".wandb"
    for var, sub in (("WANDB_DIR", ""), ("WANDB_CACHE_DIR", "cache"), ("WANDB_DATA_DIR", "data"), ("WANDB_ARTIFACT_DIR", "artifacts")):
        if var not in os.environ:
            (d / sub).mkdir(parents=True, exist_ok=True)
            os.environ[var] = str(d / sub)


def _files(root: Path, exclude_top: set[str]) -> list[Path]:
    """All files under root, skipping the top-level entries in exclude_top and hidden files."""
    out = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if not p.is_file() or rel.parts[0] in exclude_top or any(x.startswith(".") for x in rel.parts):
            continue
        out.append(p)
    return out


def data_files(cfg: ExperimentCfg) -> list[Path]:
    """Files of the run that do not depend on the labelling method (features excluded)."""
    return _files(cfg.run_dir, NEVER | {"labelsets", *LABEL_DIRS})


def result_files(cfg: ExperimentCfg) -> list[Path]:
    """Files of this labelling method: labels, folds, metrics, predictions, report."""
    root = RunPaths(cfg).label_root
    return [p for d in LABEL_DIRS if (root / d).is_dir() for p in _files(root / d, set())]


def metrics_by_cell(cfg: ExperimentCfg) -> pd.DataFrame:
    """Mean and std over the outer folds, per detector × generator × dataset, of every metric file on disk."""
    files = sorted((RunPaths(cfg).label_root / "metrics").glob("*/*/*.parquet"))
    if not files:
        return pd.DataFrame()
    m = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    cols = [c for c in METRIC_COLS if c in m]
    g = m.groupby(["detector", "generator", "dataset"])[cols]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(g.size().rename("n_folds")).reset_index()
    return out


def _report_commit(cfg: ExperimentCfg) -> str | None:
    prov = sorted((cfg.run_dir / "provenance").glob("report-*.json"))
    for p in reversed(prov):
        try:
            return json.loads(p.read_text())["git"]["commit"] or None
        except (KeyError, ValueError):
            continue
    return None


def _artifact(wandb, name: str, type_: str, root: Path, files: list[Path], metadata: dict[str, Any]):
    art = wandb.Artifact(name, type=type_, metadata=metadata)
    for f in files:
        # immutable + skip_cache: uploaded from where they are, no copy in the cache
        art.add_file(str(f), name=str(f.relative_to(root)), skip_cache=True, policy="immutable")
    return art


def _init(wandb, cfg: ExperimentCfg, **kw):
    t = cfg.tracking
    return wandb.init(entity=t.entity, project=t.project, mode="online", resume="allow", **kw)


def log_run(cfg: ExperimentCfg) -> str:
    """Log one run (one labelling method). Returns the W&B run ID."""
    wandb = _wandb()
    _set_dirs(Path(cfg.output_dir))
    method = cfg.labelling.method
    rid = _run_id(cfg.run_id, method)
    meta = {"run_id": cfg.run_id, "seed": cfg.seed, "n": cfg.n, "labelling": method, "git_commit": _report_commit(cfg)}
    run = _init(
        wandb, cfg, id=rid, name=cfg.run_id if method == "judges" else f"{cfg.run_id} [{method}]",
        group=f"n{cfg.n}-{method}", job_type="run", tags=[method, f"n{cfg.n}", f"seed{cfg.seed}"],
        config={**cfg.model_dump(mode="json"), **{f"meta/{k}": v for k, v in meta.items()}},
        dir=os.environ["WANDB_DIR"],
    )
    try:
        cells = metrics_by_cell(cfg)
        if not cells.empty:
            run.log({"metrics_by_cell": wandb.Table(dataframe=cells)})
            means = cells.groupby("detector")[[c for c in cells if c.endswith("_mean")]].mean()
            for det, row in means.iterrows():
                for col, v in row.items():
                    run.summary[f"{col.removesuffix('_mean')}/{det}"] = float(v)
        root = cfg.run_dir
        run.log_artifact(_artifact(wandb, _run_id(cfg.run_id, "data"), "run-data", root, data_files(cfg), meta))
        res_root = RunPaths(cfg).label_root
        run.log_artifact(_artifact(wandb, rid, "results", res_root, result_files(cfg), meta))
    finally:
        run.finish()
    return rid


def log_seeds(cfgs: list[ExperimentCfg], out: Path) -> str:
    """Log the output directory of the `seeds` stage (mean ± std over seeds)."""
    wandb = _wandb()
    first = min(cfgs, key=lambda c: c.seed)
    _set_dirs(Path(first.output_dir))
    method = first.labelling.method
    rid = _run_id("seeds", out.name)
    meta = {"runs": [c.run_id for c in sorted(cfgs, key=lambda c: c.seed)], "seeds": sorted(c.seed for c in cfgs),
            "n": first.n, "labelling": method}
    run = _init(wandb, first, id=rid, name=out.name, group=f"n{first.n}-{method}", job_type="seeds",
                tags=[method, f"n{first.n}", "seeds"], config=meta, dir=os.environ["WANDB_DIR"])
    try:
        table = out / "tables" / "mean_std_over_seeds.csv"
        if table.exists():
            agg = pd.read_csv(table)
            run.log({"mean_std_over_seeds": wandb.Table(dataframe=agg)})
            overall = agg[(agg["generator"] == "all cells") & (agg["dataset"] == "mean")]
            for r in overall.itertuples():
                run.summary[f"{r.metric}/{r.detector}"] = float(r.mean)
                run.summary[f"{r.metric}_std/{r.detector}"] = float(r.std)
        run.log_artifact(_artifact(wandb, rid, "seeds", out, _files(out, set()), meta))
    finally:
        run.finish()
    return rid


def log_plots(directory: str | Path, name: str | None = None) -> str | None:
    """For the analysis scripts (outputs/<name>/): log their directory to W&B after the figures are
    written (D101). HBENCH_WANDB=0 skips it (offline work)."""
    if os.environ.get("HBENCH_WANDB") == "0":
        return None
    d = Path(directory).resolve()
    rid = log_analysis(d, name or d.name)
    print(f"W&B run {rid} (project hbench)")
    return rid


def log_analysis(directory: Path, name: str, cfg: ExperimentCfg | None = None) -> str:
    """Log an analysis directory (outputs/<name>/): every file as an artifact, images also as media."""
    wandb = _wandb()
    directory = Path(directory)
    _set_dirs(Path(cfg.output_dir) if cfg else directory)
    t = cfg.tracking if cfg else None
    rid = _run_id("analysis", name)
    run = wandb.init(entity=t.entity if t else None, project=t.project if t else "hbench", mode="online", resume="allow",
                     id=rid, name=name, group="analysis", job_type="analysis", tags=["analysis"], dir=os.environ["WANDB_DIR"])
    try:
        files = _files(directory, set())
        pics = [f for f in files if f.suffix.lower() in IMAGE_EXT]
        try:
            images = {str(f.relative_to(directory)): wandb.Image(str(f)) for f in pics}
        except Exception as e:  # wandb.Image needs Pillow; the files still go in the artifact
            print(f"W&B: figures not shown as media ({e}); they are in the artifact")
            images = {}
        if images:
            run.log(images)
        run.log_artifact(_artifact(wandb, rid, "analysis", directory, files, {"source": str(directory)}))
    finally:
        run.finish()
    return rid
