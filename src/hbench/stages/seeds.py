"""Stage `seeds` (D91): the same experiment run with several seeds (one config and run directory per
seed, identical except `seed` and `run_id`) → one table of mean ± std over the seeds.

The seed sets the sampled questions, hence the generations, labels and features, and the CV folds and
classifier seeds. For each run, a detector's score in a cell is the mean over its outer folds (the
number in the run's own report); the table gives the mean and the sample standard deviation (ddof = 1)
of that score over the seeds, per cell and for the mean over the cells. Descriptive: no tests across
seeds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from hbench.config import ExperimentCfg
from hbench.metrics import METRICS
from hbench.paths import RunPaths
from hbench.stages.report import (
    METRIC_NAMES, TEST_METRICS, cell_columns, detector_groups, load_metrics, order_by_group, to_latex_booktabs, to_markdown,
)

MEAN_COL = ("all cells", "mean")


def check_same_experiment(cfgs: list[ExperimentCfg]) -> None:
    """The runs must differ only in seed and run_id."""
    seeds = [c.seed for c in cfgs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds: duplicate seeds {seeds}")
    if len({c.run_id for c in cfgs}) != len(cfgs):
        raise ValueError("seeds: duplicate run_id")
    ref = cfgs[0].model_dump(mode="json", exclude={"seed", "run_id"})
    for c in cfgs[1:]:
        if c.model_dump(mode="json", exclude={"seed", "run_id"}) != ref:
            raise ValueError(f"seeds: {c.run_id} differs from {cfgs[0].run_id} in more than seed and run_id")


def per_seed(cfgs: list[ExperimentCfg]) -> pd.DataFrame:
    """Tidy: seed, detector, generator, dataset, metric, value (mean over the outer folds of that run)."""
    frames = []
    for c in cfgs:
        m = load_metrics(c, RunPaths(c))
        cell = m.groupby(["detector", "generator", "dataset"])[list(METRICS)].mean().reset_index()
        long = cell.melt(id_vars=["detector", "generator", "dataset"], var_name="metric", value_name="value")
        long.insert(0, "seed", c.seed)
        frames.append(long)
    return pd.concat(frames, ignore_index=True)


def across_seeds(ps: pd.DataFrame) -> pd.DataFrame:
    """Tidy: detector, generator, dataset, metric, mean, std, n_seeds; plus the mean over the cells
    (computed per seed first, then mean ± std over the seeds) with generator = "all cells"."""
    over_cells = ps.groupby(["seed", "detector", "metric"])["value"].mean().reset_index()
    over_cells["generator"], over_cells["dataset"] = MEAN_COL
    both = pd.concat([ps, over_cells[ps.columns]], ignore_index=True)
    agg = both.groupby(["detector", "generator", "dataset", "metric"])["value"].agg(["mean", "std", "count"]).reset_index()
    return agg.rename(columns={"count": "n_seeds"})


def wide(agg: pd.DataFrame, metric: str, detectors: list[str], cols: list[tuple[str, str]], bold: str) -> pd.DataFrame:
    a = agg[agg["metric"] == metric]
    out = pd.DataFrame(index=detectors, columns=pd.MultiIndex.from_tuples(cols, names=["generator", "dataset"]), dtype=object)
    for (g, d), c in a.groupby(["generator", "dataset"]):
        c = c[c["detector"].isin(detectors)]
        if c.empty or (g, d) not in cols:
            continue
        best = c["mean"].max()
        for _, r in c.iterrows():
            s = f"{r['mean']:.3f} ± {r['std']:.3f}"
            out.loc[r["detector"], (g, d)] = bold.format(s) if np.isclose(r["mean"], best) else s
    return out


def run(cfgs: list[ExperimentCfg], out: Path) -> Path:
    check_same_experiment(cfgs)
    cfgs = sorted(cfgs, key=lambda c: c.seed)
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    ps = per_seed(cfgs)
    ps.to_csv(tables / "per_seed.csv", index=False)
    agg = across_seeds(ps)
    agg.to_csv(tables / "mean_std_over_seeds.csv", index=False)

    groups = detector_groups(cfgs[0])
    names = [d.name for d in cfgs[0].detectors]
    sections = [("main", [d for d in names if groups[d] not in ("cross", "tuned")]),
                ("cross", [d for d in names if groups[d] == "cross"]),
                ("tuned", [d for d in names if groups[d] == "tuned"])]
    cols = cell_columns(cfgs[0]) + [MEAN_COL]
    titles = {"main": "Detectors", "cross": "Feature × classifier grid, published classifier settings (off-diagonal; the diagonal is the main detectors)",
              "tuned": "Feature × classifier grid, tuned classifiers (and charm+tuned, D96)"}
    seeds = [c.seed for c in cfgs]
    s = [f"# Results over {len(cfgs)} seeds", "",
         f"- Runs: {', '.join(f'`{c.run_id}` (seed {c.seed})' for c in cfgs)}",
         f"- Per run and cell, a detector's score is the mean over its {cfgs[0].cv.outer_folds} outer folds. "
         f"Table entries: mean ± standard deviation (ddof = 1) of that score over the seeds {seeds}. "
         "The last column averages the cells within each seed first. Best mean per column in bold. Descriptive: no tests across seeds.",
         "- The seed changes the sampled questions (hence generations, labels and features), the CV folds and the classifier seeds.", ""]
    for metric in METRICS:
        s += [f"## {METRIC_NAMES[metric]}", ""]
        for key, dets in sections:
            if not dets:
                continue
            dets = order_by_group(dets, groups) if key == "main" else dets
            md = to_markdown(wide(agg, metric, dets, cols, "**{}**"), groups if key == "main" else None)
            s += [f"### {titles[key]}", "", md.replace("| all cells / mean |", "| mean over cells |"), ""]
            if metric in TEST_METRICS:
                (tables / f"{metric}_{key}.tex").write_text(to_latex_booktabs(
                    wide(agg, metric, dets, cols, r"\textbf{{{}}}"),
                    f"{METRIC_NAMES[metric]}, mean ± std over {len(cfgs)} seeds ({titles[key]})", f"tab:seeds_{metric}_{key}",
                    groups if key == "main" else None))
    (out / "summary.md").write_text("\n".join(s))
    logger.info(f"seeds: {len(cfgs)} runs → {out}")
    return out
