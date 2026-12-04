"""Stage `evaluate` (prompt §2.6, §2.7, D92): nested stratified CV for each (detector, generator); the
datasets of a generator are pooled for tuning and training, metrics are per (generator, dataset)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from loguru import logger

from hbench.config import ExperimentCfg
from hbench.cv import outer_folds, run_outer_fold
from hbench.io import write_parquet_atomic
from hbench.keys import stable_hash
from hbench.metrics import compute_metrics
from hbench.paths import RunPaths
from hbench.pool.registry import get_detector, resolve_grid
from hbench.pool.writer import read_features
from hbench.seeding import set_all_seeds


def cell_labels(paths: RunPaths, g: str, d: str) -> pd.DataFrame:
    lab = pd.read_parquet(paths.labels(g, d))
    lab = lab[(lab["status"] == "kept") & ~lab["empty_answer"]]
    return lab.sort_values("sample_id").reset_index(drop=True)


def labels_hash(lab: pd.DataFrame) -> str:
    return stable_hash([[s, int(y)] for s, y in zip(lab["sample_id"], lab["y"])])


def cell_folds(cfg: ExperimentCfg, paths: RunPaths, g: str, d: str, lab: pd.DataFrame) -> pd.DataFrame:
    """Outer folds of the cell, made once per label set and shared by all detectors (paired design).
    If the labels change (e.g. a judge is re-run), the folds are rebuilt (D53)."""
    p = paths.folds(g, d)
    lh = labels_hash(lab)
    if p.exists():
        f = pd.read_parquet(p)
        if "labels_hash" in f and (f["labels_hash"] == lh).all():
            return f
        logger.info(f"evaluate: labels of {g}/{d} changed; rebuilding the outer folds")
    y = lab["y"].astype(int).to_numpy()
    rows = []
    for b in range(cfg.cv.repeats):
        fold = outer_folds(y, cfg.cv.outer_folds, cfg.seed, b, where=f"{g}/{d} repeat {b}")
        rows.append(pd.DataFrame({"sample_id": lab["sample_id"], "repeat": b, "fold": fold, "labels_hash": lh}))
    f = pd.concat(rows, ignore_index=True)
    write_parquet_atomic(f, p)
    return f


def _metrics_current(path, lh: str, gh: str) -> bool:
    """Done if computed on the same labels and, for files that record it (D93), with the same grid."""
    m = pd.read_parquet(path)
    if "labels_hash" not in m or not bool((m["labels_hash"] == lh).all()):
        return False
    return "grid_hash" not in m or bool((m["grid_hash"] == gh).all())


def grid_hash(default_grid: dict, override: dict) -> str:
    """The detector's hyperparameter grid as configured: registry default updated by the config."""
    return stable_hash(["grid-v1", {**default_grid, **override}])


def pooled_hash(cell_hashes: list[str]) -> str:
    """Identifies the pooled training set of one generator (D92): the labels of all its cells. Metrics
    written under per-cell tuning carry a per-cell hash, so they are recomputed."""
    return stable_hash(["pooled-v1", cell_hashes])


def selected(name: str, detectors: list[str] | None, only: str) -> bool:
    """`only`: "all", or "cpu" / "gpu" to split the detectors between CPU and GPU jobs (DetectorSpec.gpu, D102)."""
    if detectors and name not in detectors:
        return False
    if only not in ("all", "cpu", "gpu"):
        raise ValueError(f"evaluate: --only must be all, cpu or gpu, not {only!r}")
    return only == "all" or get_detector(name).gpu == (only == "gpu")


def run(
    cfg: ExperimentCfg, detectors: list[str] | None = None, generators: list[str] | None = None, datasets: list[str] | None = None,
    only: str = "all",
) -> None:
    """Pooled tuning and training (D92). For each generator and outer fold f, one classifier is tuned
    (inner CV, stratified by dataset × label), thresholded (τ from the pooled inner out-of-fold
    scores) and trained on the training parts of all datasets together, then scored on the fold-f
    test part of each dataset. Metrics are computed per dataset (cell). Outer folds stay per cell
    (D53), so every test sample is outside the pooled training set of its fold."""
    if datasets and set(datasets) != {d.name for d in cfg.datasets}:
        raise ValueError("evaluate: tuning and training pool all datasets of a generator (D92); --dataset cannot select a subset")
    paths = RunPaths(cfg)
    for g in cfg.generators:
        if generators and g.name not in generators:
            continue
        cells = []
        for d in cfg.datasets:
            lab = cell_labels(paths, g.name, d.name)
            cells.append((d.name, lab, cell_folds(cfg, paths, g.name, d.name, lab)))
        ph = pooled_hash([labels_hash(lab) for _, lab, _ in cells])
        y = np.concatenate([lab["y"].astype(int).to_numpy() for _, lab, _ in cells])
        ds = np.concatenate([np.full(len(lab), k) for k, (_, lab, _) in enumerate(cells)])
        strata = ds * 2 + y  # inner folds stratified by dataset × label
        for det in cfg.detectors:
            if not selected(det.name, detectors, only):
                continue
            mpaths = [paths.metrics(det.name, g.name, dn) for dn, _, _ in cells]
            spec = get_detector(det.name)
            gh = grid_hash(dict(spec.default_grid), dict(det.grid))
            if all(p.exists() and _metrics_current(p, ph, gh) for p in mpaths):
                logger.info(f"evaluate: {det.name} on {g.name} already done")
                continue
            ex = spec.extractor()
            parts = []
            for dn, lab, _ in cells:
                X_all, _, sids = read_features(paths.features(g.name, dn) / ex.name)
                pos = {s: i for i, s in enumerate(sids)}
                missing = [s for s in lab["sample_id"] if s not in pos]
                if missing:
                    raise RuntimeError(f"{det.name}: {len(missing)} labelled samples of {g.name}/{dn} have no features, e.g. {missing[:3]}")
                parts.append(X_all[[pos[s] for s in lab["sample_id"]]])
            X = np.concatenate(parts)
            grid = resolve_grid(spec, det.grid, n_layers=X.shape[1] if X.ndim > 1 else None, X=X)
            fixed = dict(det.params)

            def make_clf(**hp):
                return spec.classifier(**fixed, **hp, seed=cfg.seed)

            n_jobs = cfg.cv.n_jobs
            if spec.max_jobs is not None and (n_jobs < 0 or n_jobs > spec.max_jobs):
                n_jobs = spec.max_jobs  # memory cap of this detector (D96); results do not depend on it
            mrows = {dn: [] for dn, _, _ in cells}
            prows = {dn: [] for dn, _, _ in cells}
            for b in range(cfg.cv.repeats):
                fb = np.concatenate([f[f["repeat"] == b].set_index("sample_id").loc[lab["sample_id"], "fold"].to_numpy() for _, lab, f in cells])
                for f in range(cfg.cv.outer_folds):
                    set_all_seeds(cfg.seed)
                    tr, te = np.where(fb != f)[0], np.where(fb == f)[0]
                    where = f"{det.name} on {g.name} (pooled) repeat {b} fold {f}"
                    r = run_outer_fold(X, y, tr, te, make_clf, grid, cfg.cv.inner_folds, cfg.seed + 1000 * b + f, cfg.cv.max_threshold_candidates,
                                       where, n_jobs=n_jobs, strata=strata)
                    for k, (dn, lab, _) in enumerate(cells):
                        sel = ds[te] == k
                        te_k, sc_k = te[sel], r.scores[sel]
                        metrics, flags = compute_metrics(y[te_k], sc_k, r.tau)
                        mrows[dn].append({
                            "detector": det.name, "generator": g.name, "dataset": dn, "repeat": b, "fold": f,
                            "n_train": len(tr), "n_test": len(te_k), "labels_hash": ph, "grid_hash": gh, "tuning": "pooled",
                            "params": json.dumps(r.params), "inner_auroc": r.inner_auroc, "tau": r.tau, "inner_mcc": r.inner_mcc,
                            **metrics, "flags": flags,
                        })
                        off = int(np.flatnonzero(ds == k)[0])  # position of this cell's first sample in the pooled arrays
                        prows[dn].append(pd.DataFrame({"sample_id": lab["sample_id"].iloc[te_k - off].values, "repeat": b, "fold": f,
                                                       "y": y[te_k], "score": sc_k, "pred": (sc_k >= r.tau).astype(int)}))
            for (dn, _, _), mp in zip(cells, mpaths):
                write_parquet_atomic(pd.concat(prows[dn], ignore_index=True), paths.predictions(det.name, g.name, dn))
                write_parquet_atomic(pd.DataFrame(mrows[dn]), mp)  # written last: marks the cell as done
                m = pd.DataFrame(mrows[dn])
                logger.info(f"evaluate: {det.name} on {g.name}/{dn} (pooled): AUROC {m['auroc'].mean():.3f} ± {m['auroc'].std():.3f}, MCC {m['mcc'].mean():.3f}")
