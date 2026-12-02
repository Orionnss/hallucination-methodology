"""Rescore the saved out-of-fold predictions against every labelling. Nothing is retrained.

For each n = 1000 run (seeds 0–4), training labelling (judges: predictions/; BLEURT:
labelsets/bleurt/predictions/), detector, generator and dataset: AUROC per outer fold against the
labels of each evaluation labelling (judges, BLEURT, containment, exact match), on the fold's test
answers that this labelling labels (status kept, non-empty answer); then the mean over folds, as in
the reports. Also AUROC on the human-annotated answers (seed 0 only; see tools/annotate.py).

Writes auroc_long.parquet (one row per seed × train × eval × detector × cell) and
auroc_human.parquet next to this script. Reads ~1,200 small files: run it on a compute node.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RUNS = Path("/project/home/p201468/u101970-halluc/hbench/runs")
SEEDS = {0: "full_001", 1: "full_001_seed1", 2: "full_001_seed2", 3: "full_001_seed3", 4: "full_001_seed4"}
GENS = ["gemma-3-12b-it", "qwen3-14b"]
DATASETS = ["triviaqa", "nq_open", "squad_v2"]
EVAL = ["judges", "bleurt", "contains", "exact_match"]
HERE = Path(__file__).resolve().parent
HUMAN = HERE.parent / "human_annotation" / "annotations.csv"


def labels(run: Path, method: str, g: str, d: str) -> pd.Series:
    """y (1 = hallucination) by sample_id, answers this labelling labels."""
    p = run / ("labels" if method == "judges" else f"labelsets/{method}/labels") / g / f"{d}.parquet"
    x = pd.read_parquet(p, columns=["sample_id", "y", "status", "empty_answer"])
    x = x[(x["status"] == "kept") & ~x["empty_answer"]]
    return x.set_index("sample_id")["y"].astype(int)


def fold_auroc(pred: pd.DataFrame, y: pd.Series) -> tuple[float, int]:
    """Mean over outer folds of the AUROC of `score` against y (answers missing from y dropped)."""
    p = pred.join(y.rename("y_eval"), on="sample_id", how="inner")
    aucs = [roc_auc_score(f["y_eval"], f["score"]) for _, f in p.groupby(["repeat", "fold"]) if f["y_eval"].nunique() == 2]
    return float(np.mean(aucs)), len(p)


def main() -> None:
    rows, hum = [], []
    human = pd.read_csv(HUMAN, dtype=str, keep_default_na=False) if HUMAN.exists() else None
    if human is not None:
        human = human[human["human"].isin(["CORRECT", "INCORRECT"])]
        human["y_human"] = (human["human"] == "INCORRECT").astype(int)
    for seed, rname in SEEDS.items():
        run = RUNS / rname
        lab = {(m, g, d): labels(run, m, g, d) for m in EVAL for g in GENS for d in DATASETS}
        for train, root in (("judges", run / "predictions"), ("bleurt", run / "labelsets/bleurt/predictions")):
            for det_dir in sorted(root.iterdir()):
                for g in GENS:
                    for d in DATASETS:
                        f = det_dir / g / f"{d}.parquet"
                        if not f.exists():
                            continue
                        pred = pd.read_parquet(f, columns=["sample_id", "repeat", "fold", "y", "score"])
                        for ev in EVAL:
                            auc, n = fold_auroc(pred, lab[(ev, g, d)])
                            rows.append({"seed": seed, "train": train, "eval": ev, "detector": det_dir.name,
                                         "generator": g, "dataset": d, "auroc": auc, "n": n})
                        if seed == 0 and human is not None:
                            h = human[(human["generator"] == g) & (human["dataset"] == d)]
                            p = pred.set_index("sample_id")[["score", "y"]].rename(columns={"y": "y_train"})
                            h = h.join(p, on="sample_id", how="inner")
                            for _, z in h.iterrows():
                                hum.append({"train": train, "detector": det_dir.name, "generator": g, "dataset": d,
                                            "sample_id": z["sample_id"], "score": float(z["score"]),
                                            "y_human": int(z["y_human"])})
            print(f"seed {seed} {train}: done", flush=True)
    out = pd.DataFrame(rows)
    out.to_parquet(HERE / "auroc_long.parquet", index=False)
    pd.DataFrame(hum).to_parquet(HERE / "auroc_human.parquet", index=False)
    print(out.groupby(["train", "eval"]).size().to_string())


if __name__ == "__main__":
    main()
