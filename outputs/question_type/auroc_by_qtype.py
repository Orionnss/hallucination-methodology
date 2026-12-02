"""AUROC of each detector per question type (question word), within each dataset.

Question type: first matching pattern among how many/much, when/what year, who, where, which, what, how,
why; else "no question word". Question style differs strongly between datasets, so AUROC is computed
within each generator × dataset × type cell, pooling the out-of-fold scores over the 5 folds and the
5 seeds (n = 1000 judge-label runs, trained and scored on judge labels). A cell is kept if it has
≥ 40 answers and ≥ 10 of each class. The cross-dataset value of a type is the n-weighted mean of
its kept cells. 95% CI: bootstrap over answers (1000 resamples), per cell.
Writes auroc_by_qtype_cells.csv next to this script.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RUNS = Path("/project/home/p201468/u101970-halluc/hbench/runs")
SEEDS = ["full_001", "full_001_seed1", "full_001_seed2", "full_001_seed3", "full_001_seed4"]
GENS = ["gemma-3-12b-it", "qwen3-14b"]
DATASETS = ["triviaqa", "nq_open", "squad_v2"]
DETS = ["hidden_feat+icr_mlp+tuned", "saplma_reimpl", "lapeigvals", "charm+tuned", "charm", "icr_probe"]
PATTERNS = [("how many/much", r"\bhow (many|much)\b"), ("when / what year", r"\b(when|what year|which year|what date)\b"),
            ("who", r"\bwho(m|se)?\b"), ("where", r"\bwhere\b"), ("which", r"\bwhich\b"), ("what", r"\bwhat\b"),
            ("how", r"\bhow\b"), ("why", r"\bwhy\b")]
MIN_N, MIN_CLASS = 40, 10
HERE = Path(__file__).resolve().parent


def qtype(q: str) -> str:
    q = q.lower()
    for name, p in PATTERNS:
        if re.search(p, q):
            return name
    return "no question word"


def boot_ci(y, s, rng, B=1000):
    idx = rng.integers(0, len(y), (B, len(y)))
    Y, S = y[idx], s[idx]
    r = pd.DataFrame(S.T).rank().to_numpy().T
    n1 = Y.sum(1)
    n0 = Y.shape[1] - n1
    with np.errstate(divide="ignore", invalid="ignore"):
        a = ((r * Y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return np.nanpercentile(a, [2.5, 97.5])


def main() -> None:
    rows, rng = [], np.random.default_rng(0)
    for g in GENS:
        for d in DATASETS:
            parts = []
            for s, run in enumerate(SEEDS):
                q = pd.read_parquet(RUNS / run / "samples" / f"{d}.parquet", columns=["sample_id", "question"])
                q = q.drop_duplicates("sample_id").set_index("sample_id")["question"].map(qtype)
                lab = pd.read_parquet(RUNS / run / "labels" / g / f"{d}.parquet", columns=["sample_id", "y", "status", "empty_answer"])
                lab = lab[(lab["status"] == "kept") & ~lab["empty_answer"]].set_index("sample_id")["y"].astype(int)
                for det in DETS:
                    p = pd.read_parquet(RUNS / run / "predictions" / det / g / f"{d}.parquet", columns=["sample_id", "score"])
                    p = p.join(lab.rename("y"), on="sample_id", how="inner").join(q.rename("qtype"), on="sample_id")
                    parts.append(p.assign(seed=s, detector=det))
            P = pd.concat(parts)
            for (det, t), z in P.groupby(["detector", "qtype"]):
                y, sc = z["y"].to_numpy(), z["score"].to_numpy()
                n1 = int(y.sum())
                ok = len(y) >= MIN_N and min(n1, len(y) - n1) >= MIN_CLASS
                auc = roc_auc_score(y, sc) if ok else np.nan
                lo, hi = boot_ci(y, sc, rng) if ok else (np.nan, np.nan)
                rows.append({"generator": g, "dataset": d, "qtype": t, "detector": det, "n": len(y),
                             "halluc_rate": y.mean(), "auroc": auc, "ci_low": lo, "ci_high": hi, "kept": ok})
            print(f"{g} {d} done", flush=True)
    pd.DataFrame(rows).to_csv(HERE / "auroc_by_qtype_cells.csv", index=False)


if __name__ == "__main__":
    main()
