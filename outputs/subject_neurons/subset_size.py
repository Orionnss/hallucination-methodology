"""Smallest set of hidden units that reaches 95% of the best hidden-feature AUROC, with the same classifier.

Data: SQuAD v2, last-answer-token residual stream, seeds 0–4 pooled (one answer per question), judge labels.
Classifier: the ICR probe MLP (head of hidden_feat+icr_mlp, the best hidden-feature detector), published
settings (lr 5e-4, 50 epochs). A unit = one (layer, dim); its raw value is the input, standardised on the
training fold. Units are ranked on the training fold only, by
- dtf: |Δtf|, the gap in activity rate between hallucinated and correct answers (label_neurons.py),
- cohens_d: |Cohen's d| of the raw value between the two labels,
- random: random units.
Reference in the same setup: one full layer (the hidden_feat view), the layer chosen on an inner 20% split
among every 4th layer.
Usage (compute node): python subset_size.py [--folds 5] [--jobs 32]
"""

import argparse
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

import subject_neurons as SN

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
KS = [1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000]
# best hidden-feature detector on SQuAD v2 in the benchmark (judge labels, mean of 5 seeds)
BENCH = {"gemma-3-12b-it": ("hidden_feat+icr_mlp+tuned", 0.767), "qwen3-14b": ("hidden_feat+icr_mlp", 0.786)}


def fit_auc(Xtr, ytr, Xte, yte, seed=0):
    import torch

    torch.set_num_threads(1)
    from hbench.pool.methods.icr_probe import ICRProbeClassifier

    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    m = ICRProbeClassifier(seed=seed).fit((Xtr - mu) / sd, ytr)
    return roc_auc_score(yte, m.predict_proba((Xte - mu) / sd))


def unit_rankings(X, act, y, tr, rng):
    N, L, d = X.shape
    U = L * d
    a1, a0 = act[tr][y[tr] == 1].mean(0), act[tr][y[tr] == 0].mean(0)
    D = np.abs(a1 - a0)
    D = np.maximum(D[:U], D[U:])  # a unit counts once: its stronger sign
    Xf = X[tr].reshape(len(tr), U)
    x1, x0 = Xf[y[tr] == 1], Xf[y[tr] == 0]
    sp = np.sqrt((x1.var(0) + x0.var(0)) / 2) + 1e-6
    C = np.abs(x1.mean(0) - x0.mean(0)) / sp
    kmax = max(KS)
    return {"dtf": np.argsort(-D)[:kmax], "cohens_d": np.argsort(-C)[:kmax], "random": rng.permutation(U)[:kmax]}


def run(g, args, rng):
    X, meta = SN.load(g)
    N, L, d = X.shape
    y = meta["y"].to_numpy()
    act = SN.active_terms(X, "magnitude", 0.95, 1.5)
    Xf = X.reshape(N, L * d)
    tasks, info = [], []
    for f, (tr, te) in enumerate(StratifiedKFold(args.folds, shuffle=True, random_state=0).split(X[:, 0], y)):
        R = unit_rankings(X, act, y, tr, rng)
        for sel, order in R.items():
            for k in KS:
                cols = order[:k]
                tasks.append(delayed(fit_auc)(Xf[np.ix_(tr, cols)], y[tr], Xf[np.ix_(te, cols)], y[te]))
                info.append({"fold": f, "selection": sel, "k": k,
                             "layers": int(len(np.unique(cols // d)))})
        # full-layer reference: layer chosen on an inner split of the training fold
        itr, iva = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=f)
        for layer in range(0, L, 4):
            tasks.append(delayed(fit_auc)(X[itr, layer], y[itr], X[iva, layer], y[iva]))
            info.append({"fold": f, "selection": "layer_inner", "k": d, "layers": layer})
    del act
    print(g, len(tasks), "fits", flush=True)
    aucs = Parallel(n_jobs=args.jobs, verbose=5)(tasks)
    res = pd.DataFrame(info).assign(auroc=aucs, generator=g)
    # refit the chosen layer on the whole training fold
    inner = res[res.selection == "layer_inner"]
    best = inner.loc[inner.groupby("fold").auroc.idxmax()]
    folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=0).split(X[:, 0], y))
    ref = Parallel(n_jobs=args.jobs)(delayed(fit_auc)(X[folds[f][0], lay], y[folds[f][0]], X[folds[f][1], lay], y[folds[f][1]])
                                     for f, lay in zip(best.fold, best.layers))
    refdf = pd.DataFrame({"fold": best.fold.to_numpy(), "selection": "full_layer", "k": d, "layers": best.layers.to_numpy(),
                          "auroc": ref, "generator": g})
    return pd.concat([res[res.selection != "layer_inner"], refdf, inner])


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    df = pd.concat([run(g, args, rng) for g in SN.GENS])
    df.to_parquet(OUT / "subset_size_folds.parquet", index=False)
    summ = {}
    for g in SN.GENS:
        s = df[df.generator == g]
        full = s[s.selection == "full_layer"].auroc.mean()
        det, bench = BENCH[g]
        curve = s[s.selection.isin(["dtf", "cohens_d", "random"])].groupby(["selection", "k"]).auroc.agg(["mean", "std"])
        out = {"benchmark_detector": det, "benchmark_auroc": bench, "full_layer_auroc": float(full),
               "full_layer_chosen": s[s.selection == "full_layer"].layers.tolist(), "smallest_k": {}}
        for sel in ("dtf", "cohens_d", "random"):
            c = curve.loc[sel]["mean"]
            for name, target in (("bench", 0.95 * bench), ("full_layer", 0.95 * full)):
                hit = c[c >= target]
                out["smallest_k"][f"{sel}_vs_{name}"] = int(hit.index.min()) if len(hit) else None
        out["curve"] = {f"{sel}:{k}": [round(v["mean"], 4), round(v["std"], 4)] for (sel, k), v in curve.iterrows()}
        summ[g] = out
        print(g, json.dumps({k: v for k, v in out.items() if k != "curve"}, indent=1), flush=True)
        print(curve["mean"].unstack(0).round(3), flush=True)
    (OUT / "subset_size_summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
