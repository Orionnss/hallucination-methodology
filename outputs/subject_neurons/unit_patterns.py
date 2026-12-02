"""What do the most label-related units do: is hallucination "unit above / below a threshold"?

For the top-k units by |Cohen's d| (raw value, hallucinated vs correct):
- direction: is the unit higher or lower in hallucinated answers; is its typical value positive or negative,
  i.e. does hallucination push it towards zero or away from zero (magnitude) or just along one sign?
- signed vs magnitude: AUROC of x against AUROC of |x| (each oriented to ≥ 0.5).
- shape: hallucination rate per decile of x (monotone = one threshold; U shape = two-sided).
- simple rules, cross-fitted (units, thresholds and directions chosen on the training folds):
  vote = number of units beyond their own threshold (Youden) on the hallucination side;
  zsum = sum of the units' z-scores, signed by direction; logreg on the same units; ICR MLP on the same units.
- redundancy: share of variance of the top units on their first principal component; mean |correlation|.
Usage (compute node): python unit_patterns.py [--k 30]
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

import subject_neurons as SN
from subset_size import fit_auc

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def cohens_d(Xf, y):
    x1, x0 = Xf[y == 1], Xf[y == 0]
    sp = np.sqrt((x1.var(0) + x0.var(0)) / 2) + 1e-6
    return (x1.mean(0) - x0.mean(0)) / sp


def oriented_auc(y, s):
    a = roc_auc_score(y, s)
    return max(a, 1 - a)


def rules_cv(Xf, y, k, folds=5):
    out = {"vote": [], "zsum": [], "logreg": [], "icr_mlp": [], "best_single": []}
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=0).split(Xf, y):
        d = cohens_d(Xf[tr], y[tr])
        top = np.argsort(-np.abs(d))[:k]
        sgn = np.sign(d[top])
        A, B = Xf[np.ix_(tr, top)] * sgn, Xf[np.ix_(te, top)] * sgn  # higher = more hallucination-like
        thr = []
        for j in range(k):
            fpr, tpr, t = roc_curve(y[tr], A[:, j])
            thr.append(t[np.argmax(tpr - fpr)])
        out["vote"].append(roc_auc_score(y[te], (B > np.array(thr)).sum(1) + 1e-3 * ((B - A.mean(0)) / A.std(0)).sum(1)))
        out["zsum"].append(roc_auc_score(y[te], ((B - A.mean(0)) / A.std(0)).sum(1)))
        mu, sd = A.mean(0), A.std(0)
        m = LogisticRegression(max_iter=3000).fit((A - mu) / sd, y[tr])
        out["logreg"].append(roc_auc_score(y[te], m.predict_proba((B - mu) / sd)[:, 1]))
        out["icr_mlp"].append(fit_auc(A, y[tr], B, y[te]))
        out["best_single"].append(roc_auc_score(y[te], B[:, 0]))
    return {r: [float(np.mean(v)), float(np.std(v))] for r, v in out.items()}


def run(g, k):
    X, meta = SN.load(g)
    N, L, d = X.shape
    y = meta["y"].to_numpy()
    Xf = X.reshape(N, L * d)
    del X
    D = cohens_d(Xf, y)
    top = np.argsort(-np.abs(D))[:k]
    rows = []
    for u in top:
        x = Xf[:, u]
        mc, mh = x[y == 0].mean(), x[y == 1].mean()
        dec = pd.qcut(pd.Series(x).rank(method="first"), 10, labels=False)
        rate = pd.Series(y).groupby(dec).mean().to_numpy()
        dr = np.diff(rate)
        rows.append({"layer": int(u // d), "dim": int(u % d), "cohens_d": float(D[u]),
                     "mean_correct": float(mc), "mean_halluc": float(mh), "sd": float(x.std()),
                     "typical_sign": "+" if np.median(x) > 0 else "−",
                     "halluc_side": "higher" if D[u] > 0 else "lower",
                     "towards_zero": bool(abs(mh) < abs(mc)),
                     "auroc_signed": float(oriented_auc(y, x)), "auroc_abs": float(oriented_auc(y, np.abs(x))),
                     "decile_rate_low": float(rate[0]), "decile_rate_high": float(rate[-1]),
                     "decile_monotone_share": float(max((dr > 0).mean(), (dr < 0).mean())),
                     "u_shape": bool(rate[[0, -1]].min() > rate[3:7].max())})
    T = pd.DataFrame(rows)
    Z = (Xf[:, top] - Xf[:, top].mean(0)) / Xf[:, top].std(0)
    C = np.corrcoef(Z.T)
    ev = np.linalg.eigvalsh(np.cov((Z * np.sign(D[top])).T))[::-1]
    res = {"n": int(N), "halluc_rate": float(y.mean()), "k": k,
           "share_higher_in_halluc": float((T.halluc_side == "higher").mean()),
           "share_towards_zero": float(T.towards_zero.mean()),
           "median_auroc_signed": float(T.auroc_signed.median()), "median_auroc_abs": float(T.auroc_abs.median()),
           "share_u_shape": float(T.u_shape.mean()), "median_decile_monotone_share": float(T.decile_monotone_share.median()),
           "pc1_variance_share": float(ev[0] / ev.sum()),
           "mean_abs_corr": float(np.abs(C[np.triu_indices(k, 1)]).mean()),
           "layers": T.layer.value_counts().sort_index().to_dict(),
           "rules_cv": rules_cv(Xf, y, k)}
    # norm of the hidden state per layer: is hallucination just "a bigger / smaller state"?
    norms = np.linalg.norm(Xf.reshape(N, L, d), axis=2)
    res["norm_auroc_by_layer"] = [round(float(roc_auc_score(y, norms[:, l])), 3) for l in range(L)]
    return res, T.assign(generator=g)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=30)
    args = ap.parse_args()
    out, tabs = {}, []
    for g in SN.GENS:
        r, t = run(g, args.k)
        out[g] = r
        tabs.append(t)
        print(g, json.dumps(r, indent=1), flush=True)
        print(t.round(3).to_string(), flush=True)
    (OUT / f"unit_patterns_k{args.k}.json").write_text(json.dumps(out, indent=1))
    pd.concat(tabs).to_parquet(OUT / f"unit_patterns_k{args.k}.parquet", index=False)


if __name__ == "__main__":
    main()
