"""Beyond the top-30 units, which units complete the decision, and are they the same units again?

Per outer fold (selection on the training fold only):
- top: 30 units with the largest |Cohen's d| (as in unit_patterns.py).
- next: the units ranked 31..30+k by |Cohen's d| (marginal ranking).
- complement: the k units that add most given the top 30: |corr| between the unit's residual (after a
  linear regression on the top 30) and the label's residual (y − logistic prediction from the top 30).
Test AUROC of logistic regression on top, top + next_k, top + complement_k (logistic regression matched
the ICR MLP on these units, unit_patterns.py).
"Same units": does a unit share its dim with a top-30 unit (same dim, another layer), and its highest
|correlation| with any top-30 unit. Stability: Jaccard of each set across folds.
Usage (compute node): python complement_units.py
"""

import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import subject_neurons as SN
from unit_patterns import cohens_d

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
TOP, KS = 30, [10, 30, 100, 270]


def lr_auc(A, ytr, B, yte):
    mu, sd = A.mean(0), A.std(0) + 1e-6
    m = LogisticRegression(max_iter=5000).fit((A - mu) / sd, ytr)
    return roc_auc_score(yte, m.predict_proba((B - mu) / sd)[:, 1])


def describe(Xtr, top, units, d):
    """share sharing a dim with the top units, |r| with the closest top unit, layers."""
    Z = Xtr[:, top]
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
    U = Xtr[:, units]
    U = (U - U.mean(0)) / (U.std(0) + 1e-6)
    r = np.abs(U.T @ Z) / len(Z)
    maxr = r.max(1)
    return {"share_same_dim_as_top": float(np.isin(units % d, top % d).mean()),
            "median_max_abs_r_with_top": float(np.median(maxr)),
            "share_max_abs_r_gt_0.5": float((maxr > 0.5).mean()),
            "share_max_abs_r_lt_0.2": float((maxr < 0.2).mean()),
            "layer_median": float(np.median(units // d)),
            "layer_q10_q90": [float(np.percentile(units // d, 10)), float(np.percentile(units // d, 90))],
            "distinct_dims": int(len(np.unique(units % d)))}


def run(g):
    X, meta = SN.load(g)
    N, L, d = X.shape
    y = meta["y"].to_numpy()
    Xf = X.reshape(N, L * d)
    del X
    kmax = max(KS)
    aucs = {"top": []} | {f"top+next{k}": [] for k in KS} | {f"top+complement{k}": [] for k in KS}
    sets = {"top": [], "next": [], "complement": []}
    desc = {"next": [], "complement": []}
    overlap = []
    for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(Xf[:, :1], y)):
        Xtr = Xf[tr]
        D = np.abs(cohens_d(Xtr, y[tr]))
        order = np.argsort(-D)
        top, nxt = order[:TOP], order[TOP:TOP + kmax]
        # complement: residual association given the top units
        Zt = Xtr[:, top]
        mu, sd = Zt.mean(0), Zt.std(0) + 1e-6
        p = LogisticRegression(max_iter=5000).fit((Zt - mu) / sd, y[tr]).predict_proba((Zt - mu) / sd)[:, 1]
        ry = y[tr] - p
        ry = (ry - ry.mean()) / ry.std()
        Z1 = np.c_[np.ones(len(tr)), (Zt - mu) / sd]
        score = np.empty(Xtr.shape[1], dtype=np.float32)
        for s in range(0, Xtr.shape[1], 20000):
            B = Xtr[:, s:s + 20000]
            E = B - Z1 @ np.linalg.lstsq(Z1, B, rcond=None)[0]
            score[s:s + 20000] = np.abs(ry @ E) / (len(tr) * (E.std(0) + 1e-6))
        score[top] = -1
        comp = np.argsort(-score)[:kmax]
        aucs["top"].append(lr_auc(Xtr[:, top], y[tr], Xf[np.ix_(te, top)], y[te]))
        for k in KS:
            for name, s in (("next", nxt), ("complement", comp)):
                cols = np.r_[top, s[:k]]
                aucs[f"top+{name}{k}"].append(lr_auc(Xtr[:, cols], y[tr], Xf[np.ix_(te, cols)], y[te]))
        sets["top"].append(top)
        sets["next"].append(nxt[:100])
        sets["complement"].append(comp[:100])
        desc["next"].append(describe(Xtr, top, nxt[:100], d))
        desc["complement"].append(describe(Xtr, top, comp[:100], d))
        overlap.append(len(np.intersect1d(comp[:100], order[:TOP + 1000])) / 100)
        print(g, f, {k: round(v[-1], 3) for k, v in aucs.items()}, flush=True)

    def jacc(ss):
        return float(np.mean([len(np.intersect1d(a, b)) / len(np.union1d(a, b)) for a, b in combinations(ss, 2)]))

    def jacc_dims(ss):
        return jacc([np.unique(s % d) for s in ss])

    res = {"auroc": {k: [float(np.mean(v)), float(np.std(v))] for k, v in aucs.items()},
           "stability_jaccard_units": {k: jacc(v) for k, v in sets.items()},
           "stability_jaccard_dims": {k: jacc_dims(v) for k, v in sets.items()},
           "complement100_share_in_marginal_top1030": float(np.mean(overlap)),
           "describe_100": {k: {m: (np.mean([x[m] for x in v], axis=0).tolist()) for m in v[0]} for k, v in desc.items()}}
    # units chosen in every fold: dims and layers
    for k in ("top", "complement"):
        allu, cnt = np.unique(np.concatenate(sets[k]), return_counts=True)
        stable = allu[cnt == 5]
        res[f"{k}_in_all_folds"] = [f"L{u // d}·{u % d}" for u in stable]
    return res


def main():
    warnings.filterwarnings("ignore")
    out = {}
    for g in SN.GENS:
        out[g] = run(g)
        print(g, json.dumps(out[g], indent=1), flush=True)
    (OUT / "complement_units.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
