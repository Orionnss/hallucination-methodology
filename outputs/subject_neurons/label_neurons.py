"""Are some hidden units more (or less) active in hallucinated answers? TF-IDF with the label as document.

Same data and activity definition as subject_neurons.py (SQuAD v2, last-answer-token residual stream,
active = top (1 − q) |value| of the layer, sign kept). Documents = {correct, hallucinated} (judge labels).
- TF-IDF with 2 documents: a term "always active" (tf ≥ p) in one label only has idf log 2, else 0.
- Since idf takes only 2 values here, also the continuous version: Δtf = tf(hallucinated) − tf(correct).
- Null: labels shuffled (200 times). A term counts if |Δtf| beats the 95th percentile of the null's
  maximum |Δtf| (family-wise over all terms).
- Same within each broad subject (labels shuffled within the subject).
- Decoding: 5-fold AUROC of hallucination from the top-k terms by |Δtf| (selected on training folds
  only), vs k random terms.
Usage (compute node): python label_neurons.py [--q 0.95] [--p 0.8] [--k 50]
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import subject_neurons as SN

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def dtf(act_f, y):
    return act_f[y == 1].mean(0) - act_f[y == 0].mean(0), act_f[y == 1].mean(0), act_f[y == 0].mean(0)


def null_max(act_f, y, n_perm, rng, groups=None):
    """95th percentile of max |Δtf| over all terms with shuffled labels (within groups if given)."""
    out = []
    for _ in range(n_perm):
        yp = y.copy()
        if groups is None:
            yp = rng.permutation(y)
        else:
            for g in np.unique(groups):
                m = groups == g
                yp[m] = rng.permutation(y[m])
        out.append(np.abs(dtf(act_f, yp)[0]).max())
    return float(np.percentile(out, 95)), float(np.mean(out))


def decode(act_f, y, k, rng):
    aucs_sel, aucs_rnd = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(act_f, y):
        d, _, _ = dtf(act_f[tr], y[tr])
        top = np.argsort(-np.abs(d))[:k]
        rnd = rng.choice(act_f.shape[1], k, replace=False)
        for cols, acc in ((top, aucs_sel), (rnd, aucs_rnd)):
            m = LogisticRegression(max_iter=3000, C=0.1).fit(act_f[tr][:, cols], y[tr])
            acc.append(roc_auc_score(y[te], m.predict_proba(act_f[te][:, cols])[:, 1]))
    return float(np.mean(aucs_sel)), float(np.mean(aucs_rnd))


def run(g, args, rng):
    X, meta = SN.load(g)
    N, L, d = X.shape
    y = meta["y"].to_numpy()
    act_f = SN.active_terms(X, "magnitude", args.q, 1.5).astype(np.float32)
    del X
    res = {"n": int(N), "n_halluc": int(y.sum())}
    # TF-IDF with documents = labels
    tf = np.stack([act_f[y == 0].mean(0), act_f[y == 1].mean(0)])
    score, df, always = SN.tfidf(tf, args.p)
    res["always_both"] = int((df == 2).sum())
    res["always_correct_only"] = int((always[0] & (df == 1)).sum())
    res["always_halluc_only"] = int((always[1] & (df == 1)).sum())
    nulls = []
    for _ in range(args.perms):
        yp = rng.permutation(y)
        tfp = np.stack([act_f[yp == 0].mean(0), act_f[yp == 1].mean(0)])
        _, dfp, alp = SN.tfidf(tfp, args.p)
        nulls.append(((alp[0] & (dfp == 1)).sum(), (alp[1] & (dfp == 1)).sum()))
    nulls = np.array(nulls)
    res["null_correct_only_mean_p95"] = [float(nulls[:, 0].mean()), float(np.percentile(nulls[:, 0], 95))]
    res["null_halluc_only_mean_p95"] = [float(nulls[:, 1].mean()), float(np.percentile(nulls[:, 1], 95))]
    # continuous Δtf, pooled over subjects
    D, th, tc = dtf(act_f, y)
    thr, nmean = null_max(act_f, y, args.perms, rng)
    sig = np.abs(D) > thr
    res["dtf_max_abs"] = float(np.abs(D).max())
    res["dtf_null_max_p95"] = thr
    res["dtf_significant_more_in_halluc"] = int((sig & (D > 0)).sum())
    res["dtf_significant_less_in_halluc"] = int((sig & (D < 0)).sum())
    top = np.argsort(-np.abs(D))[: args.k]
    rows = []
    for r, t in enumerate(top):
        layer, dim, sign = SN.term_name(int(t), L, d)
        rows.append({"generator": g, "scope": "all", "rank": r + 1, "layer": layer, "dim": dim, "sign": sign,
                     "tf_halluc": float(th[t]), "tf_correct": float(tc[t]), "dtf": float(D[t]), "significant": bool(sig[t])})
    # within each broad subject
    subj = meta["broad"].to_numpy()
    per = []
    for s in sorted(np.unique(subj)):
        m = subj == s
        ys = y[m]
        Ds, ths, tcs = dtf(act_f[m], ys)
        thr_s, _ = null_max(act_f[m], ys, args.perms // 2, rng)
        sig_s = np.abs(Ds) > thr_s
        per.append({"subject": s, "n": int(m.sum()), "halluc_rate": float(ys.mean()), "dtf_max_abs": float(np.abs(Ds).max()),
                    "null_max_p95": thr_s, "significant_more": int((sig_s & (Ds > 0)).sum()),
                    "significant_less": int((sig_s & (Ds < 0)).sum())})
    # within-subject label shuffle on the pooled data: removes the subject × hallucination-rate confound
    thr_w, _ = null_max(act_f, y, args.perms, rng, groups=subj)
    res["dtf_null_within_subject_max_p95"] = thr_w
    res["dtf_significant_within_subject_null"] = int((np.abs(D) > thr_w).sum())
    res["per_subject"] = per
    res["decoding_auroc_selected"], res["decoding_auroc_random"] = decode(act_f, y, args.k, rng)
    res["layer_of_top"] = np.bincount([r["layer"] for r in rows], minlength=L).tolist()
    print(json.dumps({k: v for k, v in res.items() if k != "per_subject"}, indent=1), flush=True)
    return res, pd.DataFrame(rows)


def main():
    warnings.filterwarnings("ignore", message="Unknown solver options")
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=float, default=0.95)
    ap.add_argument("--p", type=float, default=0.8)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--perms", type=int, default=200)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    out, tabs = {"args": vars(args)}, []
    for g in SN.GENS:
        r, t = run(g, args, rng)
        out[g] = r
        tabs.append(t)
    tag = f"q{args.q}_p{args.p}"
    (OUT / f"label_summary_{tag}.json").write_text(json.dumps(out, indent=1, default=float))
    pd.concat(tabs).to_parquet(OUT / f"label_top_terms_{tag}.parquet", index=False)
    print("written", OUT / f"label_summary_{tag}.json")


if __name__ == "__main__":
    main()
