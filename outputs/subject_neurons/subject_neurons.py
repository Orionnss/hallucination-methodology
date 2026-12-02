"""Subject-specific hidden units in SQuAD v2 answers, found with TF-IDF.

Data: last-answer-token residual stream (all layers) of every SQuAD v2 answer in the n = 1000 runs
(seeds 0–4, pooled, one row per distinct question), both generators. Subject = the SQuAD article
title (35) or a hand-made grouping of the articles into 8 broad subjects (BROAD below).

Method
- Unit = (layer, dim); term = unit with a sign (u+ / u−).
- Active: activation "magnitude" mode (default): |x| is in the top (1 − q) of that layer's dims for that
  answer, sign kept. "zscore" mode: |z| > tau, z over all answers (a deviation, not a magnitude).
- tf(s, t) = share of subject s answers in which term t is active.
- Always active in s: tf(s, t) ≥ p.  df(t) = number of subjects where t is always active.
- idf(t) = log(S / df(t)); score(s, t) = tf(s, t) · idf(t) for terms always active in s, else 0.
  A term always active in every subject gets idf 0; one always active in a single subject gets log S.
Checks
- Permutation null: subject labels shuffled across answers; count of single-subject terms vs null.
- Split-half stability: Jaccard of each subject's top-k terms between two random halves, vs null.
- Decoding: 5-fold subject classification from the top-k units chosen on the training folds only,
  vs the same number of random units.
- One-vs-rest Cohen's d: overlap of its top-k units with the TF-IDF top-k.
- Hallucination: within each subject, AUROC of "share of the subject's top-k terms active" for
  separating correct from hallucinated answers (judge labels).
Usage (compute node): python subject_neurons.py [--sweep] [--quick]
Writes results/ next to this script.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

RUNS = Path("/project/home/p201468/u101970-halluc/hbench/runs")
SEEDS = ["full_001", "full_001_seed1", "full_001_seed2", "full_001_seed3", "full_001_seed4"]
GENS = ["gemma-3-12b-it", "qwen3-14b"]
SQUAD = Path("/project/home/p201468/u101970-halluc/hf-cache/hub/datasets--rajpurkar--squad_v2/snapshots/"
             "3ffb306f725f7d2ce8394bc1873b24868140c412/squad_v2/validation-00000-of-00001.parquet")
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
BROAD = {
    "History": ["Yuan_dynasty", "Huguenot", "French_and_Indian_War", "Black_Death", "Normans", "Imperialism"],
    "Places": ["Rhine", "Warsaw", "Amazon_rainforest", "Southern_California", "Fresno,_California",
               "Victoria_(Australia)", "Jacksonville,_Florida"],
    "Physical & earth sciences": ["Oxygen", "Force", "Geology"],
    "Life sciences & medicine": ["Immune_system", "Ctenophora", "Pharmacy"],
    "Technology & mathematics": ["Steam_engine", "Computational_complexity_theory", "Prime_number",
                                 "Packet_switching", "Construction"],
    "Politics, law & religion": ["European_Union_law", "Scottish_Parliament", "Civil_disobedience", "Islamism",
                                 "Intergovernmental_Panel_on_Climate_Change"],
    "Economy & business": ["Economic_inequality", "1973_oil_crisis", "Sky_(United_Kingdom)"],
    "Education": ["University_of_Chicago", "Harvard_University", "Private_school"],
}
ARTICLE_TO_BROAD = {a: b for b, arts in BROAD.items() for a in arts}


# ---------------------------------------------------------------- data
def load(g: str, limit: int | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """X [N, L, d] float32 and meta (sample_id, article, broad, y) for one generator, one row per question."""
    titles = pd.read_parquet(SQUAD, columns=["id", "title"]).set_index("id")["title"]
    xs, rows, seen = [], [], set()
    for run in SEEDS:
        lab = pd.read_parquet(RUNS / run / "labels" / g / "squad_v2.parquet").set_index("sample_id")
        for f in sorted((RUNS / run / "features" / g / "squad_v2" / "last_answer_hidden").glob("shard-*.h5")):
            with h5py.File(f, "r") as h:
                sid = [s.decode() if isinstance(s, bytes) else str(s) for s in h["sample_id"][:]]
                keep = [i for i, s in enumerate(sid) if s not in seen and s in lab.index
                        and lab.at[s, "status"] == "kept" and not lab.at[s, "empty_answer"]]
                if not keep:
                    continue
                x = h["x"][:]
            xs.append(x[keep])
            for i in keep:
                s = sid[i]
                seen.add(s)
                rows.append({"sample_id": s, "article": titles[s], "broad": ARTICLE_TO_BROAD[titles[s]],
                             "y": int(lab.at[s, "y"]), "run": run})
            if limit and len(rows) >= limit:
                return np.concatenate(xs)[:limit], pd.DataFrame(rows[:limit])
    return np.concatenate(xs), pd.DataFrame(rows)


# ---------------------------------------------------------------- activity and TF-IDF
def active_terms(X: np.ndarray, mode: str, q: float, tau: float) -> np.ndarray:
    """Boolean [N, 2·L·d]: first half u+ (active, positive), second half u− (active, negative)."""
    N, L, d = X.shape
    if mode == "magnitude":
        A = np.abs(X)
        k = max(1, int(round((1 - q) * d)))
        thr = np.partition(A, d - k, axis=2)[:, :, d - k:d - k + 1]
        act = A >= thr
        del A
        pos, neg = act & (X > 0), act & (X < 0)
    else:
        Z = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-6)
        pos, neg = Z > tau, Z < -tau
    return np.concatenate([pos.reshape(N, -1), neg.reshape(N, -1)], axis=1)


def tf_matrix(act_f: np.ndarray, labels: np.ndarray, S: int) -> np.ndarray:
    """tf [S, T] = share of each subject's answers where each term is active (act_f: float32 [N, T])."""
    onehot = np.zeros((S, len(labels)), dtype=np.float32)
    onehot[labels, np.arange(len(labels))] = 1
    onehot /= onehot.sum(1, keepdims=True)
    return onehot @ act_f


def tfidf(tf: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    always = tf >= p
    df = always.sum(0)
    S = tf.shape[0]
    with np.errstate(divide="ignore"):
        idf = np.where(df > 0, np.log(S / np.maximum(df, 1)), 0.0)
    return np.where(always, tf * idf, 0.0), df, always


def top_terms(score: np.ndarray, tf: np.ndarray, s: int, k: int) -> np.ndarray:
    """Indices of subject s's top-k terms by score (ties broken by tf); only terms with score > 0."""
    cand = np.flatnonzero(score[s] > 0)
    if len(cand) == 0:
        return cand
    order = np.lexsort((-tf[s, cand], -score[s, cand]))
    return cand[order[:k]]


def term_name(t: int, L: int, d: int) -> tuple[int, int, str]:
    U = L * d
    sign = "+" if t < U else "−"
    u = t % U
    return u // d, u % d, sign


# ---------------------------------------------------------------- checks
def permutation_null(act_f, labels, S, p, n_perm, rng):
    """Per subject: number of single-subject terms (df = 1, always active there), observed vs shuffled."""
    def single(lab):
        tf = tf_matrix(act_f, lab, S)
        _, df, always = tfidf(tf, p)
        return (always & (df == 1)[None, :]).sum(1)
    obs = single(labels)
    null = np.array([single(rng.permutation(labels)) for _ in range(n_perm)])
    return obs, null


def split_half(act_f, labels, S, p, k, reps, rng):
    """Mean Jaccard of each subject's top-k terms between two random halves (observed and shuffled)."""
    def jac(lab):
        out = []
        for _ in range(reps):
            half = np.zeros(len(lab), bool)
            for s in range(S):
                idx = np.flatnonzero(lab == s)
                half[rng.choice(idx, len(idx) // 2, replace=False)] = True
            res = []
            for m in (half, ~half):
                tf = tf_matrix(act_f[m], lab[m], S)
                sc, _, _ = tfidf(tf, p)
                res.append([set(top_terms(sc, tf, s, k)) for s in range(S)])
            out.append([len(a & b) / len(a | b) if a | b else np.nan for a, b in zip(*res)])
        return np.nanmean(np.array(out, dtype=float), axis=0)
    return jac(labels), jac(rng.permutation(labels))


def decoding(X, act_f, labels, S, p, k, rng):
    """5-fold balanced accuracy of subject decoding from the selected units vs random units."""
    N, L, d = X.shape
    Xf = X.reshape(N, -1)
    U = L * d
    acc_sel, acc_rnd, n_units = [], [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xf, labels):
        tf = tf_matrix(act_f[tr], labels[tr], S)
        sc, _, _ = tfidf(tf, p)
        units = sorted({int(t % U) for s in range(S) for t in top_terms(sc, tf, s, k)})
        n_units.append(len(units))
        if not units:
            acc_sel.append(np.nan); acc_rnd.append(np.nan)
            continue
        rnd = rng.choice(U, len(units), replace=False)
        for cols, acc in ((units, acc_sel), (rnd, acc_rnd)):
            sc_ = StandardScaler().fit(Xf[tr][:, cols])
            m = LogisticRegression(max_iter=3000, C=1.0).fit(sc_.transform(Xf[tr][:, cols]), labels[tr])
            pred = m.predict(sc_.transform(Xf[te][:, cols]))
            acc.append(np.mean([np.mean(pred[labels[te] == s] == s) for s in range(S)]))
    return float(np.nanmean(acc_sel)), float(np.nanmean(acc_rnd)), float(np.mean(n_units))


def cohens_d_top(X, labels, s, k):
    """Units with the largest |one-vs-rest Cohen's d| for subject s."""
    N = len(X)
    Xf = X.reshape(N, -1)
    a, b = Xf[labels == s], Xf[labels != s]
    sp = np.sqrt(((len(a) - 1) * a.var(0) + (len(b) - 1) * b.var(0)) / (len(a) + len(b) - 2)) + 1e-6
    dval = (a.mean(0) - b.mean(0)) / sp
    return np.argsort(-np.abs(dval))[:k], dval


# ---------------------------------------------------------------- main
def run(g, args, rng):
    X, meta = load(g, limit=args.limit)
    N, L, d = X.shape
    print(f"[{g}] {N} answers, {L} layers × {d} dims", flush=True)
    act = active_terms(X, args.mode, args.q, args.tau)
    act_f = act.astype(np.float32)
    del act
    if args.sweep:
        rows = []
        for scheme in ("broad", "article"):
            subj = sorted(meta[scheme].unique())
            lab = meta[scheme].map({s: i for i, s in enumerate(subj)}).to_numpy()
            tf = tf_matrix(act_f, lab, len(subj))
            for p in (0.5, 0.6, 0.7, 0.8, 0.9):
                _, df, always = tfidf(tf, p)
                rows.append({"generator": g, "scheme": scheme, "p": p, "always_any": int((df > 0).sum()),
                             "always_all": int((df == len(subj)).sum()),
                             "single_subject": int((df == 1).sum()),
                             "single_per_subject_median": float(np.median((always & (df == 1)).sum(1)))})
        return pd.DataFrame(rows), None

    summary, tables = {}, []
    for scheme in ("broad", "article"):
        subj = sorted(meta[scheme].unique())
        S = len(subj)
        lab = meta[scheme].map({s: i for i, s in enumerate(subj)}).to_numpy()
        tf = tf_matrix(act_f, lab, S)
        score, df, always = tfidf(tf, args.p)
        print(f"[{g}/{scheme}] always-active terms: any subject {int((df > 0).sum())}, all {int((df == S).sum())}, "
              f"single subject {int((df == 1).sum())}", flush=True)
        obs, null = permutation_null(act_f, lab, S, args.p, args.perms if scheme == "broad" else args.perms // 2, rng)
        jac_obs, jac_null = split_half(act_f, lab, S, args.p, args.k, args.reps, rng)
        dec_sel, dec_rnd, n_units = decoding(X, act_f, lab, S, args.p, args.k, rng)
        print(f"[{g}/{scheme}] decoding {dec_sel:.3f} vs random {dec_rnd:.3f} (chance {1 / S:.3f}, {n_units:.0f} units)",
              flush=True)
        per = []
        for s, name in enumerate(subj):
            top = top_terms(score, tf, s, args.k)
            in_s = lab == s
            # hallucination: share of the subject's top terms active, correct vs hallucinated answers of s
            ys = meta["y"].to_numpy()[in_s]
            frac = act_f[in_s][:, top].mean(1) if len(top) else np.full(in_s.sum(), np.nan)
            auc = roc_auc_score(ys, -frac) if len(top) and 0 < ys.mean() < 1 else np.nan
            dtop, dval = cohens_d_top(X, lab, s, args.k)
            units_top = {int(t % (L * d)) for t in top}
            overlap = len(units_top & set(map(int, dtop))) / max(len(units_top), 1)
            per.append({"subject": name, "n": int(in_s.sum()), "always_active": int(always[s].sum()),
                        "single_subject_terms": int(obs[s]), "null_mean": float(null[:, s].mean()),
                        "null_p95": float(np.percentile(null[:, s], 95)),
                        "p_value": float((1 + (null[:, s] >= obs[s]).sum()) / (1 + len(null))),
                        "jaccard_split_half": float(jac_obs[s]), "jaccard_null": float(jac_null[s]),
                        "auroc_halluc_lower_activity": float(auc),
                        "frac_active_correct": float(np.nanmean(frac[ys == 0])) if len(top) else np.nan,
                        "frac_active_halluc": float(np.nanmean(frac[ys == 1])) if len(top) else np.nan,
                        "overlap_with_cohens_d_topk": float(overlap)})
            for r, t in enumerate(top):
                layer, dim, sign = term_name(int(t), L, d)
                tables.append({"generator": g, "scheme": scheme, "subject": name, "rank": r + 1, "layer": layer,
                               "dim": dim, "sign": sign, "tf": float(tf[s, t]), "df": int(df[t]),
                               "idf": float(np.log(S / df[t])), "score": float(score[s, t]),
                               "tf_other_mean": float(np.delete(tf[:, t], s).mean()),
                               "cohens_d": float(dval[t % (L * d)])})
        # layer profile of always-active terms (all, ubiquitous, single-subject)
        layer_of = (np.arange(tf.shape[1]) % (L * d)) // d
        prof = {"all_subjects": np.bincount(layer_of[df == S], minlength=L).tolist(),
                "single_subject": np.bincount(layer_of[df == 1], minlength=L).tolist(),
                "any": np.bincount(layer_of[df > 0], minlength=L).tolist()}
        summary[scheme] = {"subjects": subj, "S": S, "per_subject": per, "decoding_selected": dec_sel,
                           "decoding_random": dec_rnd, "decoding_chance": 1 / S, "decoding_units": n_units,
                           "terms_always_any": int((df > 0).sum()), "terms_always_all": int((df == S).sum()),
                           "terms_single_subject": int((df == 1).sum()),
                           "null_single_subject_total_mean": float(null.sum(1).mean()),
                           "layer_profile": prof, "df_histogram": np.bincount(df, minlength=S + 1).tolist()}
        np.save(OUT / f"{g}_{scheme}_{args.mode}_q{args.q}_p{args.p}_tf.npy", tf.astype(np.float16))
    meta.to_parquet(OUT / f"{g}_meta.parquet", index=False)
    return pd.DataFrame(tables), summary


def main():
    warnings.filterwarnings("ignore", message="Unknown solver options")
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["magnitude", "zscore"], default="magnitude")
    ap.add_argument("--q", type=float, default=0.99, help="magnitude mode: active if in the top (1 − q) of the layer")
    ap.add_argument("--tau", type=float, default=1.5, help="zscore mode: active if |z| > tau")
    ap.add_argument("--p", type=float, default=0.8, help="always active in a subject: tf ≥ p")
    ap.add_argument("--k", type=int, default=20, help="top terms per subject")
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="test on the first N answers")
    ap.add_argument("--sweep", action="store_true", help="only count always-active terms for several p")
    ap.add_argument("--gens", nargs="+", default=GENS)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    tag = args.tag or (f"{args.mode}_q{args.q}_p{args.p}" if args.mode == "magnitude" else f"{args.mode}_t{args.tau}_p{args.p}")
    tabs, summ = [], {}
    for g in args.gens:
        t, s = run(g, args, rng)
        tabs.append(t)
        summ[g] = s
    tab = pd.concat(tabs)
    if args.sweep:
        tab.to_csv(OUT / f"sweep_{args.mode}_q{args.q}_t{args.tau}.csv", index=False)
        print(tab.to_string())
        return
    tab.to_parquet(OUT / f"top_terms_{tag}.parquet", index=False)
    (OUT / f"summary_{tag}.json").write_text(json.dumps({"args": vars(args), **summ}, indent=1, default=float))
    print("written", OUT / f"summary_{tag}.json")


if __name__ == "__main__":
    main()
