"""What changes the ranking of detectors most: labelling, classifier tuning or classifier type?

Input: auroc_long.parquet and auroc_human.parquet (rescore.py). Nothing is retrained: every number
comes from the saved out-of-fold predictions of the n = 1000 runs, seeds 0–4.

Measures
- Pairwise flip rate D: the share of item pairs whose AUROC order differs between two conditions
  that differ in one factor only (same seed, same cell). Noise floor: D between two seeds under the
  same condition (different questions, folds and classifier seeds), which is the reference a factor
  has to beat. Reported per cell and on the mean over the 6 cells.
- Kendall τ between the same rankings (τ = 1 − 2D when there are no ties).
- Balanced ANOVA of AUROC over the full grid: the feature × factor interactions are the part of a
  factor's effect that reorders the features (a main effect shifts every detector alike).
Usage: python analyse.py → ranking_impact.md here.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
RUNS = Path("/project/home/p201468/u101970-halluc/hbench/runs")
PUBLISHED = {"lapeigvals": ("lapeigvals_feat", "pca_lr"), "icr_probe": ("icr_feat", "icr_mlp"),
             "saplma_reimpl": ("hidden_feat", "saplma_mlp")}
FEATS = ["lapeigvals_feat", "icr_feat", "hidden_feat"]
HEADS = ["pca_lr", "icr_mlp", "saplma_mlp"]
EVAL_NAME = {"judges": "judges", "bleurt": "BLEURT", "contains": "containment", "exact_match": "exact match"}
CELL = ["generator", "dataset"]


def annotate_axes(df: pd.DataFrame) -> pd.DataFrame:
    def ax(name):
        if name in PUBLISHED:
            return (*PUBLISHED[name], False)
        p = name.split("+")
        if len(p) >= 2 and p[1] in HEADS:
            return p[0], p[1], name.endswith("+tuned")
        return "charm", "charm", name.endswith("+tuned")
    a = df["detector"].map(ax)
    return df.assign(feature=a.str[0], classifier=a.str[1], tuned=a.str[2])


def flips(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """(share of discordant pairs, Kendall τ-b) between two score vectors over the same items."""
    k = a.index.intersection(b.index)
    a, b = a.loc[k].to_numpy(), b.loc[k].to_numpy()
    disc = conc = 0
    for i, j in combinations(range(len(a)), 2):
        s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
        disc += s < 0
        conc += s > 0
    n = disc + conc
    return (disc / n if n else np.nan), ((conc - disc) / n if n else np.nan)


def cond_scores(df: pd.DataFrame, cond: dict, item: str, level: str) -> dict:
    """{(seed, cell or 'mean'): Series item → AUROC} for one condition."""
    x = df
    for k, v in cond.items():
        x = x[x[k] == v]
    out = {}
    if level == "cell":
        for (s, g, d), z in x.groupby(["seed", *CELL]):
            out[(s, g, d)] = z.groupby(item)["auroc"].mean()
    else:  # mean over the 6 cells within a seed
        for s, z in x.groupby("seed"):
            out[(s,)] = z.groupby(item)["auroc"].mean()
    return out


def compare(df, cond_a, cond_b, item, level):
    """Mean D and τ over seeds × cells between two conditions (same seed, same cell)."""
    A, B = cond_scores(df, cond_a, item, level), cond_scores(df, cond_b, item, level)
    r = [flips(A[k], B[k]) for k in A if k in B]
    return np.nanmean([x[0] for x in r]), np.nanmean([x[1] for x in r]), len(r)


def seed_floor(df, cond, item, level):
    """Mean D and τ between two seeds, same condition and cell."""
    A = cond_scores(df, cond, item, level)
    r = []
    for k1, k2 in combinations(sorted(A), 2):
        if k1[1:] == k2[1:]:  # same cell, different seed
            r.append(flips(A[k1], A[k2]))
    return np.nanmean([x[0] for x in r]), np.nanmean([x[1] for x in r]), len(r)


def anova(df: pd.DataFrame, factors: list[str], focus: str) -> pd.DataFrame:
    """Balanced ANOVA: SS of every main effect and of every focus × other interaction; η² = SS / SS_total."""
    y = df["auroc"].to_numpy()
    g = y.mean()
    tot = ((y - g) ** 2).sum()
    rows, fitted = [], np.full(len(y), g)
    for f in factors:
        m = df.groupby(f)["auroc"].transform("mean").to_numpy() - g
        rows.append({"term": f, "ss": (m ** 2).sum()})
        fitted += m
    for f in factors:
        if f == focus:
            continue
        mi = df.groupby([focus, f])["auroc"].transform("mean").to_numpy()
        ma = df.groupby(focus)["auroc"].transform("mean").to_numpy()
        mb = df.groupby(f)["auroc"].transform("mean").to_numpy()
        e = mi - ma - mb + g
        rows.append({"term": f"{focus} × {f}", "ss": (e ** 2).sum()})
        fitted += e
    rows.append({"term": "rest (other interactions, noise)", "ss": ((y - fitted) ** 2).sum()})
    r = pd.DataFrame(rows)
    r["eta2"] = r["ss"] / tot
    return r


def fmt_ab(d, t, n):
    return f"{d:.3f} | {t:.2f} | {n}"


def main() -> None:
    L = annotate_axes(pd.read_parquet(HERE / "auroc_long.parquet"))
    L["cell"] = L["generator"].str[:5] + "/" + L["dataset"]
    md = ["# What changes the ranking of detectors: labelling, tuning or classifier type?", "",
          "n = 1000 runs, seeds 0–4, 6 generator × dataset cells. Nothing retrained: AUROC recomputed from the "
          "saved out-of-fold predictions against each labelling (mean over the 5 outer folds).", "",
          "**D** = share of detector pairs whose order flips between the two conditions (0 = same ranking, "
          "0.5 = unrelated). **τ** = Kendall τ. Pairs counted per seed × cell (\"per cell\", 30 comparisons) "
          "or on the mean over the 6 cells within a seed (\"mean\", 5 comparisons). **Seed noise floor**: "
          "D between two seeds under the same condition (different questions, folds, classifier seeds); "
          "a factor matters for the ranking only if its D is clearly above it.", ""]

    # sanity: train=eval=judges reproduces the reports
    ps = pd.read_csv(RUNS / "full_001_seeds/tables/per_seed.csv")
    ps = ps[ps["metric"] == "auroc"].rename(columns={"value": "auroc_report"})
    chk = L[(L["train"] == "judges") & (L["eval"] == "judges")].merge(ps, on=["seed", "detector", *CELL])
    md += [f"Check: judge-trained, judge-scored AUROC matches the seeds report on {len(chk)} rows "
           f"(max |Δ| = {np.abs(chk['auroc'] - chk['auroc_report']).max():.1e}).", ""]

    # ------------------------------------------------ 1. evaluation-label effect (trained on judges)
    J = L[L["train"] == "judges"]
    md += ["## 1. Evaluation-label effect: trained on judge labels, scored on another labelling", "",
           "All 20 judge-trained detectors (published, grid, tuned, CHARM ± tuned). Same predictions, only the "
           "labels used to score them change.", "",
           "| Scored on | D per cell | τ per cell | n | D mean | τ mean | n |", "|---|---|---|---|---|---|---|"]
    for ev in ["bleurt", "contains", "exact_match"]:
        c = compare(J, {"eval": "judges"}, {"eval": ev}, "detector", "cell")
        m = compare(J, {"eval": "judges"}, {"eval": ev}, "detector", "mean")
        md.append(f"| {EVAL_NAME[ev]} (vs judges) | {fmt_ab(*c)} | {fmt_ab(*m)} |")
    c = seed_floor(J, {"eval": "judges"}, "detector", "cell")
    m = seed_floor(J, {"eval": "judges"}, "detector", "mean")
    md += [f"| *seed noise floor (judges)* | {fmt_ab(*c)} | {fmt_ab(*m)} |", ""]

    tab = J.groupby(["detector", "eval"])["auroc"].mean().unstack()[["judges", "bleurt", "contains", "exact_match"]]
    rk = tab.rank(ascending=False).astype(int)
    tab = tab.sort_values("judges", ascending=False)
    md += ["Mean AUROC over seeds and cells (rank in brackets), trained on judge labels:", "",
           "| Detector | judges | BLEURT | containment | exact match |", "|---|---|---|---|---|"]
    for det, r in tab.iterrows():
        md.append(f"| {det} | " + " | ".join(f"{r[e]:.3f} ({rk.at[det, e]})" for e in tab.columns) + " |")
    md.append("")

    # ------------------------------------------------ 2. training vs evaluation labels (judges / BLEURT)
    md += ["## 2. Judges vs BLEURT: training-label and evaluation-label effects", "",
           "19 detectors trained on both labellings (charm+tuned has judge training only). Reference: trained "
           "and scored on judges (J→J).", "",
           "| Comparison | What changes | D per cell | τ per cell | n | D mean | τ mean | n |", "|---|---|---|---|---|---|---|---|"]
    both = set(L[L["train"] == "bleurt"]["detector"])
    LB = L[L["detector"].isin(both)]
    for (ta, ea), (tb, eb), what in [(("judges", "judges"), ("judges", "bleurt"), "scoring labels only"),
                                     (("judges", "judges"), ("bleurt", "judges"), "training labels only"),
                                     (("judges", "judges"), ("bleurt", "bleurt"), "both (full BLEURT pipeline)")]:
        a, b = {"train": ta, "eval": ea}, {"train": tb, "eval": eb}
        c, m = compare(LB, a, b, "detector", "cell"), compare(LB, a, b, "detector", "mean")
        md.append(f"| J→J vs {tb[0].upper()}→{eb[0].upper()} | {what} | {fmt_ab(*c)} | {fmt_ab(*m)} |")
    c = seed_floor(LB, {"train": "judges", "eval": "judges"}, "detector", "cell")
    m = seed_floor(LB, {"train": "judges", "eval": "judges"}, "detector", "mean")
    md += [f"| *seed noise floor (J→J)* | | {fmt_ab(*c)} | {fmt_ab(*m)} |", ""]

    # ------------------------------------------------ 3. tuning and classifier type
    G = L[(L["feature"] != "charm") & (L["train"] == L["eval"]) & L["train"].isin(["judges", "bleurt"])]
    md += ["## 3. Classifier tuning and classifier type", "",
           "Grid detectors only (3 features × 3 classifiers × published/tuned), trained and scored on the same "
           "labelling (judges, BLEURT). Results pooled over both labellings.", "",
           "**(a) Ranking of the 3 feature families** (the methods' signals), one ranking per classifier setting:", "",
           "| Change | D per cell | τ per cell | n | D mean | τ mean | n |", "|---|---|---|---|---|---|---|"]

    def pooled(pairs, item, level, data):
        out = [compare(data, a, b, item, level) for a, b in pairs]
        n = sum(o[2] for o in out)
        return (np.average([o[0] for o in out], weights=[o[2] for o in out]),
                np.average([o[1] for o in out], weights=[o[2] for o in out]), n)

    def floors(conds, item, level, data):
        out = [seed_floor(data, c, item, level) for c in conds]
        n = sum(o[2] for o in out)
        return (np.average([o[0] for o in out], weights=[o[2] for o in out]),
                np.average([o[1] for o in out], weights=[o[2] for o in out]), n)

    labs = ["judges", "bleurt"]
    tune_pairs = [({"train": l, "classifier": h, "tuned": False}, {"train": l, "classifier": h, "tuned": True})
                  for l in labs for h in HEADS]
    clf_pairs = [({"train": l, "classifier": h1, "tuned": t}, {"train": l, "classifier": h2, "tuned": t})
                 for l in labs for t in (False, True) for h1, h2 in combinations(HEADS, 2)]
    lab_pairs = [({"train": "judges", "classifier": h, "tuned": t}, {"train": "bleurt", "classifier": h, "tuned": t})
                 for h in HEADS for t in (False, True)]
    conds = [{"train": l, "classifier": h, "tuned": t} for l in labs for h in HEADS for t in (False, True)]
    for name, pairs in [("tuning (published → tuned, same classifier)", tune_pairs),
                        ("classifier type (same tuning)", clf_pairs),
                        ("labelling (judges → BLEURT, train + score)", lab_pairs)]:
        c, m = pooled(pairs, "feature", "cell", G), pooled(pairs, "feature", "mean", G)
        md.append(f"| {name} | {fmt_ab(*c)} | {fmt_ab(*m)} |")
    c, m = floors(conds, "feature", "cell", G), floors(conds, "feature", "mean", G)
    md += [f"| *seed noise floor* | {fmt_ab(*c)} | {fmt_ab(*m)} |", ""]

    md += ["**(b) Ranking of the 9 feature × classifier detectors**, published vs tuned settings "
           "(does tuning reorder the detectors?):", "",
           "| Change | D per cell | τ per cell | n | D mean | τ mean | n |", "|---|---|---|---|---|---|---|"]
    G2 = G.assign(fc=G["feature"] + "+" + G["classifier"])
    tp = [({"train": l, "tuned": False}, {"train": l, "tuned": True}) for l in labs]
    c, m = pooled(tp, "fc", "cell", G2), pooled(tp, "fc", "mean", G2)
    md.append(f"| tuning | {fmt_ab(*c)} | {fmt_ab(*m)} |")
    lp = [({"train": "judges", "tuned": t}, {"train": "bleurt", "tuned": t}) for t in (False, True)]
    c, m = pooled(lp, "fc", "cell", G2), pooled(lp, "fc", "mean", G2)
    md.append(f"| labelling (judges → BLEURT) | {fmt_ab(*c)} | {fmt_ab(*m)} |")
    fl = [{"train": l, "tuned": t} for l in labs for t in (False, True)]
    c, m = floors(fl, "fc", "cell", G2), floors(fl, "fc", "mean", G2)
    md += [f"| *seed noise floor* | {fmt_ab(*c)} | {fmt_ab(*m)} |", ""]

    # ------------------------------------------------ 4. variance decomposition
    A = G.assign(labelling=G["train"])[["auroc", "feature", "classifier", "tuned", "labelling", "cell", "seed"]]
    assert len(A) == 3 * 3 * 2 * 2 * 6 * 5, len(A)
    av = anova(A, ["feature", "classifier", "tuned", "labelling", "cell", "seed"], "feature")
    md += ["## 4. Variance decomposition of AUROC (balanced grid)", "",
           f"{len(A)} AUROCs = 3 features × 3 classifiers × 2 tuning × 2 labellings (judges, BLEURT; train = score) "
           "× 6 cells × 5 seeds. η² = share of the total variance. The **feature × …** rows are what can reorder "
           "the feature families; *feature × seed* is the noise reference.", "",
           "| Term | η² | |", "|---|---|---|"]
    for _, r in av.iterrows():
        md.append(f"| {r['term']} | {100 * r['eta2']:.1f}% | {'█' * int(round(200 * r['eta2'] / av['eta2'].max() / 10))} |")
    md.append("")
    E = J[(J["feature"] != "charm")][["auroc", "feature", "classifier", "tuned", "eval", "cell", "seed"]]
    av2 = anova(E, ["feature", "classifier", "tuned", "eval", "cell", "seed"], "feature")
    md += ["Same, trained on judge labels and scored on each of the 4 labellings (judges, BLEURT, containment, "
           f"exact match; {len(E)} AUROCs):", "", "| Term | η² |", "|---|---|"]
    md += [f"| {r['term']} | {100 * r['eta2']:.1f}% |" for _, r in av2.iterrows()] + [""]

    # ------------------------------------------------ 5. human labels (seed 0)
    hp = HERE / "auroc_human.parquet"
    if hp.exists():
        H = pd.read_parquet(hp)
        lab = {}
        for (g, d), _ in H.groupby(CELL):
            for m in ["judges", "bleurt", "contains", "exact_match"]:
                p = RUNS / "full_001" / ("labels" if m == "judges" else f"labelsets/{m}/labels") / g / f"{d}.parquet"
                x = pd.read_parquet(p, columns=["sample_id", "y"]).set_index("sample_id")["y"]
                lab[(m, g, d)] = x
        for m in ["judges", "bleurt", "contains", "exact_match"]:
            H[f"y_{m}"] = [int(lab[(m, g, d)].get(s)) for g, d, s in zip(H["generator"], H["dataset"], H["sample_id"])]
        md += ["## 5. Scored on the human labels (seed 0, the 100 annotated answers)", "",
               "AUROC of each detector on the annotated answers, scored with the human labels and, on the same answers, "
               "with each automatic labelling. Scores are pooled over the 6 cells (each generator's classifier is "
               "trained on its 3 datasets pooled). 100 answers: AUROC ± ~0.05, so only large reorderings show.", ""]
        for train in ["judges", "bleurt"]:
            h = H[H["train"] == train]
            s = {m: h.groupby("detector").apply(lambda z, m=m: roc_auc_score(z[m], z["score"]), include_groups=False)
                 for m in ["y_human", "y_judges", "y_bleurt", "y_contains", "y_exact_match"]}
            S = pd.DataFrame(s)
            md += [f"Trained on {EVAL_NAME[train]} labels — ranking agreement with the human-scored ranking "
                   f"({len(S)} detectors):", "", "| Scored on (same 100 answers) | D vs human | τ vs human |", "|---|---|---|"]
            for m in ["y_judges", "y_bleurt", "y_contains", "y_exact_match"]:
                d_, t_ = flips(S["y_human"], S[m])
                md.append(f"| {EVAL_NAME[m[2:]]} | {d_:.3f} | {t_:.2f} |")
            top = S.sort_values("y_human", ascending=False).head(5)
            md += ["", "Top 5 by human-scored AUROC: " + ", ".join(f"{d} ({v:.3f})" for d, v in top["y_human"].items()), ""]

    (HERE / "ranking_impact.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
