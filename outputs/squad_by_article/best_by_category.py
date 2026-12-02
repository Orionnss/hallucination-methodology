"""Best detector per broad subject category of SQuAD v2 (Wikipedia articles grouped by hand).

Same data and pooling as auroc_by_article.py (judge-label runs n = 1000, seeds 0–4, out-of-fold
scores pooled over folds and seeds), but per category: all answers of its articles pooled.
Gap = AUROC(best) − AUROC(second best); its 95% CI and P(gap > 0) come from a paired bootstrap
over answers (2000 resamples). Writes best_by_category.md / auroc_by_category.csv here.
"""

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

from auroc_by_article import DETS, GENS, RUNS, SEEDS, fast_auc

HERE = Path(__file__).resolve().parent
CATEGORY = {
    "History": ["Black_Death", "French_and_Indian_War", "Huguenot", "Imperialism", "Normans", "Yuan_dynasty"],
    "Geography": ["Amazon_rainforest", "Fresno,_California", "Jacksonville,_Florida", "Rhine", "Southern_California",
                  "Victoria_(Australia)", "Warsaw"],
    "Politics & law": ["Civil_disobedience", "European_Union_law", "Intergovernmental_Panel_on_Climate_Change",
                       "Islamism", "Scottish_Parliament"],
    "Economy & business": ["1973_oil_crisis", "Construction", "Economic_inequality", "Sky_(United_Kingdom)"],
    "Physical sciences & maths": ["Force", "Geology", "Oxygen", "Prime_number"],
    "Technology & computing": ["Computational_complexity_theory", "Packet_switching", "Steam_engine"],
    "Biology & medicine": ["Ctenophora", "Immune_system", "Pharmacy"],
    "Education": ["Harvard_University", "Private_school", "University_of_Chicago"],
}
SHORT = {"hidden_feat+icr_mlp+tuned": "hidden+icr_mlp★", "saplma_reimpl": "saplma", "lapeigvals": "lapeigvals",
         "charm+tuned": "charm★", "charm": "charm", "icr_probe": "icr_probe"}


def main() -> None:
    hf = os.environ["HF_HOME"]
    sq = pd.read_parquet(glob.glob(f"{hf}/hub/datasets--rajpurkar--squad_v2/**/validation-*.parquet", recursive=True)[0],
                         columns=["id", "title"]).drop_duplicates("id").set_index("id")["title"]
    cat_of = {t: c for c, ts in CATEGORY.items() for t in ts}
    rows = []
    for g, gname in GENS:
        wide = []
        for s, run in enumerate(SEEDS):
            lab = pd.read_parquet(RUNS / run / "labels" / g / "squad_v2.parquet", columns=["sample_id", "y", "status", "empty_answer"])
            lab = lab[(lab["status"] == "kept") & ~lab["empty_answer"]].set_index("sample_id")["y"].astype(int)
            sc = pd.concat({d: pd.read_parquet(RUNS / run / "predictions" / d / g / "squad_v2.parquet",
                                               columns=["sample_id", "score"]).set_index("sample_id")["score"] for d in DETS}, axis=1)
            wide.append(sc.join(lab.rename("y"), how="inner").reset_index().assign(seed=s))
        P = pd.concat(wide, ignore_index=True)
        P["category"] = P["sample_id"].map(sq).map(cat_of)
        assert P["category"].notna().all(), set(P.loc[P["category"].isna(), "sample_id"].map(sq))
        rng = np.random.default_rng(0)
        groups = list(P.groupby("category")) + [("ALL", P)]
        for cat, z in groups:
            y = z["y"].to_numpy()
            idx = rng.integers(0, len(y), (2000, len(y)))
            boot = {d: fast_auc(y[idx], z[d].to_numpy()[idx]) for d in DETS}
            full = {d: fast_auc(y[None, :], z[d].to_numpy()[None, :])[0] for d in DETS}
            order = sorted(DETS, key=lambda d: -full[d])
            gap = boot[order[0]] - boot[order[1]]
            rows.append({"generator": gname, "category": cat, "n": len(y), "articles": z["sample_id"].map(sq).nunique(),
                         "halluc_rate": y.mean(), "best": order[0], "second": order[1],
                         "gap": full[order[0]] - full[order[1]], "gap_lo": np.nanpercentile(gap, 2.5),
                         "gap_hi": np.nanpercentile(gap, 97.5), "p_best_ahead": float(np.nanmean(gap > 0)),
                         **{f"auroc_{d}": full[d] for d in DETS}})
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "auroc_by_category.csv", index=False)

    G = [n for _, n in GENS]
    cats = list(CATEGORY) + ["ALL"]
    md = ["# SQuAD v2: best detector per subject category", "",
          "Cell: best detector (AUROC gap to the second best, 95% CI of the gap). Bold: the gap's CI excludes 0. ★ tuned.", "",
          "| Category | Articles | " + " | ".join(G) + " |", "|---|---|" + "---|" * len(G)]
    for c in cats:
        cells = []
        for gn in G:
            r = R[(R["generator"] == gn) & (R["category"] == c)].iloc[0]
            txt = f"{SHORT[r['best']]} (+{r['gap']:.3f}, [{r['gap_lo']:+.3f}, {r['gap_hi']:+.3f}])"
            cells.append(f"**{txt}**" if r["gap_lo"] > 0 else txt)
        n_art = int(R[(R["category"] == c)]["articles"].iloc[0])
        md.append(f"| {'**All articles**' if c == 'ALL' else c} | {n_art} | " + " | ".join(cells) + " |")
    md += ["", "AUROC per category (Gemma / Qwen):", "",
           "| Category | n (G / Q) | " + " | ".join(SHORT[d] for d in DETS) + " |", "|---|---|" + "---|" * len(DETS)]
    for c in cats:
        a = R[(R["category"] == c)].set_index("generator")
        md.append(f"| {'**All articles**' if c == 'ALL' else c} | {a.at[G[0], 'n']} / {a.at[G[1], 'n']} | "
                  + " | ".join(f"{a.at[G[0], 'auroc_' + d]:.3f} / {a.at[G[1], 'auroc_' + d]:.3f}" for d in DETS) + " |")
    (HERE / "best_by_category.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
