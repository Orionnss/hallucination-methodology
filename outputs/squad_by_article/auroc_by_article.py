"""AUROC per Wikipedia article (SQuAD v2 `title`) instead of per dataset.

Saved out-of-fold predictions of the n = 1000 judge-label runs (seeds 0–4), trained and scored on
judge labels. An article has ~30 answers per seed, too few for a per-fold AUROC, so the AUROC of an
article pools its out-of-fold scores over the 5 folds and the 5 seeds (~150 answers; a question
drawn by several seeds counts once per seed). 95% CI: bootstrap over answers (1000 resamples).
Writes auroc_by_article.csv and auroc_by_article.md next to this script.
"""

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RUNS = Path("/project/home/p201468/u101970-halluc/hbench/runs")
SEEDS = ["full_001", "full_001_seed1", "full_001_seed2", "full_001_seed3", "full_001_seed4"]
GENS = [("gemma-3-12b-it", "Gemma-3-12B"), ("qwen3-14b", "Qwen3-14B")]
DETS = ["hidden_feat+icr_mlp+tuned", "saplma_reimpl", "lapeigvals", "charm+tuned", "charm", "icr_probe"]
HERE = Path(__file__).resolve().parent


def fast_auc(y, s):
    """AUROC via ranks (ties averaged), vectorised over bootstrap rows: y, s of shape (B, n)."""
    r = pd.DataFrame(s.T).rank().to_numpy().T
    n1 = y.sum(1)
    n0 = y.shape[1] - n1
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((r * y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def main() -> None:
    hf = os.environ["HF_HOME"]
    sq = pd.read_parquet(glob.glob(f"{hf}/hub/datasets--rajpurkar--squad_v2/**/validation-*.parquet", recursive=True)[0],
                         columns=["id", "title"]).drop_duplicates("id").set_index("id")["title"]
    rows = []
    for g, gname in GENS:
        parts = []
        for s, run in enumerate(SEEDS):
            lab = pd.read_parquet(RUNS / run / "labels" / g / "squad_v2.parquet", columns=["sample_id", "y", "status", "empty_answer"])
            lab = lab[(lab["status"] == "kept") & ~lab["empty_answer"]].set_index("sample_id")["y"].astype(int)
            for det in DETS:
                p = pd.read_parquet(RUNS / run / "predictions" / det / g / "squad_v2.parquet", columns=["sample_id", "score"])
                p = p.join(lab.rename("y_eval"), on="sample_id", how="inner")
                parts.append(p.assign(seed=s, detector=det))
        P = pd.concat(parts)
        P["title"] = P["sample_id"].map(sq)
        assert P["title"].notna().all()
        rng = np.random.default_rng(0)
        for (det, title), z in P.groupby(["detector", "title"]):
            y, sc = z["y_eval"].to_numpy(), z["score"].to_numpy()
            auc = roc_auc_score(y, sc) if 0 < y.sum() < len(y) else np.nan
            idx = rng.integers(0, len(y), (1000, len(y)))
            b = fast_auc(y[idx], sc[idx])
            lo, hi = np.nanpercentile(b, [2.5, 97.5]) if np.isfinite(b).any() else (np.nan, np.nan)
            rows.append({"generator": gname, "detector": det, "title": title.replace("_", " "), "n": len(y),
                         "halluc_rate": y.mean(), "auroc": auc, "ci_low": lo, "ci_high": hi})
        # whole dataset, same pooling, for reference
        for det, z in P.groupby("detector"):
            rows.append({"generator": gname, "detector": det, "title": "ALL (pooled)", "n": len(z),
                         "halluc_rate": z["y_eval"].mean(), "auroc": roc_auc_score(z["y_eval"], z["score"]),
                         "ci_low": np.nan, "ci_high": np.nan})
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "auroc_by_article.csv", index=False)

    md = ["# SQuAD v2: AUROC per Wikipedia article", ""]
    best = DETS[0]
    for _, gname in GENS:
        x = R[R["generator"] == gname]
        w = x.pivot(index="title", columns="detector", values="auroc")[DETS]
        info = x[x["detector"] == best].set_index("title")
        order = info.drop("ALL (pooled)").sort_values("auroc", ascending=False).index.tolist() + ["ALL (pooled)"]
        md += [f"## {gname}", "",
               "| Article | n | Halluc. | " + " | ".join(DETS) + f" | 95% CI ({best}) |",
               "|---|---|---|" + "---|" * len(DETS) + "---|"]
        for t in order:
            r = info.loc[t]
            ci = f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]" if np.isfinite(r["ci_low"]) else ""
            name = f"**{t}**" if t.startswith("ALL") else t
            md.append(f"| {name} | {int(r['n'])} | {100 * r['halluc_rate']:.0f}% | "
                      + " | ".join(f"{w.at[t, d]:.3f}" for d in DETS) + f" | {ci} |")
        md.append("")
    (HERE / "auroc_by_article.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
