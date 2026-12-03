"""Confusion matrices of each automatic labelling against the LLM-judge labels, with Cohen's κ.

Rows of the figure: containment (D98), exact match (D97), BLEURT (D94). Columns: the 6 generator ×
dataset cells. Each 2 × 2 matrix pools the answers of the n = 1000 runs (seeds 0–4) that both
labellings label (judge status kept, non-empty answer); entries are % of those answers. κ in each
title is the mean ± std over the 5 seeds of the per-seed κ (as in labelling_stats). Read-only.
Usage: python plot_label_agreement.py   → label_agreement.{png,pdf} next to this script.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import cohen_kappa_score

RUNS = Path("/project/home/p201468/u101970-halluc/hbench/runs")
SEEDS = {0: "full_001", 1: "full_001_seed1", 2: "full_001_seed2", 3: "full_001_seed3", 4: "full_001_seed4"}
CELLS = [(g, d) for g in ("gemma-3-12b-it", "qwen3-14b") for d in ("triviaqa", "nq_open", "squad_v2")]
GEN = {"gemma-3-12b-it": "Gemma-3-12B", "qwen3-14b": "Qwen3-14B"}
DS = {"triviaqa": "TriviaQA", "nq_open": "NQ-Open", "squad_v2": "SQuAD v2"}
METHODS = [("contains", "Containment"), ("exact_match", "Exact match"), ("bleurt", "BLEURT")]
# Sequential blue ramp (light → dark) of the reference palette; ink tokens for text.
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
OUT = Path(__file__).resolve().parent


def pairs(run: str, method: str, g: str, d: str) -> tuple[np.ndarray, np.ndarray]:
    j = pd.read_parquet(RUNS / run / "labels" / g / f"{d}.parquet")
    a = pd.read_parquet(RUNS / run / "labelsets" / method / "labels" / g / f"{d}.parquet")
    j = j[(j["status"] == "kept") & ~j["empty_answer"]].set_index("gen_key")["y"]
    a = a[~a["empty_answer"]].set_index("gen_key")["y"]
    k = j.index.intersection(a.index)
    return j.loc[k].astype(int).to_numpy(), a.loc[k].astype(int).to_numpy()


def main() -> None:
    cmap = LinearSegmentedColormap.from_list("seq_blue", BLUES)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(len(METHODS), len(CELLS), figsize=(15, 7.6), facecolor=SURFACE)
    for r, (m, mname) in enumerate(METHODS):
        for c, (g, d) in enumerate(CELLS):
            ax = axes[r, c]
            M = np.zeros((2, 2))
            kappas = []
            for run in SEEDS.values():
                yj, ya = pairs(run, m, g, d)
                for i in (0, 1):
                    for k in (0, 1):
                        M[i, k] += np.sum((yj == i) & (ya == k))
                kappas.append(cohen_kappa_score(yj, ya))
            P = 100 * M / M.sum()
            ax.imshow(P, cmap=cmap, vmin=0, vmax=70)
            for i in (0, 1):
                for k in (0, 1):
                    ax.text(k, i, f"{P[i, k]:.1f}%", ha="center", va="center", fontsize=10,
                            color=SURFACE if P[i, k] > 35 else INK, fontweight="bold" if i == k else "normal")
            # 2px surface gap between the four fills
            for x in (0.5,):
                ax.axhline(x, color=SURFACE, lw=2)
                ax.axvline(x, color=SURFACE, lw=2)
            ax.set_xticks([0, 1], ["correct", "halluc."] if r == len(METHODS) - 1 else ["", ""])
            ax.set_yticks([0, 1], ["correct", "halluc."] if c == 0 else ["", ""])
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            km, ks = np.mean(kappas), np.std(kappas, ddof=1)
            agree = 100 * (M[0, 0] + M[1, 1]) / M.sum()
            ax.set_title(f"κ = {km:.2f} ± {ks:.2f}   ({agree:.0f}% agree)", fontsize=9, color=INK)
            if r == 0:
                ax.annotate(f"{GEN[g]} / {DS[d]}", (0.5, 1.32), xycoords="axes fraction", ha="center", fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{mname}\n\nJudges", fontsize=10)
                ax.yaxis.label.set_color(INK)
            if r == len(METHODS) - 1:
                ax.set_xlabel("Automatic label")
    fig.suptitle("Automatic labels vs LLM-judge labels (n = 1000 per cell, seeds 0–4 pooled)", fontsize=12, y=0.995)
    fig.text(0.5, 0.005, "Cells: % of answers labelled by both. Diagonal (bold) = agreement. κ: Cohen's kappa, mean ± std over the 5 seeds.",
             ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"label_agreement.{ext}", dpi=200, facecolor=SURFACE)
    print(OUT / "label_agreement.png")


if __name__ == "__main__":
    main()
    from hbench.tracking import log_plots  # figures also go to W&B (D101; HBENCH_WANDB=0 skips)

    log_plots(OUT)
