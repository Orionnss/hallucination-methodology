"""Pairwise Cohen's κ between labelling methods, one 3 × 3 matrix per generator.

Methods: LLM judges (plurality), BLEURT (D94), containment (D98). For each generator and seed
(n = 1000 runs, seeds 0–4), κ is computed on the answers of its 3 datasets that both methods label
(judges: status kept; all: non-empty answer). Entries: mean ± std of κ over the 5 seeds. Read-only.
Usage: uv run --frozen --with matplotlib python plot_kappa_matrix.py → kappa_matrix.{png,pdf} here.
"""

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import cohen_kappa_score

RUNS = Path("/project/home/p201468/u101970-halluc/hbench/runs")
SEEDS = ["full_001", "full_001_seed1", "full_001_seed2", "full_001_seed3", "full_001_seed4"]
GENS = [("gemma-3-12b-it", "Gemma-3-12B"), ("qwen3-14b", "Qwen3-14B")]
DATASETS = ["triviaqa", "nq_open", "squad_v2"]
METHODS = [("judges", "LLM judges"), ("bleurt", "BLEURT"), ("contains", "Containment")]
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK2, SURFACE, MUTED = "#0b0b0b", "#52514e", "#fcfcfb", "#f0efec"
OUT = Path(__file__).resolve().parent


def labels(run: str, method: str, g: str) -> pd.Series:
    """y per gen_key over the 3 datasets, only answers this method labels."""
    parts = []
    for d in DATASETS:
        p = RUNS / run / ("labels" if method == "judges" else f"labelsets/{method}/labels") / g / f"{d}.parquet"
        x = pd.read_parquet(p)
        x = x[(x["status"] == "kept") & ~x["empty_answer"]]
        parts.append(x.set_index("gen_key")["y"].astype(int))
    return pd.concat(parts)


def main() -> None:
    cmap = LinearSegmentedColormap.from_list("seq_blue", BLUES)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.9), facecolor=SURFACE)
    k = len(METHODS)
    for ax, (g, gname) in zip(axes, GENS):
        lab = {run: {m: labels(run, m, g) for m, _ in METHODS} for run in SEEDS}
        mean, std = np.full((k, k), np.nan), np.full((k, k), np.nan)
        for i, j in combinations(range(k), 2):
            ks = []
            for run in SEEDS:
                a, b = lab[run][METHODS[i][0]], lab[run][METHODS[j][0]]
                c = a.index.intersection(b.index)
                ks.append(cohen_kappa_score(a.loc[c], b.loc[c]))
            mean[i, j] = mean[j, i] = np.mean(ks)
            std[i, j] = std[j, i] = np.std(ks, ddof=1)
        shown = np.where(np.eye(k, dtype=bool), np.nan, mean)
        ax.imshow(np.ones((k, k)), cmap=LinearSegmentedColormap.from_list("m", [MUTED, MUTED]))  # diagonal backdrop
        ax.imshow(np.ma.masked_invalid(shown), cmap=cmap, vmin=0, vmax=1)
        for i in range(k):
            for j in range(k):
                if i == j:
                    ax.text(j, i, "—", ha="center", va="center", color=INK2, fontsize=12)
                else:
                    ax.text(j, i, f"{mean[i, j]:.2f}\n± {std[i, j]:.2f}", ha="center", va="center", fontsize=11,
                            color=SURFACE if mean[i, j] > 0.55 else INK, fontweight="bold")
        for x in np.arange(0.5, k - 0.5):  # 2px surface gaps between cells
            ax.axhline(x, color=SURFACE, lw=2)
            ax.axvline(x, color=SURFACE, lw=2)
        names = [n for _, n in METHODS]
        ax.set_xticks(range(k), names)
        ax.set_yticks(range(k), names)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(gname, fontsize=12, fontweight="bold", pad=10)
    fig.suptitle("Pairwise Cohen's κ between labelling methods (n = 1000 per dataset, 3 datasets pooled)", fontsize=12)
    fig.text(0.5, 0.015, "κ per seed on the answers both methods label; mean ± std over seeds 0–4.", ha="center", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"kappa_matrix.{ext}", dpi=200, facecolor=SURFACE)
    print(OUT / "kappa_matrix.png")


if __name__ == "__main__":
    main()
    from hbench.tracking import log_plots  # figures also go to W&B (D101; HBENCH_WANDB=0 skips)

    log_plots(OUT)
