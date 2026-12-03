"""Agreement of each labelling with the human annotation: Cohen's κ per generator, with 95% CI.

Reads kappa.csv (written by tools/annotate.py) next to this script; writes human_kappa.{png,pdf}.
Usage: uv run --frozen --with matplotlib python plot_human_kappa.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METHODS = [("LLM judges (plurality)", "LLM judges\n(plurality)"), ("judge qwen3.8-27b", "Qwen3.8-27B\njudge"),
           ("judge gemma-4-31b-it", "Gemma-4-31B\njudge"), ("judge gpt-oss-20b", "gpt-oss-20B\njudge"),
           ("Containment", "Containment"), ("Exact match", "Exact match"), ("BLEURT", "BLEURT")]
GENS = [("gemma-3-12b-it", "Gemma-3-12B", "#2a78d6"), ("qwen3-14b", "Qwen3-14B", "#eb6834")]  # categorical slots 1, 2
INK, INK2, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e1e0d9"


def main() -> None:
    r = pd.read_csv(HERE / "kappa.csv").set_index(["method", "generator"])
    n = {g: int(r.loc[(METHODS[0][0], g), "n"]) for g, _, _ in GENS}
    plt.rcParams.update({"font.size": 10, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(11, 5.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    x = np.arange(len(METHODS))
    w = 0.38
    for k, (g, gname, col) in enumerate(GENS):
        off = (k - 0.5) * (w + 0.02)  # 2-unit gap between the pair of bars
        kap = np.array([r.loc[(m, g), "kappa"] for m, _ in METHODS])
        lo = np.array([r.loc[(m, g), "ci_low"] for m, _ in METHODS])
        hi = np.array([r.loc[(m, g), "ci_high"] for m, _ in METHODS])
        ax.bar(x + off, kap, w, color=col, label=f"{gname} (n = {n[g]})", zorder=2)
        ax.errorbar(x + off, kap, yerr=[kap - lo, hi - kap], fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3, zorder=3)
        for xi, v, h in zip(x + off, kap, hi):
            ax.text(xi, h + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.axvline(3.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.text(1.5, 1.13, "LLM judges", ha="center", fontsize=10, color=INK2)
    ax.text(5.0, 1.13, "Reference-matching metrics", ha="center", fontsize=10, color=INK2)
    ax.set_xticks(x, [lab for _, lab in METHODS])
    ax.set_ylim(0, 1.2)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Cohen's κ with the human labels", color=INK2)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncols=2, borderaxespad=0.3)
    ax.set_title("Agreement of each labelling with a human annotation (100 answers, run full_001)",
                 fontsize=12, fontweight="bold", pad=30, loc="left")
    fig.text(0.01, 0.01, "Bars: Cohen's κ. Whiskers: 95% bootstrap CI over the annotated answers (2000 resamples). "
             "One human annotator, blind to the automatic labels.", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"human_kappa.{ext}", dpi=200, facecolor=SURFACE)
    print(HERE / "human_kappa.png")


if __name__ == "__main__":
    main()
    from hbench.tracking import log_plots  # figures also go to W&B (D101; HBENCH_WANDB=0 skips)

    log_plots(HERE)
