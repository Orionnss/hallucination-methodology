"""Figures for the question-type analysis (reads auroc_by_qtype_cells.csv next to this script).

Writes plots/<name>.{png,pdf}:
 1 difficulty_heatmap   diverging heatmap: ΔAUROC of each question type vs its dataset, per detector
 2 rank_by_type         line chart: mean rank of each detector within each question type
 3 lead_by_type         strip + mean: lead of the best detector over the next family, per question type
 4 when_forest          forest plot: best detector vs LapEigvals on "when / what year" questions, per cell
Usage: uv run --frozen --with matplotlib python plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

HERE = Path(__file__).resolve().parent
OUT = HERE / "plots"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, SURFACE, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#a3a29c", "#fcfcfb", "#e1e0d9", "#f0efec"
D = ["hidden_feat+icr_mlp+tuned", "saplma_reimpl", "lapeigvals", "charm+tuned", "charm", "icr_probe"]
NAME = {"hidden_feat+icr_mlp+tuned": "hidden + icr_mlp ★", "saplma_reimpl": "saplma", "lapeigvals": "lapeigvals",
        "charm+tuned": "charm ★", "charm": "charm", "icr_probe": "icr_probe"}
# Colour = feature family (as in the other figures); dashes separate two detectors of a family.
STYLE = {"hidden_feat+icr_mlp+tuned": (SLOTS[0], "-"), "saplma_reimpl": (SLOTS[0], (0, (4, 2))),
         "lapeigvals": (SLOTS[1], "-"), "charm+tuned": (SLOTS[3], "-"), "charm": (SLOTS[3], (0, (4, 2))),
         "icr_probe": (SLOTS[2], "-")}
GEN = {"gemma-3-12b-it": "Gemma", "qwen3-14b": "Qwen"}
DS = {"triviaqa": "TriviaQA", "nq_open": "NQ-Open", "squad_v2": "SQuAD v2"}


def style(ax, grid="y"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)


def save(fig, name, note=None):
    if note:
        fig.text(0.01, 0.005, note, fontsize=8.5, color=INK2, ha="left", va="bottom")
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(OUT / f"{name}.png")


def load():
    C = pd.read_csv(HERE / "auroc_by_qtype_cells.csv")
    K = C[C["kept"]].copy()
    cm = K.groupby(["generator", "dataset", "detector"]).apply(lambda z: np.average(z["auroc"], weights=z["n"]),
                                                               include_groups=False).rename("cm")
    K = K.join(cm, on=["generator", "dataset", "detector"])
    K["delta"] = K["auroc"] - K["cm"]
    B = K.groupby(["qtype", "detector"]).apply(lambda z: np.average(z["delta"], weights=z["n"]),
                                               include_groups=False).unstack()[D]
    order = B.mean(1).sort_values().index.tolist()  # hardest first
    return K, B, order


def difficulty_heatmap(K, B, order):
    n = K[K["detector"] == D[0]].groupby("qtype")["n"].sum()
    M = B.loc[order].to_numpy()
    fig, ax = plt.subplots(figsize=(10, 6.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    cmap = LinearSegmentedColormap.from_list("div", ["#b8461b", SLOTS[1], "#f6c3a8", NEUTRAL, "#b5d3f6", SLOTS[0], "#184f95"])
    norm = TwoSlopeNorm(vmin=-0.16, vcenter=0, vmax=0.16)
    ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=9.5,
                    color=SURFACE if abs(v) > 0.07 else INK)
    for x in np.arange(0.5, M.shape[1] - 0.5):
        ax.axvline(x, color=SURFACE, lw=2)
    for y in np.arange(0.5, M.shape[0] - 0.5):
        ax.axhline(y, color=SURFACE, lw=2)
    ax.set_xticks(range(len(D)), [NAME[d] for d in D], color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(order)), [f"{t}  (n = {n[t]:,})" for t in order], color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.8, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("ΔAUROC vs the detector's AUROC on the whole dataset", color=INK2)
    fig.suptitle("How/why/how-many questions are harder for every detector; who questions are easier",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, "1_difficulty_heatmap", "Orange: harder than the dataset average. Blue: easier. Rows from hardest to easiest. ★ tuned.")


def rank_by_type(K, order):
    W = K.pivot_table(index=["qtype", "generator", "dataset"], columns="detector", values="auroc")[D]
    rk = W.rank(axis=1, ascending=False).groupby("qtype").mean().loc[order]
    fig, ax = plt.subplots(figsize=(11, 5.4), facecolor=SURFACE)
    style(ax, grid="x")
    x = np.arange(len(order))
    for d in D:
        col, ls = STYLE[d]
        ax.plot(x, rk[d], color=col, ls=ls, lw=2.2, marker="o", ms=8, mec=SURFACE, mew=2, zorder=3)
    # line-end labels, pushed apart so that none overlaps (min gap 0.3 rank)
    ends = sorted((rk[d].iloc[-1], d) for d in D)
    ys = []
    for y, _ in ends:
        ys.append(max(y, ys[-1] + 0.3) if ys else y)
    for (_, d), y in zip(ends, ys):
        ax.text(x[-1] + 0.12, y, NAME[d], va="center", fontsize=9.5, color=INK)
    w = order.index("when / what year")
    ax.axvspan(w - 0.4, w + 0.4, color=GRID, alpha=0.7, zorder=0, lw=0)
    ax.text(w, 0.55, "LapEigvals\nties the best", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(x, order, color=INK, rotation=20, ha="right")
    ax.set_ylim(6.4, 0.4)
    ax.set_yticks(range(1, 7))
    ax.set_ylabel("Mean rank within the question type (1 = best)", color=INK2)
    ax.set_xlim(-0.4, len(order) - 1 + 1.6)
    fig.suptitle("The ranking of detectors barely depends on the question type", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, "2_rank_by_type", "Question types from hardest (left) to easiest (right). Colour: feature family; ★ tuned.")


def lead_by_type(K, order):
    W = K.pivot_table(index=["qtype", "generator", "dataset"], columns="detector", values="auroc")[D]
    lead = (W[D[0]] - W[["saplma_reimpl", "lapeigvals"]].max(1)).rename("lead").reset_index()
    fig, ax = plt.subplots(figsize=(10, 5.2), facecolor=SURFACE)
    style(ax, grid="x")
    rng = np.random.default_rng(0)
    for i, t in enumerate(order):
        v = lead.loc[lead["qtype"] == t, "lead"].to_numpy()
        col = SLOTS[0] if v.mean() > 0 else SLOTS[1]
        ax.scatter(v, i + rng.uniform(-0.12, 0.12, len(v)), s=26, color=col, alpha=0.45, lw=0, zorder=2)
        ax.scatter([v.mean()], [i], s=120, marker="D", color=col, edgecolor=SURFACE, lw=1.5, zorder=3)
        ax.text(v.mean(), i + 0.22, f"{v.mean():+.3f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.axvline(0, color=INK2, lw=1.2, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(range(len(order)), order, color=INK)
    ax.set_ylim(-0.6, len(order) - 0.3)
    ax.set_xlabel("AUROC of hidden + icr_mlp ★ minus the better of saplma and lapeigvals", color=INK2)
    hs = [plt.Line2D([], [], color=SLOTS[0], marker="D", ls="", ms=8, label="best detector ahead (mean)"),
          plt.Line2D([], [], color=SLOTS[1], marker="D", ls="", ms=8, label="no lead (mean)"),
          plt.Line2D([], [], color=MUTED, marker="o", ls="", ms=5, label="one generator × dataset cell")]
    fig.legend(handles=hs, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncols=3, fontsize=9.5)
    fig.suptitle("The best detector keeps its lead on every question type except dates", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.02, 1, 0.88))
    save(fig, "3_lead_by_type")


def when_forest(K):
    z = K[(K["qtype"] == "when / what year") & K["detector"].isin([D[0], "lapeigvals"])]
    cells = [(g, d) for g in GEN for d in DS]
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=SURFACE)
    style(ax, grid="x")
    for k, (det, col, mk) in enumerate([(D[0], SLOTS[0], "o"), ("lapeigvals", SLOTS[1], "s")]):
        for i, (g, d) in enumerate(cells):
            r = z[(z["detector"] == det) & (z["generator"] == g) & (z["dataset"] == d)].iloc[0]
            y = i + (k - 0.5) * 0.28
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=col, lw=2, alpha=0.6, zorder=2)
            ax.scatter(r["auroc"], y, s=70, color=col, marker=mk, edgecolor=SURFACE, lw=1.5, zorder=3,
                       label=NAME[det] if i == 0 else None)
    ax.set_yticks(range(len(cells)), [f"{GEN[g]} / {DS[d]}  (n = {int(z[(z['generator'] == g) & (z['dataset'] == d)]['n'].iloc[0])})"
                                      for g, d in cells], color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("AUROC on when / what year questions (95% CI)", color=INK2)
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    fig.suptitle("On date questions, LapEigvals matches the best detector", x=0.01, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, "4_when_forest")


def main():
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "font.family": "DejaVu Sans"})
    K, B, order = load()
    difficulty_heatmap(K, B, order)
    rank_by_type(K, order)
    lead_by_type(K, order)
    when_forest(K)


if __name__ == "__main__":
    main()
    from hbench.tracking import log_plots  # figures also go to W&B (D101; HBENCH_WANDB=0 skips)

    log_plots(HERE)
