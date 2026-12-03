"""Figures for the subject-neuron analysis (reads results/summary_<tag>.json, top_terms_<tag>.parquet, tf matrices).

Usage: uv run --frozen --with matplotlib python plots.py [--tag magnitude_q0.95_p0.8]
Writes plots/<tag>/<name>.{png,pdf}.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK2, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#a3a29c", "#fcfcfb", "#e1e0d9"
GEN = {"gemma-3-12b-it": "Gemma-3-12B", "qwen3-14b": "Qwen3-14B"}
GCOL = {"gemma-3-12b-it": SLOTS[0], "qwen3-14b": SLOTS[1]}


def style(ax, grid="x"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)


def save(fig, out, name, note=None):
    if note:
        fig.text(0.01, 0.005, note, fontsize=8.5, color=INK2, ha="left", va="bottom")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(out / f"{name}.png")


def nice(s):
    return s.replace("_", " ").replace(" (United Kingdom)", " (UK)").replace("Intergovernmental Panel on Climate Change", "IPCC") \
        .replace("Computational complexity theory", "Complexity theory").replace(", California", "").replace(", Florida", "")


# 1. observed single-subject terms vs permutation null
def specific_vs_null(S, out):
    for scheme, h in (("broad", 5.2), ("article", 11)):
        fig, axes = plt.subplots(1, 2, figsize=(12, h), facecolor=SURFACE, sharey=False)
        for ax, g in zip(axes, GEN):
            style(ax)
            per = pd.DataFrame(S[g][scheme]["per_subject"]).sort_values("single_subject_terms")
            y = np.arange(len(per))
            ax.barh(y, per["null_p95"], color=GRID, height=0.7, zorder=1, label="shuffled subjects (95th pct)")
            ax.scatter(per["single_subject_terms"], y, s=46, color=GCOL[g], zorder=3, edgecolor=SURFACE, lw=1,
                       label="observed")
            ax.set_yticks(y, [nice(s) for s in per["subject"]], color=INK, fontsize=9 if scheme == "broad" else 8)
            ax.set_xlabel("Terms always active in this subject only", color=INK2)
            ax.set_title(GEN[g], loc="left", fontsize=11, fontweight="bold")
            ax.set_xlim(0, None)
        axes[0].legend(frameon=False, loc="lower right", fontsize=9)
        fig.suptitle("Subject-specific units: observed vs shuffled subject labels", x=0.01, ha="left",
                     fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        save(fig, out, f"1_specific_vs_null_{scheme}")


# 2. layer profile: ubiquitous vs subject-specific always-active terms
def layer_profile(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE, sharey=False)
    for ax, scheme in zip(axes, ("broad", "article")):
        style(ax, grid="y")
        for g in GEN:
            prof = S[g][scheme]["layer_profile"]
            L = len(prof["single_subject"])
            x = (np.arange(L) + 0.5) / L
            for key, ls, lab in (("all_subjects", (0, (4, 2)), "always active in every subject"),
                                 ("single_subject", "-", "always active in one subject")):
                v = np.array(prof[key], float)
                ax.plot(x, v / max(v.sum(), 1), color=GCOL[g], ls=ls, lw=2,
                        label=f"{GEN[g]}: {lab}")
        ax.set_xlabel("Relative depth (layer / number of layers)", color=INK2)
        ax.set_title("8 broad subjects" if scheme == "broad" else "35 articles", loc="left", fontsize=11,
                     fontweight="bold")
    axes[0].set_ylabel("Share of the terms", color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.92), ncols=2, fontsize=9)
    fig.suptitle("Where always-active units sit: ubiquitous ones vs subject-specific ones", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    save(fig, out, "2_layer_profile")


# 3. specificity heatmap: top terms of each broad subject × subjects (tf)
def specificity(S, T, tag, out, top=5):
    fig, axes = plt.subplots(1, 2, figsize=(13, 10), facecolor=SURFACE)
    fig.subplots_adjust(left=0.09, right=0.86, bottom=0.2, top=0.9, wspace=0.28)
    cmap = LinearSegmentedColormap.from_list("seq", BLUES)
    for ax, g in zip(axes, GEN):
        subj = S[g]["broad"]["subjects"]
        tf = np.load(RES / f"{g}_broad_{tag}_tf.npy").astype(np.float32)
        t = T[(T["generator"] == g) & (T["scheme"] == "broad") & (T["rank"] <= top)]
        rows, labels, bounds = [], [], []
        for s in subj:
            z = t[t["subject"] == s].sort_values("rank")
            for _, r in z.iterrows():
                L = len(S[g]["broad"]["layer_profile"]["any"])
                d = tf.shape[1] // 2 // L
                idx = r["layer"] * d + r["dim"] + (0 if r["sign"] == "+" else L * d)
                rows.append(tf[:, idx])
                labels.append(f"L{r['layer']}·{r['dim']}{r['sign']}")
            bounds.append(len(rows))
        M = np.array(rows)
        ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for b in bounds[:-1]:
            ax.axhline(b - 0.5, color=SURFACE, lw=2.5)
        ax.set_xticks(range(len(subj)), [nice(s) for s in subj], rotation=40, ha="right", rotation_mode="anchor",
                      color=INK, fontsize=9)
        ax.set_yticks(range(len(labels)), labels, fontsize=7.5, color=INK2)
        ax.tick_params(length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.set_title(GEN[g], loc="left", fontsize=11, fontweight="bold")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, cax=fig.add_axes([0.89, 0.35, 0.015, 0.4]))
    cb.outline.set_visible(False)
    cb.set_label("tf = share of the subject's answers where the term is active", color=INK2)
    fig.suptitle(f"Top {top} TF-IDF terms of each subject (rows, grouped by subject) and their activity in every subject",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, out, "3_specificity_heatmap", "Term = layer·dim and sign of the activation.")


# 4. stability and decoding
def stability_decoding(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    style(ax, grid="y")
    x = 0
    ticks = []
    for scheme in ("broad", "article"):
        for g in GEN:
            per = pd.DataFrame(S[g][scheme]["per_subject"])
            jo, jn = per["jaccard_split_half"].dropna(), per["jaccard_null"].dropna()
            rng = np.random.default_rng(0)
            ax.scatter(x - 0.15 + rng.uniform(-0.06, 0.06, len(jn)), jn, s=14, color=MUTED, zorder=2)
            ax.scatter(x + 0.15 + rng.uniform(-0.06, 0.06, len(jo)), jo, s=14, color=GCOL[g], alpha=0.6, zorder=2)
            ax.plot([x + 0.05, x + 0.25], [jo.mean()] * 2, color=GCOL[g], lw=3, zorder=3)
            ax.plot([x - 0.25, x - 0.05], [jn.mean()] * 2, color=INK2, lw=3, zorder=3)
            ticks.append((x, f"{GEN[g]}\n{'8 subjects' if scheme == 'broad' else '35 articles'}"))
            x += 1
    ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], color=INK, fontsize=9)
    ax.set_ylabel("Jaccard of the top terms, two halves", color=INK2)
    ax.set_ylim(0, 1)
    ax.set_title("Split-half stability (colour: observed; gray: shuffled)", loc="left", fontsize=11, fontweight="bold")
    ax = axes[1]
    style(ax, grid="y")
    w = 0.36
    for i, scheme in enumerate(("broad", "article")):
        for j, g in enumerate(GEN):
            s = S[g][scheme]
            xi = i * 2.4 + j * 1.1
            ax.bar(xi - w / 2, s["decoding_selected"], w, color=GCOL[g], zorder=2)
            ax.bar(xi + w / 2, s["decoding_random"], w, color=GRID, zorder=2)
            ax.text(xi - w / 2, s["decoding_selected"] + 0.015, f"{s['decoding_selected']:.2f}", ha="center", fontsize=9)
            ax.text(xi + w / 2, s["decoding_random"] + 0.015, f"{s['decoding_random']:.2f}", ha="center", fontsize=9,
                    color=INK2)
            ax.plot([xi - w, xi + w], [s["decoding_chance"]] * 2, color=INK, lw=1.2, ls=(0, (3, 2)))
    ax.set_xticks([0, 1.1, 2.4, 3.5], ["Gemma\n8 subjects", "Qwen\n8 subjects", "Gemma\n35 articles", "Qwen\n35 articles"],
                  color=INK, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Balanced accuracy", color=INK2)
    ax.set_title("Subject decoding: selected units vs random", loc="left", fontsize=11, fontweight="bold")
    hs = [plt.Rectangle((0, 0), 1, 1, color=SLOTS[0], label="selected units (Gemma)"),
          plt.Rectangle((0, 0), 1, 1, color=SLOTS[1], label="selected units (Qwen)"),
          plt.Rectangle((0, 0), 1, 1, color=GRID, label="same number of random units"),
          plt.Line2D([], [], color=INK, ls=(0, (3, 2)), label="chance")]
    ax.legend(handles=hs, frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("Are the subject-specific units reproducible and informative?", x=0.01, ha="left", fontsize=13,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out, "4_stability_decoding")


# 5. hallucination: activity of the subject's units in correct vs hallucinated answers
def hallucination(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), facecolor=SURFACE)
    for ax, g in zip(axes, GEN):
        style(ax)
        per = pd.DataFrame(S[g]["broad"]["per_subject"]).sort_values("auroc_halluc_lower_activity")
        y = np.arange(len(per))
        for yi, (_, r) in zip(y, per.iterrows()):
            ax.plot([r["frac_active_correct"], r["frac_active_halluc"]], [yi, yi], color=GRID, lw=3, zorder=1)
        ax.scatter(per["frac_active_correct"], y, s=55, color=SLOTS[2], zorder=3, label="correct answers", marker="o")
        ax.scatter(per["frac_active_halluc"], y, s=55, color=SLOTS[7], zorder=3, label="hallucinated answers", marker="s")
        for yi, (_, r) in zip(y, per.iterrows()):
            ax.text(1.01, yi, f"AUROC {r['auroc_halluc_lower_activity']:.2f}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8.5, color=INK2)
        ax.set_yticks(y, [nice(s) for s in per["subject"]], color=INK, fontsize=9)
        ax.set_xlabel("Share of the subject's top terms active in the answer", color=INK2)
        ax.set_title(GEN[g], loc="left", fontsize=11, fontweight="bold")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncols=2, fontsize=9.5)
    fig.suptitle("Are a subject's units less active when the answer is a hallucination?", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.02, 0.95, 0.88))
    save(fig, out, "5_hallucination", "AUROC > 0.5: lower activity of the subject's units in hallucinated answers.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="magnitude_q0.95_p0.8")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})
    S = json.loads((RES / f"summary_{a.tag}.json").read_text())
    T = pd.read_parquet(RES / f"top_terms_{a.tag}.parquet")
    out = HERE / "plots" / a.tag
    specific_vs_null(S, out)
    layer_profile(S, out)
    specificity(S, T, a.tag, out)
    stability_decoding(S, out)
    hallucination(S, out)


if __name__ == "__main__":
    main()
    from hbench.tracking import log_plots  # figures also go to W&B (D101; HBENCH_WANDB=0 skips)

    log_plots(HERE)
