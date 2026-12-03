"""Figures for the ranking-impact analysis (reads auroc_long.parquet / auroc_human.parquet).

Writes plots/<name>.{png,pdf}:
 1 rank_bump          bump chart: rank of each detector when scored on each labelling
 2 flip_rates         strip + mean: pairwise flip rate D of each factor vs the seed noise floor
 3 variance_shares    horizontal bars: η² of the balanced ANOVA terms
 4 classifier_interaction  interaction lines: AUROC by classifier, feature, published/tuned
 5 rescore_scatter    scatter small multiples: AUROC scored on judges vs on each other labelling
 6 tau_heatmap        heatmap: Kendall τ between rankings under every train → score combination
 7 human_dotplot      Cleveland dot plot: AUROC on the 100 human-annotated answers
 8 flip_by_cell       box plots: D vs judges per generator × dataset cell
Usage: uv run --frozen --with matplotlib python plots.py
"""

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score

import analyse as A

HERE = Path(__file__).resolve().parent
OUT = HERE / "plots"
RUNS = A.RUNS
# Reference palette: categorical slots in fixed order, sequential blue ramp, ink and surface tokens.
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK2, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#a3a29c", "#fcfcfb", "#e1e0d9"
FAM = {"hidden_feat": ("Hidden states", SLOTS[0]), "lapeigvals_feat": ("LapEigvals", SLOTS[1]),
       "icr_feat": ("ICR", SLOTS[2]), "charm": ("CHARM", SLOTS[3])}
# Labellings: the 4-slot subset of the palette with the best all-pairs separation (normal ΔE ≥ 20.8, CVD ΔE ≥ 7.2,
# OKLab; checked in Python as node is unavailable). CVD 6–8 needs a second cue: marker shape (plot 7), position (plot 8).
LABCOL = {"judges": SLOTS[6], "contains": SLOTS[5], "bleurt": SLOTS[7], "exact_match": SLOTS[3]}
LABMARK = {"judges": "o", "contains": "s", "bleurt": "^", "exact_match": "v"}
EVALS = [("judges", "Judges"), ("contains", "Containment"), ("bleurt", "BLEURT"), ("exact_match", "Exact match")]
CLF = {"pca_lr": "PCA + LR", "icr_mlp": "ICR MLP", "saplma_mlp": "SAPLMA MLP"}
CELLS = [(g, d) for g in ("gemma-3-12b-it", "qwen3-14b") for d in ("triviaqa", "nq_open", "squad_v2")]
CELL_NAME = {"gemma-3-12b-it": "Gemma", "qwen3-14b": "Qwen", "triviaqa": "TriviaQA", "nq_open": "NQ-Open", "squad_v2": "SQuAD v2"}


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


def fam(det: str, L: pd.DataFrame) -> str:
    return L.loc[L["detector"] == det, "feature"].iloc[0]


def short(det: str) -> str:
    return (det.replace("_feat", "").replace("+tuned", " ★").replace("+", " + ")
            .replace("saplma_reimpl", "saplma (published)").replace("lapeigvals", "lapeigvals")
            .replace("icr_probe", "icr_probe (published)"))


def compare_list(df, a, b, item, level):
    X, Y = A.cond_scores(df, a, item, level), A.cond_scores(df, b, item, level)
    return [A.flips(X[k], Y[k])[0] for k in X if k in Y]


def floor_list(df, cond, item, level):
    X = A.cond_scores(df, cond, item, level)
    return [A.flips(X[k1], X[k2])[0] for k1, k2 in combinations(sorted(X), 2) if k1[1:] == k2[1:]]


# ---------------------------------------------------------------- 1. bump chart
def rank_bump(L):
    J = L[L["train"] == "judges"]
    tab = J.groupby(["detector", "eval"])["auroc"].mean().unstack()[[e for e, _ in EVALS]]
    rk = tab.rank(ascending=False)
    fig, ax = plt.subplots(figsize=(11, 8.2), facecolor=SURFACE)
    style(ax, grid=None)
    x = np.arange(len(EVALS))
    order = rk.sort_values("judges").index
    for det in order:
        f = fam(det, L)
        col = FAM[f][1]
        tuned = det.endswith("+tuned")
        ax.plot(x, rk.loc[det], color=col, lw=2, ls="-" if tuned or f == "charm" and tuned else ("-" if tuned else (0, (4, 2))),
                marker="o", ms=8, mec=SURFACE, mew=2, zorder=3, alpha=0.95)
        ax.text(-0.08, rk.loc[det, "judges"], short(det), ha="right", va="center", fontsize=8.5, color=INK)
        ax.text(x[-1] + 0.08, rk.loc[det, "exact_match"], short(det), ha="left", va="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [n for _, n in EVALS], fontsize=11, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks([])
    ax.set_ylim(20.6, 0.4)
    ax.set_xlim(-1.35, len(EVALS) - 1 + 1.35)
    for s in ax.spines.values():
        s.set_visible(False)
    for xi in x:
        ax.axvline(xi, color=GRID, lw=0.8, zorder=0)
    handles = [plt.Line2D([], [], color=c, lw=2.5, marker="o", ms=7, label=n) for n, c in FAM.values()]
    handles += [plt.Line2D([], [], color=INK2, lw=2, label="tuned (★)"),
                plt.Line2D([], [], color=INK2, lw=2, ls=(0, (4, 2)), label="published settings")]
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncols=6, fontsize=9.5)
    fig.suptitle("Rank of each detector when the same predictions are scored on each labelling", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.01, 0.935, "Rank by mean AUROC (1 = best). Exact match promotes the ICR detectors.", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.01, 1, 0.93))
    save(fig, "1_rank_bump")


# ---------------------------------------------------------------- 2. flip rates vs noise floor
def flip_rates(L):
    J = L[L["train"] == "judges"]
    both = set(L[L["train"] == "bleurt"]["detector"])
    LB = L[L["detector"].isin(both)]
    G = L[(L["feature"] != "charm") & (L["train"] == L["eval"])]
    H = list(A.HEADS)
    panels = [
        ("Ranking of the 20 detectors", [
            ("Scored on containment", compare_list(J, {"eval": "judges"}, {"eval": "contains"}, "detector", "mean")),
            ("Trained on BLEURT\n(scored on judges)", compare_list(LB, {"train": "judges", "eval": "judges"},
                                                                    {"train": "bleurt", "eval": "judges"}, "detector", "mean")),
            ("Scored on BLEURT", compare_list(J, {"eval": "judges"}, {"eval": "bleurt"}, "detector", "mean")),
            ("Scored on exact match", compare_list(J, {"eval": "judges"}, {"eval": "exact_match"}, "detector", "mean")),
        ], floor_list(J, {"eval": "judges"}, "detector", "mean")),
        ("Ranking of the 3 feature families", [
            ("Labelling\n(judges → BLEURT)", sum((compare_list(G, {"train": "judges", "classifier": h, "tuned": t},
                                                                 {"train": "bleurt", "classifier": h, "tuned": t}, "feature", "mean")
                                                  for h in H for t in (False, True)), [])),
            ("Tuning\n(published → tuned)", sum((compare_list(G, {"train": l, "classifier": h, "tuned": False},
                                                               {"train": l, "classifier": h, "tuned": True}, "feature", "mean")
                                                  for l in ("judges", "bleurt") for h in H), [])),
            ("Classifier type", sum((compare_list(G, {"train": l, "classifier": a, "tuned": t},
                                                  {"train": l, "classifier": b, "tuned": t}, "feature", "mean")
                                     for l in ("judges", "bleurt") for t in (False, True) for a, b in combinations(H, 2)), [])),
        ], sum((floor_list(G, {"train": l, "classifier": h, "tuned": t}, "feature", "mean")
                for l in ("judges", "bleurt") for h in H for t in (False, True)), [])),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.1, 1]})
    rng = np.random.default_rng(0)
    for ax, (title, rows, floor) in zip(axes, panels):
        style(ax, grid="x")
        fm, fs = np.mean(floor), np.std(floor)
        ax.axvspan(max(fm - fs, 0), fm + fs, color=GRID, alpha=0.8, zorder=0, lw=0)
        ax.axvline(fm, color=INK2, lw=1.2, ls=(0, (3, 2)), zorder=1)
        ax.text(fm, len(rows) - 0.35, f" seed noise floor\n {fm:.3f}", fontsize=8.5, color=INK2, va="bottom", ha="left")
        for i, (name, vals) in enumerate(rows):
            vals = np.asarray(vals)
            y = i + rng.uniform(-0.12, 0.12, len(vals))
            above = vals.mean() > fm + fs
            col = SLOTS[1] if above else SLOTS[0]
            ax.scatter(vals, y, s=18, color=col, alpha=0.45, lw=0, zorder=2)
            ax.scatter([vals.mean()], [i], s=110, marker="D", color=col, edgecolor=SURFACE, lw=1.5, zorder=3)
            ax.text(vals.mean(), i + 0.22, f"{vals.mean():.3f}", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK, fontsize=9.5)
        ax.set_ylim(-0.6, len(rows) - 0.4 + 0.6)
        ax.set_xlim(left=0)
        ax.set_xlabel("D = share of pairs whose order flips (0 = same ranking, 0.5 = unrelated)", color=INK2, fontsize=9)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    handles = [plt.Line2D([], [], color=SLOTS[0], marker="D", ls="", ms=8, label="within the seed noise (mean ± 1 sd)"),
               plt.Line2D([], [], color=SLOTS[1], marker="D", ls="", ms=8, label="above the seed noise"),
               plt.Line2D([], [], color=MUTED, marker="o", ls="", ms=5, label="one comparison (seed or setting)")]
    fig.legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncols=3, fontsize=9)
    fig.suptitle("How much each factor reorders the ranking, compared with changing the seed", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    save(fig, "2_flip_rates", "Diamonds: mean. Gray band: seed noise floor, mean ± 1 sd.")


# ---------------------------------------------------------------- 3. variance shares
def variance_shares(L):
    G = L[(L["feature"] != "charm") & (L["train"] == L["eval"])].assign(labelling=lambda x: x["train"])
    J = L[(L["train"] == "judges") & (L["feature"] != "charm")]
    a1 = A.anova(G[["auroc", "feature", "classifier", "tuned", "labelling", "cell", "seed"]],
                 ["feature", "classifier", "tuned", "labelling", "cell", "seed"], "feature")
    a2 = A.anova(J[["auroc", "feature", "classifier", "tuned", "eval", "cell", "seed"]].rename(columns={"eval": "labelling"}),
                 ["feature", "classifier", "tuned", "labelling", "cell", "seed"], "feature")
    names = {"feature": "Feature family", "classifier": "Classifier type", "tuned": "Tuning", "labelling": "Labelling",
             "cell": "Generator × dataset", "seed": "Seed", "feature × classifier": "Feature × classifier",
             "feature × tuned": "Feature × tuning", "feature × labelling": "Feature × labelling",
             "feature × cell": "Feature × generator/dataset", "feature × seed": "Feature × seed (noise)",
             "rest (other interactions, noise)": "Other interactions + noise"}
    order = ["feature × labelling", "feature × classifier", "feature × tuned", "feature × cell", "feature × seed",
             "feature", "cell", "labelling", "classifier", "tuned", "seed", "rest (other interactions, noise)"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), facecolor=SURFACE, sharey=True)
    for ax, (a, title) in zip(axes, [(a1, "Judges vs BLEURT\n(trained and scored on the same labels)"),
                                     (a2, "Trained on judges,\nscored on 4 labellings")]):
        style(ax, grid="x")
        v = a.set_index("term")["eta2"].reindex(order) * 100
        cols = [SLOTS[1] if t.startswith("feature ×") and "seed" not in t else
                (MUTED if "seed" in t or t.startswith("rest") else SLOTS[0]) for t in order]
        y = np.arange(len(order))[::-1]
        ax.barh(y, v.values, color=cols, height=0.7, zorder=2)
        for yi, val in zip(y, v.values):
            ax.text(val + 0.6, yi, f"{val:.1f}%", va="center", fontsize=9, color=INK)
        ax.axhline(len(order) - 5.5, color=GRID, lw=1)
        ax.set_yticks(y, [names[t] for t in order], color=INK)
        ax.set_xlim(0, 52)
        ax.set_xlabel("η² = share of the total AUROC variance (%)", color=INK2)
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
    hs = [plt.Rectangle((0, 0), 1, 1, color=SLOTS[1], label="feature × factor: can reorder the features"),
          plt.Rectangle((0, 0), 1, 1, color=SLOTS[0], label="main effect: shifts every detector alike"),
          plt.Rectangle((0, 0), 1, 1, color=MUTED, label="seed / residual noise")]
    fig.legend(handles=hs, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncols=3, fontsize=9.5)
    fig.suptitle("Where the AUROC variance comes from: the feature dominates, labelling reorders most",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.01, 1, 0.88))
    save(fig, "3_variance_shares")


# ---------------------------------------------------------------- 4. interaction plot
def classifier_interaction(L):
    G = L[(L["feature"] != "charm") & (L["train"] == "judges") & (L["eval"] == "judges")]
    m = G.groupby(["tuned", "feature", "classifier", "seed"])["auroc"].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), facecolor=SURFACE, sharey=True)
    x = np.arange(3)
    for ax, tuned in zip(axes, (False, True)):
        style(ax)
        for f in ["hidden_feat", "lapeigvals_feat", "icr_feat"]:
            z = m[(m["tuned"] == tuned) & (m["feature"] == f)].groupby("classifier")["auroc"]
            mu, sd = z.mean().reindex(CLF), z.std().reindex(CLF)
            ax.errorbar(x, mu, yerr=sd, color=FAM[f][1], lw=2, marker="o", ms=8, mec=SURFACE, mew=2, capsize=3, zorder=3)
            ax.text(2.12, mu.iloc[-1], FAM[f][0], color=INK, fontsize=9.5, va="center")
        if not tuned:
            ax.annotate("published PCA + LR on hidden\nstates falls below LapEigvals",
                        xy=(0, m[(~m["tuned"]) & (m["feature"] == "hidden_feat") & (m["classifier"] == "pca_lr")]["auroc"].mean()),
                        xytext=(0.35, 0.715), fontsize=9, color=INK2,
                        arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 1})
        ax.set_xticks(x, CLF.values(), color=INK)
        ax.set_xlim(-0.3, 2.75)
        ax.set_title("Published classifier settings" if not tuned else "Tuned classifiers (inner CV)", loc="left",
                     fontsize=11, fontweight="bold")
    axes[0].set_ylabel("AUROC (mean ± sd)", color=INK2)
    fig.suptitle("Tuning removes the only classifier effect on the feature ranking", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, "4_classifier_interaction")


# ---------------------------------------------------------------- 5. scatter small multiples
def rescore_scatter(L):
    J = L[L["train"] == "judges"]
    tab = J.groupby(["detector", "eval"])["auroc"].mean().unstack()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), facecolor=SURFACE, sharex=True, sharey=True)
    lo, hi = 0.63, 0.85
    for ax, (ev, name) in zip(axes, EVALS[1:]):
        style(ax, grid="both")
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls=(0, (3, 2)), zorder=1)
        for det, r in tab.iterrows():
            f = fam(det, L)
            ax.scatter(r["judges"], r[ev], s=70, color=FAM[f][1], edgecolor=SURFACE, lw=1.5, zorder=3,
                       marker="o" if det.endswith("+tuned") else "s")
        tau = A.flips(tab["judges"], tab[ev])[1]
        ax.text(0.04, 0.95, f"Kendall τ = {tau:.2f}", transform=ax.transAxes, fontsize=10, color=INK, va="top")
        ax.set_title(f"Scored on {name if name == 'BLEURT' else name.lower()}", loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("AUROC scored on judge labels", color=INK2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
    axes[0].set_ylabel("AUROC scored on the other labelling", color=INK2)
    hs = [plt.Line2D([], [], color=c, marker="o", ls="", ms=8, label=n) for n, c in FAM.values()]
    hs += [plt.Line2D([], [], color=INK2, marker="o", ls="", ms=7, label="tuned"),
           plt.Line2D([], [], color=INK2, marker="s", ls="", ms=7, label="published settings")]
    fig.legend(handles=hs, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.92), ncols=6, fontsize=9.5)
    fig.suptitle("Same predictions, different scoring labels: ICR detectors gain only under exact match",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.1, 1, 0.88))
    save(fig, "5_rescore_scatter", "One point per detector. Dashed line: same AUROC.")


# ---------------------------------------------------------------- 6. τ heatmap
def tau_heatmap(L):
    both = set(L[L["train"] == "bleurt"]["detector"])
    X = L[L["detector"].isin(both)]
    conds = [(t, e) for t in ("judges", "bleurt") for e, _ in EVALS]
    lab = {"judges": "J", "bleurt": "B", "contains": "C", "exact_match": "E"}
    names = [f"{lab[t]} → {lab[e]}" for t, e in conds]
    S = {c: X[(X["train"] == c[0]) & (X["eval"] == c[1])].groupby("detector")["auroc"].mean() for c in conds}
    k = len(conds)
    M = np.array([[A.flips(S[a], S[b])[1] for b in conds] for a in conds])
    fig, ax = plt.subplots(figsize=(8.2, 7.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    cmap = LinearSegmentedColormap.from_list("seq", BLUES)
    ax.imshow(np.where(np.eye(k, dtype=bool), np.nan, M), cmap=cmap, vmin=0.4, vmax=1)
    ax.imshow(np.where(np.eye(k, dtype=bool), 1.0, np.nan), cmap=LinearSegmentedColormap.from_list("m", ["#f0efec"] * 2))
    for i in range(k):
        for j in range(k):
            ax.text(j, i, "—" if i == j else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=10,
                    color=SURFACE if M[i, j] > 0.75 and i != j else INK)
    for v in np.arange(0.5, k - 0.5):
        ax.axhline(v, color=SURFACE, lw=2)
        ax.axvline(v, color=SURFACE, lw=2)
    ax.axhline(3.5, color=INK, lw=1.5)
    ax.axvline(3.5, color=INK, lw=1.5)
    ax.set_xticks(range(k), names, color=INK)
    ax.set_yticks(range(k), names, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Kendall τ between detector rankings, trained on → scored on", loc="left", fontsize=12,
                 fontweight="bold", pad=12)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0.4, 1))
    cb = fig.colorbar(sm, ax=ax, shrink=0.75, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("Kendall τ (1 = identical ranking)", color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "6_tau_heatmap", "J judges, B BLEURT, C containment, E exact match.")


# ---------------------------------------------------------------- 7. human dot plot
def human_dotplot(L):
    H = pd.read_parquet(HERE / "auroc_human.parquet")
    H = H[H["train"] == "judges"]
    lab = {}
    for (g, d), _ in H.groupby(A.CELL):
        for m, _ in EVALS:
            p = RUNS / "full_001" / ("labels" if m == "judges" else f"labelsets/{m}/labels") / g / f"{d}.parquet"
            lab[(m, g, d)] = pd.read_parquet(p, columns=["sample_id", "y"]).set_index("sample_id")["y"]
    for m, _ in EVALS:
        H[f"y_{m}"] = [int(lab[(m, g, d)].get(s)) for g, d, s in zip(H["generator"], H["dataset"], H["sample_id"])]
    cols = ["y_human"] + [f"y_{m}" for m, _ in EVALS]
    S = pd.DataFrame({c: H.groupby("detector").apply(lambda z, c=c: roc_auc_score(z[c], z["score"]), include_groups=False)
                      for c in cols}).sort_values("y_human")
    fig, ax = plt.subplots(figsize=(10, 8), facecolor=SURFACE)
    style(ax, grid="x")
    y = np.arange(len(S))
    marks = [(f"y_{m}", f"scored on {n if n == 'BLEURT' else n.lower()}", LABCOL[m], LABMARK[m]) for m, n in EVALS]
    for yi, det in zip(y, S.index):
        vals = S.loc[det, [m[0] for m in marks] + ["y_human"]]
        ax.plot([vals.min(), vals.max()], [yi, yi], color=GRID, lw=3, zorder=1, solid_capstyle="round")
    for c, name, col, mk in marks:
        ax.scatter(S[c], y, s=55, color=col, edgecolor=SURFACE, lw=1, zorder=2, label=name, marker=mk)
    ax.scatter(S["y_human"], y, s=110, color=INK, marker="D", edgecolor=SURFACE, lw=1.5, zorder=3, label="scored on human labels")
    ax.set_yticks(y, [short(d) for d in S.index], color=INK, fontsize=9)
    for t, det in zip(ax.get_yticklabels(), S.index):
        t.set_color(FAM[fam(det, L)][1] if fam(det, L) != "charm" else "#a87300")
    ax.set_xlabel("AUROC on the human-annotated answers", color=INK2)
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    tau = {n: A.flips(S["y_human"], S[c])[1] for c, n, _, _ in marks}
    ax.set_title("Detectors scored on the human labels vs on each automatic labelling",
                 loc="left", fontsize=12, fontweight="bold", pad=24)
    ax.text(0, 1.01, "Kendall τ with the human-scored ranking: " +
            ",  ".join(f"{n.replace('scored on ', '')} {v:.2f}" for n, v in tau.items()),
            transform=ax.transAxes, fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "7_human_dotplot", "Names coloured by feature family: blue hidden states, orange LapEigvals, aqua ICR, "
         "ochre CHARM. ★ tuned.")


# ---------------------------------------------------------------- 8. box plots per cell
def flip_by_cell(L):
    J = L[L["train"] == "judges"]
    fig, ax = plt.subplots(figsize=(12, 4.8), facecolor=SURFACE)
    style(ax)
    width = 0.2
    evs = EVALS[1:]
    for k, (ev, name) in enumerate(evs):
        data, pos = [], []
        for i, (g, d) in enumerate(CELLS):
            z = J[(J["generator"] == g) & (J["dataset"] == d)]
            data.append(compare_list(z, {"eval": "judges"}, {"eval": ev}, "detector", "cell"))
            pos.append(i + (k - 1) * (width + 0.04))
        b = ax.boxplot(data, positions=pos, widths=width, patch_artist=True, showfliers=False,
                       medianprops={"color": SURFACE, "lw": 2}, whiskerprops={"color": LABCOL[ev]},
                       capprops={"color": LABCOL[ev]})
        for p in b["boxes"]:
            p.set(facecolor=LABCOL[ev], edgecolor=LABCOL[ev])
        ax.scatter([], [], marker="s", s=80, color=LABCOL[ev],
                   label=f"scored on {name if name == 'BLEURT' else name.lower()}")
    fl = [np.mean(floor_list(J[(J["generator"] == g) & (J["dataset"] == d)], {"eval": "judges"}, "detector", "cell"))
          for g, d in CELLS]
    for i, f in enumerate(fl):
        ax.plot([i - 0.4, i + 0.4], [f, f], color=INK, lw=1.5, ls=(0, (3, 2)), zorder=4)
    ax.plot([], [], color=INK, lw=1.5, ls=(0, (3, 2)), label="seed noise floor (mean)")
    ax.axvline(2.5, color=GRID, lw=1.2)
    ax.set_xticks(range(len(CELLS)), [f"{CELL_NAME[g]}\n{CELL_NAME[d]}" for g, d in CELLS], color=INK)
    ax.set_ylabel("D vs the judge-scored ranking", color=INK2)
    ax.set_ylim(0, None)
    ax.legend(frameon=False, loc="upper left", ncols=4, fontsize=9.5, bbox_to_anchor=(0, 1.12))
    ax.set_title("Reordering caused by the scoring labels, per generator × dataset cell", loc="left", fontsize=13,
                 fontweight="bold", pad=34)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "8_flip_by_cell", "D = share of detector pairs whose order flips relative to the judge-scored ranking.")


def main():
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "font.family": "DejaVu Sans"})
    L = A.annotate_axes(pd.read_parquet(HERE / "auroc_long.parquet"))
    L["cell"] = L["generator"].str[:5] + "/" + L["dataset"]
    for f in (rank_bump, flip_rates, variance_shares, classifier_interaction, rescore_scatter, tau_heatmap,
              human_dotplot, flip_by_cell):
        f(L)


if __name__ == "__main__":
    main()
    from hbench.tracking import log_plots  # figures also go to W&B (D101; HBENCH_WANDB=0 skips)

    log_plots(HERE)
