"""Heatmap: how much easier BLEURT labels are to predict (n = 1000, seeds 0–4, pooled over datasets)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Values from outputs/analysis/label_clf_tuning.out, pooled out-of-fold AUROC, mean over datasets and seeds.
rows = ["Answer length alone", "lapeigvals", "icr_probe", "saplma_reimpl", "hidden_feat+icr_mlp+tuned"]
cols = ["Judges", "BLEURT", "Judges", "BLEURT"]  # Gemma, Gemma, Qwen, Qwen
V = np.array([
    [0.547, 0.522, 0.574, 0.767],
    [0.789, 0.771, 0.794, 0.865],
    [0.668, 0.672, 0.669, 0.807],
    [0.791, 0.773, 0.804, 0.856],
    [0.821, 0.790, 0.834, 0.880],
])
rate = [0.525, 0.601, 0.525, 0.699]

ramp = ["#fbdcdb", "#f5b0ae", "#ec7f7d", "#e34948", "#c13332", "#962423", "#6a1716"]  # red, light→dark
cmap = LinearSegmentedColormap.from_list("red", ramp)
LO, HI = 0.5, 0.9
INK, MUTED = "#1f1f1e", "#6b6a66"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
im = ax.imshow(V, cmap=cmap, vmin=LO, vmax=HI, aspect="auto")

# 2-px surface gaps between cells
for x in np.arange(-0.5, V.shape[1], 1):
    ax.axvline(x, color="white", lw=2.5)
for y in np.arange(-0.5, V.shape[0], 1):
    ax.axhline(y, color="white", lw=2.5)
ax.axvline(1.5, color="white", lw=8)  # separate the two generators

for i in range(V.shape[0]):
    for j in range(V.shape[1]):
        v = V[i, j]
        dark = (v - LO) / (HI - LO) > 0.55
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=10,
                color="white" if dark else INK, fontweight="bold" if j % 2 and v - V[i, j - 1] > 0.05 else "normal")

ax.set_xticks(range(4), [f"{c}\nhalluc. rate {r:.2f}" for c, r in zip(cols, rate)], fontsize=9, color=INK)
ax.set_yticks(range(len(rows)), rows, color=INK)
ax.tick_params(length=0)
ax.xaxis.tick_top()
for s in ax.spines.values():
    s.set_visible(False)
for x, name in [(0.5, "Gemma-3-12B-it"), (2.5, "Qwen3-14B")]:
    ax.text(x, -1.35, name, ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK)

cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[0.5, 0.6, 0.7, 0.8, 0.9])
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, colors=MUTED, labelsize=8.5)
cb.set_label("AUROC", color=MUTED, fontsize=9)

fig.subplots_adjust(left=0.30, right=0.97, top=0.80, bottom=0.04)
out = "outputs/analysis/bleurt_predictability_heatmap.png"
fig.savefig(out, facecolor="white")
print(out)

from pathlib import Path  # noqa: E402

from hbench.tracking import log_plots  # noqa: E402  figures also go to W&B (D101; HBENCH_WANDB=0 skips)

log_plots(Path(out).parent)
