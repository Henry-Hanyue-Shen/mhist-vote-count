"""Figure 3: reported MHIST AUROC and accuracy against parameter count, with models named on the plot.

Usage: python analysis/model_size_figure.py analysis/model_size_data.csv results/five_seed_results.csv <output.pdf>
The 11 published models are those with parameter counts in Springenberg et al. (2023).
"""

from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

models = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
seeds = list(csv.DictReader(open(sys.argv[2], encoding="utf-8")))
assert len(models) == 11 and len(seeds) == 5
out = Path(sys.argv[3])
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"], "font.size": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"wspace": 0.24})
# label offsets in points (x, y, horizontal alignment), one per panel
place = {
    "ViT-T": [(6, -2, "left"), (6, -2, "left")],
    "BoTNet-50": [(-5, -2, "right"), (-5, -2, "right")],
    "ResNet-50x1": [(6, -3, "left"), (-5, 2, "right")],
    "Inception V3": [(-5, -2, "right"), (6, -5, "left")],
    "Swin-T": [(6, -7, "left"), (6, 0, "left")],
    "ConvNeXt-T": [(6, 1, "left"), (6, 0, "left")],
    "GasHis": [(6, -2, "left"), (6, -2, "left")],
    "Swin-L": [(0, -9, "center"), (-6, 0, "right")],
    "ConvNeXt-L": [(0, 8, "center"), (0, 8, "center")],
    "ResNet-152x2": [(0, -9, "center"), (0, -9, "center")],
    "ViT-L": [(0, -9, "center"), (0, -9, "center")],
}
for j, (ax, key, own, label) in enumerate((
        (axes[0], "auroc", "four_view_auroc", "Test AUROC"),
        (axes[1], "accuracy_pct", "four_view_accuracy_percent", "Test accuracy (%)"))):
    ours = np.mean([float(r[own]) for r in seeds])
    ax.axhline(ours, color="0.6", lw=0.6, ls=(0, (4, 3)), zorder=0)
    for m in models:
        x, y = float(m["parameters_m"]), float(m[key])
        ax.plot(x, y, "o", ms=4.5, mfc="white", mec="black", mew=0.8)
        dx, dy, ha = place[m["model"]][j]
        ax.annotate(m["model"], (x, y), (dx, dy), textcoords="offset points", fontsize=7, ha=ha, va="center")
    ax.plot(22.586759, ours, "D", ms=6, color="black")
    ax.annotate("Vote-count model (ours)", (22.586759, ours), (0, 7), textcoords="offset points", fontsize=7.5,
                fontweight="bold", ha="center", va="bottom")
    ax.set_xscale("log")
    ax.set(xlim=(4, 520), xlabel="Parameters (millions, log scale)", ylabel=label)
    ax.set_xticks([5, 10, 20, 50, 100, 200, 400], ["5", "10", "20", "50", "100", "200", "400"])
    ax.minorticks_off()
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(-0.02, 1.05, "(a)" if j == 0 else "(b)", transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right")
axes[0].set_ylim(0.915, 0.965)
axes[1].set_ylim(84, 91.2)
fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
