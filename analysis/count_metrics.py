"""Vote-count regression metrics (Table 2) and Figure 2, from the saved test predictions of each seed.

Usage: python analysis/count_metrics.py <folder with seed_*.csv> <output figure.pdf>
           [<ablation_agreement.json> <arm>]
The seed files are written by export_predictions.py. With the two optional arguments, panel (b)
also shows the ablation arm trained on the majority label, as in the paper
(results/ablation_agreement.json majority_lr3e-05).
Only aggregates are printed and drawn.
"""

from pathlib import Path
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root, figure = Path(sys.argv[1]), Path(sys.argv[2])
seeds, counts, labels = [], None, None
for path in sorted(root.glob("seed_*.csv")):
    rows = list(csv.DictReader(path.open()))
    counts = np.array([int(r["ssa_vote_count"]) for r in rows])
    labels = np.array([int(r["majority_label"]) for r in rows])
    seeds.append([7 * np.array([float(r[k]) for r in rows]) for k in ("single_view_score", "four_view_score")])
seeds = np.array(seeds)                      # seed x view x image
four = seeds[:, 1]


def show(name, values, digits=3):
    print(f"{name:34s} {values.mean():.{digits}f} +- {values.std(ddof=1):.{digits}f}")


for v, tag in ((0, "single view"), (1, "four views")):
    error = seeds[:, v] - counts
    show(f"MAE, {tag}", np.abs(error).mean(1))
    show(f"RMSE, {tag}", np.sqrt((error ** 2).mean(1)))
    show(f"R2, {tag}", 1 - (error ** 2).sum(1) / ((counts - counts.mean()) ** 2).sum())
gain = np.sqrt(((seeds[:, 0] - counts) ** 2).mean(1)) - np.sqrt(((four - counts) ** 2).mean(1))
print("RMSE reduction per seed", np.round(gain, 3))
print("constant predictor: RMSE (test mean) %.3f, MAE (test median) %.3f" % (
    counts.std(), np.abs(counts - np.median(counts)).mean()))

agreement = np.maximum(counts, 7 - counts)
groups = [4, 5, 6, 7]
accuracy = np.array([[100 * np.mean((p[agreement == g] > 3.5) == labels[agreement == g]) for g in groups] for p in four])
for j, g in enumerate(groups):
    show(f"accuracy, {g}/7 agreement (n={np.sum(agreement == g)})", accuracy[:, j], 2)
print("mean reader-majority agreement %.2f%%" % (100 * np.mean(agreement / 7)))
wrong = np.array([[np.sum(((p > 3.5) != labels) & (agreement == g)) for g in groups] for p in four])
print("share of errors at 4/7 or 5/7 agreement: %.1f%%" % (100 * wrong[:, :2].sum() / wrong.sum()))
near = np.abs(four - 3.5) <= 1
error = (four > 3.5) != labels
show("% images predicted within 1 of 3.5", 100 * near.mean(1), 1)
show("% of errors among those images", 100 * np.array([e[n].sum() / e.sum() for e, n in zip(error, near)]), 1)
show("accuracy outside that band", 100 * np.array([1 - e[~n].mean() for e, n in zip(error, near)]), 2)
show("accuracy inside that band", 100 * np.array([1 - e[n].mean() for e, n in zip(error, near)]), 2)
by_count = np.array([[p[counts == c].mean() for c in range(8)] for p in four])
print("mean predicted count by released count", np.round(by_count.mean(0), 2))

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"], "font.size": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.35), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.28})
pooled = four.mean(0)
box = a.boxplot([pooled[counts == c] for c in range(8)], positions=range(8), widths=0.55, whis=(5, 95),
                showfliers=False, patch_artist=True, medianprops=dict(color="black", lw=1.2),
                boxprops=dict(facecolor="0.88", lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
a.plot([0, 7], [0, 7], color="black", lw=0.7, ls=(0, (1, 2)))
a.axhline(3.5, color="black", lw=0.7, ls=(0, (5, 3)))
a.text(-0.42, 3.6, "majority\nthreshold", fontsize=7, va="bottom", linespacing=0.95)
a.text(5.42, 6.35, "exact count", fontsize=7, ha="right", va="center")
a.set(xlim=(-0.5, 7.5), ylim=(0, 7.1), xticks=range(8), yticks=range(8),
      xlabel="Released SSA vote count", ylabel="Predicted count")
x = np.arange(4)
b.errorbar(x, accuracy.mean(0), yerr=accuracy.std(0, ddof=1), fmt="o-", color="black", mfc="white", ms=5,
           lw=0.8, capsize=2.5, label="Model, count target")
if len(sys.argv) > 4:
    arm = json.loads(Path(sys.argv[3]).read_text())[sys.argv[4]]
    assert len(arm["seeds"]) == 5, arm["seeds"]
    b.errorbar(x, [arm[str(g)]["mean"] for g in groups], yerr=[arm[str(g)]["sd"] for g in groups], fmt="s:",
               color="black", mfc="0.6", ms=4.5, lw=0.8, capsize=2.5, label="Model, majority label")
b.plot(x, [100 * g / 7 for g in groups], "D--", color="black", ms=4, lw=0.8, label="Average reader")
b.set(xticks=x, xticklabels=[f"{g} of 7\n(n={np.sum(agreement == g)})" for g in groups], xlim=(-0.35, 3.35), ylim=(50, 102),
      xlabel="Readers in the majority", ylabel="Agreement with majority (%)")
h, l = b.get_legend_handles_labels()
order = sorted(range(len(l)), key=lambda i: ["Model, count target", "Model, majority label", "Average reader"].index(l[i]))
b.legend([h[i] for i in order], [l[i] for i in order], frameon=False, loc="lower right", fontsize=7,
         handlelength=2.6, borderaxespad=0.2)
for ax, tag in ((a, "(a)"), (b, "(b)")):
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(-0.02, 1.04, tag, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right")
fig.savefig(figure, bbox_inches="tight", pad_inches=0.02)
fig.savefig(figure.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
