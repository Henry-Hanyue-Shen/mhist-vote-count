"""Aggregate the ablation runs into the numbers used in the paper.

Usage: python ablation_table.py <runs folder> <output json>
Only per-seed summary metrics are written. Per-image predictions stay in the runs folder.
"""

from pathlib import Path
import csv
import json
import sys

import numpy as np
from scipy.stats import rankdata, t as student

COLUMNS = ("selected_1view", "selected_4view", "last_1view", "last_4view")


def metrics(y, count, predicted):
    r, p = rankdata(predicted), y == 1
    n1, n0 = p.sum(), (~p).sum()
    return dict(auroc=float((r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)),
                accuracy=float(100 * np.mean((predicted > 3.5) == p)),
                mae=float(np.abs(predicted - count).mean()),
                rmse=float(np.sqrt(((predicted - count) ** 2).mean())),
                spearman=float(np.corrcoef(rankdata(predicted), rankdata(count))[0, 1]))


def load(root):
    runs = {}
    for path in sorted(root.glob("*/seed_*/predictions.csv")):
        arm, seed = path.parent.parent.name, int(path.parent.name.split("_")[1])
        rows = list(csv.DictReader(path.open()))
        y = np.array([int(r["majority_label"]) for r in rows])
        count = np.array([float(r["ssa_vote_count"]) for r in rows])
        result = json.loads((path.parent / "result.json").read_text())
        entry = {c: metrics(y, count, np.array([float(r[c]) for r in rows])) for c in COLUMNS}
        entry.update(validation=min(result["validation_history"]), best_epoch=result["best_epoch"],
                     device=result["device"], rows=len(rows))
        runs.setdefault(arm, {})[seed] = entry
    return runs


def spread(values):
    v = np.asarray(values, dtype=float)
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None, n=len(v))


def paired(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    out = dict(mean=float(d.mean()), n=len(d), per_seed=[float(x) for x in d])
    if len(d) > 1 and d.std(ddof=1) > 0:
        se = d.std(ddof=1) / np.sqrt(len(d))
        half = student.ppf(0.975, len(d) - 1) * se
        out.update(low=float(d.mean() - half), high=float(d.mean() + half),
                   p=float(2 * student.sf(abs(d.mean() / se), len(d) - 1)))
    return out


def main(root, target):
    runs = load(root)
    summary = {}
    for arm, by_seed in runs.items():
        seeds = sorted(by_seed)
        s = dict(seeds=seeds, validation=spread([by_seed[k]["validation"] for k in seeds]),
                 best_epochs=[by_seed[k]["best_epoch"] for k in seeds],
                 devices=sorted({by_seed[k]["device"] for k in seeds}))
        for column in COLUMNS:
            s[column] = {m: spread([by_seed[k][column][m] for k in seeds])
                         for m in ("auroc", "accuracy", "mae", "rmse", "spearman")}
            s[column]["per_seed_auroc"] = [by_seed[k][column]["auroc"] for k in seeds]
            s[column]["per_seed_accuracy"] = [by_seed[k][column]["accuracy"] for k in seeds]
        s["four_minus_one_auroc"] = paired([by_seed[k]["selected_4view"]["auroc"] for k in seeds],
                                           [by_seed[k]["selected_1view"]["auroc"] for k in seeds])
        if "full" in runs and arm != "full":
            common = [k for k in seeds if k in runs["full"]]
            s["full_1view_minus_arm_4view_auroc"] = paired(
                [runs["full"][k]["selected_1view"]["auroc"] for k in common],
                [by_seed[k]["selected_4view"]["auroc"] for k in common])
            s["full_minus_arm_auroc_last_4view"] = paired(
                [runs["full"][k]["last_4view"]["auroc"] for k in common],
                [by_seed[k]["last_4view"]["auroc"] for k in common])
            for column in ("selected_1view", "selected_4view"):
                for m in ("auroc", "accuracy", "mae"):
                    s[f"full_minus_arm_{m}_{column}"] = paired(
                        [runs["full"][k][column][m] for k in common], [by_seed[k][column][m] for k in common])
        summary[arm] = s
    target.write_text(json.dumps(summary, indent=1))

    def cell(x, digits):
        return f"{x['mean']:.{digits}f} ± {x['sd']:.{digits}f}" if x["sd"] is not None else f"{x['mean']:.{digits}f}"

    print("| arm | n | val | AUROC 1v | AUROC 4v | acc 1v | acc 4v | MAE 4v | 4v-1v AUROC | full-arm AUROC 1v [95%] p | full-arm AUROC 4v [95%] p |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in sorted(summary):
        s = summary[arm]

        def difference(key):
            d = s.get(key)
            if not d:
                return ""
            if "low" not in d:
                return f"{d['mean']:+.4f}"
            return f"{d['mean']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}] p={d['p']:.3f}"

        print(f"| {arm} | {len(s['seeds'])} | {s['validation']['mean']:.3f} | "
              f"{cell(s['selected_1view']['auroc'], 4)} | {cell(s['selected_4view']['auroc'], 4)} | "
              f"{cell(s['selected_1view']['accuracy'], 2)} | {cell(s['selected_4view']['accuracy'], 2)} | "
              f"{cell(s['selected_4view']['mae'], 3)} | {s['four_minus_one_auroc']['mean']:+.4f} | "
              f"{difference('full_minus_arm_auroc_selected_1view')} | {difference('full_minus_arm_auroc_selected_4view')} |")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
