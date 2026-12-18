"""Where the count target helps: accuracy of each ablation arm by reader agreement.

Usage: python ablation_by_agreement.py <runs folder> <output json>
Patches are grouped by the size of the reader majority (4, 5, 6 or 7 of 7). Only per-seed
summary values are written. Per-image predictions stay in the runs folder.
"""

from pathlib import Path
import csv
import json
import sys

import numpy as np
from scipy.stats import t as student

COLUMN = "selected_4view"


def paired(d):
    d = np.asarray(d, dtype=float)
    out = dict(mean=float(d.mean()), n=len(d))
    if len(d) > 1 and d.std(ddof=1) > 0:
        half = student.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        out.update(low=float(d.mean() - half), high=float(d.mean() + half))
    return out


def main(root, target):
    runs = {}
    for path in sorted(root.glob("*/seed_*/predictions.csv")):
        arm, seed = path.parent.parent.name, int(path.parent.name.split("_")[1])
        rows = list(csv.DictReader(path.open()))
        y = np.array([int(r["majority_label"]) for r in rows])
        count = np.array([int(float(r["ssa_vote_count"])) for r in rows])
        correct = (np.array([float(r[COLUMN]) for r in rows]) > 3.5) == (y == 1)
        size = np.maximum(count, 7 - count)
        entry = {str(m): float(100 * correct[size == m].mean()) for m in (4, 5, 6, 7)}
        entry["contested"] = float(100 * correct[size <= 5].mean())   # majority of four or five
        entry["clear"] = float(100 * correct[size >= 6].mean())       # majority of six or seven
        entry["errors"] = int((~correct).sum())
        entry["errors_contested"] = int((~correct[size <= 5]).sum())
        runs.setdefault(arm, {})[seed] = entry
        sizes = {str(m): int((size == m).sum()) for m in (4, 5, 6, 7)}
    summary = {"patches": sizes}
    for arm, by_seed in runs.items():
        seeds = sorted(by_seed)
        s = {"seeds": seeds}
        for key in ("4", "5", "6", "7", "contested", "clear", "errors", "errors_contested"):
            v = np.array([by_seed[k][key] for k in seeds], dtype=float)
            s[key] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None)
            if "full" in runs and arm != "full":
                common = [k for k in seeds if k in runs["full"]]
                s[key]["full_minus_arm"] = paired([runs["full"][k][key] - by_seed[k][key] for k in common])
        summary[arm] = s
    target.write_text(json.dumps(summary, indent=1))
    print("patches by majority size:", sizes)
    print("| arm | n | 4 of 7 | 5 of 7 | 6 of 7 | 7 of 7 | contested | clear | errors | errors contested |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for arm in sorted(k for k in summary if k != "patches"):
        s = summary[arm]
        cells = [f"{s[k]['mean']:.2f}" for k in ("4", "5", "6", "7", "contested", "clear", "errors", "errors_contested")]
        print(f"| {arm} | {len(s['seeds'])} | " + " | ".join(cells) + " |")
    for arm in sorted(k for k in summary if k not in ("patches", "full")):
        d = summary[arm]
        print(arm, "full minus arm:", {k: (round(d[k]["full_minus_arm"]["mean"], 2),
                                           round(d[k]["full_minus_arm"].get("low", float("nan")), 2),
                                           round(d[k]["full_minus_arm"].get("high", float("nan")), 2))
                                       for k in ("4", "5", "6", "7", "contested", "clear")})


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
