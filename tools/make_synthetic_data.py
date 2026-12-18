"""Write a small random dataset in the MHIST folder layout, to test the scripts without MHIST.

Usage: python tools/make_synthetic_data.py <output folder> [--train 96] [--test 64]
The images are random noise, so the scores on them carry no meaning.
"""

from pathlib import Path
import argparse
import csv

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=int, default=96)
    parser.add_argument("--test", type=int, default=64)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    (args.output / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for partition, n in (("train", args.train), ("test", args.test)):
        for i in range(n):
            name = f"synthetic_{partition}_{i:04d}.png"
            votes = i % 8  # every vote count from 0 to 7 occurs in both partitions
            pixels = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(args.output / "images" / name)
            rows.append({
                "Image Name": name,
                "Majority Vote Label": "SSA" if votes >= 4 else "HP",
                "Number of Annotators who Selected SSA (Out of 7)": votes,
                "Partition": partition,
            })
    with (args.output / "annotations.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} synthetic images to {args.output}")


if __name__ == "__main__":
    main()
