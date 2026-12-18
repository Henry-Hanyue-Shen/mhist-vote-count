"""Export per-image test scores from a trained checkpoint.

Usage: python export_predictions.py --data-root <MHIST folder> \
           --checkpoint runs/seed_42/best_model.pt --output predictions/seed_42.csv
The output holds per-image records of MHIST. Keep it on your own machine.
"""

from pathlib import Path
import argparse
import csv

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from train import (
    MHISTDataset,
    VoteCountModel,
    four_view_counts,
    load_checkpoint,
    load_samples,
)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_samples = load_samples(args.data_root)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    loader = DataLoader(
        MHISTDataset(test_samples, transform), batch_size=args.batch_size,
        shuffle=False, num_workers=args.workers
    )
    model = VoteCountModel(pretrained=False).to(device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    records = []
    offset = 0
    for images, labels, vote_counts in loader:
        images = images.to(device)
        single_count = model(images)
        four_count = torch.stack(four_view_counts(model, images)).mean(dim=0)
        for index in range(labels.shape[0]):
            records.append({
                "test_row": offset + index,
                "majority_label": int(labels[index]),
                "ssa_vote_count": int(vote_counts[index]),
                "single_view_score": float(single_count[index].cpu() / 7),
                "four_view_score": float(four_count[index].cpu() / 7),
            })
        offset += labels.shape[0]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} rows to {args.output}")


if __name__ == "__main__":
    main()
