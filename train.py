"""Train and evaluate the vote-count model on the released MHIST split.

A DeiT-S/16 feeds seven bounded heads whose outputs sum to the predicted number of
sessile serrated adenoma votes, in (0, 7). The loss fits the released vote count on the
unrotated view and keeps the four right-angle views consistent. The checkpoint with the
lowest validation count error is scored on the test partition with one view and with
four-view averaging.

Usage: python train.py --data-root <MHIST folder> --output-dir runs/seed_42 --seed 42
The MHIST folder holds annotations.csv and images/.
"""

from pathlib import Path
import argparse
import csv
import json
import random

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class MHISTDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label, count = self.samples[index]
        image = self.transform(Image.open(path).convert("RGB"))
        return image, label, float(count)


class BoundedHead(nn.Module):
    def __init__(self, input_dim=384, hidden_dim=128):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.readout = nn.Linear(hidden_dim, 1)

    def forward(self, features):
        hidden = F.normalize(self.project(features), p=2, dim=-1)
        return torch.sigmoid(self.readout(hidden))


class VoteCountModel(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model("deit_small_patch16_224", pretrained=pretrained)
        feature_dim = self.backbone.head.in_features
        self.backbone.head = nn.Identity()
        self.heads = nn.ModuleList([BoundedHead(feature_dim) for _ in range(7)])

    def forward(self, images):
        features = self.backbone(images)
        components = torch.cat([head(features) for head in self.heads], dim=1)
        return components.sum(dim=1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_samples(data_root):
    samples = {"train": [], "test": []}
    with (data_root / "annotations.csv").open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            partition = row["Partition"].strip().lower()
            label = 0 if row["Majority Vote Label"].strip() == "HP" else 1
            count = int(row["Number of Annotators who Selected SSA (Out of 7)"].strip())
            path = data_root / "images" / row["Image Name"].strip()
            samples[partition].append((path, label, count))
    return samples["train"], samples["test"]


def four_view_counts(model, images):
    batch = images.shape[0]
    views = torch.cat([torch.rot90(images, k=k, dims=(2, 3)) for k in range(4)])
    predictions = model(views)
    return [predictions[k * batch:(k + 1) * batch] for k in range(4)]


def load_checkpoint(model, checkpoint, device):
    """Load either the clean module names or the names used by the frozen runs."""
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if any(key.startswith("perception_vit.") for key in state):
        remapped = {}
        for key, value in state.items():
            key = key.replace("perception_vit.", "backbone.", 1)
            key = key.replace("experts.", "heads.", 1)
            key = key.replace(".prop_former.", ".project.")
            remapped[key] = value
        state = remapped
    model.load_state_dict(state)


def train_epoch(model, loader, optimizer, device):
    model.train()
    for images, _, counts in loader:
        images = images.to(device)
        counts = counts.float().to(device)
        predictions = four_view_counts(model, images)
        detached_mean = torch.stack(predictions).mean(dim=0).detach()
        count_loss = F.mse_loss(predictions[0], counts)
        consistency = sum(F.mse_loss(value, detached_mean) for value in predictions) / 4
        loss = count_loss + consistency
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()


@torch.no_grad()
def validation_mse(model, loader, device):
    model.eval()
    squared_error = 0.0
    count = 0
    for images, _, targets in loader:
        images = images.to(device)
        targets = targets.float().to(device)
        predictions = model(images)
        squared_error += F.mse_loss(predictions, targets, reduction="sum").item()
        count += targets.numel()
    return squared_error / count


@torch.no_grad()
def evaluate(model, loader, device, four_view):
    model.eval()
    labels, scores = [], []
    for images, batch_labels, _ in loader:
        images = images.to(device)
        if four_view:
            counts = torch.stack(four_view_counts(model, images)).mean(dim=0)
        else:
            counts = model(images)
        labels.extend(batch_labels.numpy().tolist())
        scores.extend((counts / 7).cpu().numpy().tolist())
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    accuracy = 100 * np.mean((scores > 0.5) == labels)
    return {"accuracy_percent": float(accuracy), "auroc": float(roc_auc_score(labels, scores))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Directory containing annotations.csv and images/")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_partition, test_samples = load_samples(args.data_root)
    labels = [sample[1] for sample in train_partition]
    train_samples, validation_samples = train_test_split(
        train_partition, test_size=0.2, random_state=args.seed, stratify=labels
    )

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    evaluation_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    loader = lambda samples, transform, shuffle, drop_last=False: DataLoader(
        MHISTDataset(samples, transform), batch_size=args.batch_size, shuffle=shuffle,
        num_workers=args.workers, drop_last=drop_last
    )
    train_loader = loader(train_samples, train_transform, True, True)
    validation_loader = loader(validation_samples, evaluation_transform, False)
    test_loader = loader(test_samples, evaluation_transform, False)

    model = VoteCountModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    checkpoint = args.output_dir / "best_model.pt"
    best_validation_mse = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_epoch(model, train_loader, optimizer, device)
        current_mse = validation_mse(model, validation_loader, device)
        scheduler.step()
        if current_mse < best_validation_mse:
            best_validation_mse = current_mse
            torch.save(model.state_dict(), checkpoint)
        print(f"epoch={epoch:02d} validation_count_mse={current_mse:.6f}")

    load_checkpoint(model, checkpoint, device)
    result = {
        "seed": args.seed,
        "validation_count_mse": best_validation_mse,
        "single_view": evaluate(model, test_loader, device, four_view=False),
        "four_view": evaluate(model, test_loader, device, four_view=True),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
