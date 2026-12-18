"""Controlled ablation of the vote-count model (Table 3 of the paper).

Every arm shares the split, seed, backbone, optimiser, schedule, augmentation and epoch
count of train.py and changes one component.

  full       count target, seven heads, rotation consistency (the paper's model)
  no_cons    full without the consistency term (one view per image in training)
  rot_aug    no_cons with a random right-angle rotation of each training image
  majority   full with the target 7 * majority label instead of the vote count
  one_head   full with one bounded head, 7 * sigmoid, instead of seven summed heads
  plain      one bounded head read as a logit, cross-entropy on the majority label, one view
  linear     standard classifier: the backbone's own linear head, cross-entropy on the
             majority label, one view

Each run is scored with one view and with four-view averaging, at the checkpoint selected on
the validation images and at the last epoch. Test images are scored only after training ends.

Usage: python ablation/ablate.py --data-root <MHIST folder> --out runs/ablation --arm full --seed 42
A CUDA device is required. Images are held on the device and training steps use bfloat16.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import random
import time

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

ANNOTATIONS_SHA256 = "231192b6e5fc46c8224e8850ef9882c917bf3eca58c7e211a58fb695bf002605"
ARMS = {
    "full": dict(heads=7, target="count", consistency=True, rotate=False),
    "no_cons": dict(heads=7, target="count", consistency=False, rotate=False),
    "rot_aug": dict(heads=7, target="count", consistency=False, rotate=True),
    "majority": dict(heads=7, target="majority", consistency=True, rotate=False),
    "one_head": dict(heads=1, target="count", consistency=True, rotate=False),
    "plain": dict(heads=1, target="cross_entropy", consistency=False, rotate=False),
    "linear": dict(heads=0, target="cross_entropy", consistency=False, rotate=False),
}


MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Images:
    """All images of one subset as a uint8 tensor on the GPU, with labels and vote counts."""

    def __init__(self, samples, device):
        self.x = torch.from_numpy(np.stack([np.asarray(Image.open(p).convert("RGB")) for p, _, _ in samples]))
        self.x = self.x.permute(0, 3, 1, 2).contiguous().to(device)
        self.y = torch.tensor([y for _, y, _ in samples], dtype=torch.float32, device=device)
        self.a = torch.tensor([a for _, _, a in samples], dtype=torch.float32, device=device)
        self.mean, self.std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))

    def __len__(self):
        return len(self.y)

    def batches(self, size, rng=None):
        """With rng: shuffled, augmented, last short batch dropped. Without: in order, plain."""
        n = len(self)
        order = torch.arange(n) if rng is None else torch.randperm(n, generator=rng)
        for i in range(0, n if rng is None else n - size + 1, size):
            k = order[i:i + size].to(self.x.device)
            x = self.x[k].float() / 255
            if rng is not None:
                x = augment(x, rng)
            yield (x - self.mean) / self.std, self.y[k], self.a[k]


def augment(x, rng):
    """Horizontal and vertical flips, then brightness, contrast and saturation factors in [0.9, 1.1]."""
    n = len(x)
    draw = lambda: torch.rand(n, 1, 1, 1, generator=rng).to(x.device)
    x = torch.where(draw() < 0.5, x.flip(3), x)
    x = torch.where(draw() < 0.5, x.flip(2), x)
    weights = torch.tensor([0.2989, 0.587, 0.114], device=x.device).view(1, 3, 1, 1)
    for step in torch.randperm(3, generator=rng).tolist():
        f = 0.9 + 0.2 * draw()
        grey = (x * weights).sum(1, keepdim=True)
        base = (0.0, grey.mean((2, 3), keepdim=True), grey)[step]
        x = (f * x + (1 - f) * base).clamp(0, 1)
    return x


class BoundedHead(nn.Module):
    def __init__(self, input_dim=384, hidden_dim=128):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(hidden_dim * 2, hidden_dim))
        self.readout = nn.Linear(hidden_dim, 1)

    def forward(self, features):
        return self.readout(F.normalize(self.project(features), p=2, dim=-1))


class Model(nn.Module):
    """Returns the predicted count in (0, 7) and, for a single head, its logit."""

    def __init__(self, heads, pretrained=True):
        super().__init__()
        if heads == 0:  # the standard classifier: timm's freshly initialised linear head, one logit
            self.backbone = timm.create_model("deit_small_patch16_224", pretrained=pretrained, num_classes=1)
            self.heads = None
            return
        self.backbone = timm.create_model("deit_small_patch16_224", pretrained=pretrained)
        width = self.backbone.head.in_features
        self.backbone.head = nn.Identity()
        self.heads = nn.ModuleList([BoundedHead(width) for _ in range(heads)])

    def forward(self, x):
        f = self.backbone(x)
        logits = f.float() if self.heads is None else torch.cat([h(f) for h in self.heads], dim=1).float()
        return torch.sigmoid(logits).mean(dim=1) * 7, logits[:, 0]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_samples(root, check):
    path = root / "annotations.csv"
    if check:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == ANNOTATIONS_SHA256, f"annotations.csv differs from the paper's file: {digest}"
    out = {"train": [], "test": []}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            out[row["Partition"].strip().lower()].append((
                root / "images" / row["Image Name"].strip(),
                0 if row["Majority Vote Label"].strip() == "HP" else 1,
                int(row["Number of Annotators who Selected SSA (Out of 7)"].strip())))
    if check:
        assert (len(out["train"]), len(out["test"])) == (2175, 977)
    return out["train"], out["test"]


def four_views(model, images):
    n = images.shape[0]
    counts, _ = model(torch.cat([torch.rot90(images, k, (2, 3)) for k in range(4)]))
    return counts.view(4, n)


def training_loss(model, images, labels, counts, arm):
    target = {"count": counts, "majority": 7.0 * labels, "cross_entropy": labels}[arm["target"]]
    if arm["consistency"]:
        views = four_views(model, images)
        centre = views.mean(dim=0).detach()
        return F.mse_loss(views[0], target) + sum(F.mse_loss(v, centre) for v in views) / 4
    if arm["rotate"]:
        turns = torch.randint(0, 4, (images.shape[0],), device=images.device)
        images = torch.stack([torch.rot90(x, int(k), (1, 2)) for x, k in zip(images, turns)])
    predicted, logit = model(images)
    if arm["target"] == "cross_entropy":
        return F.binary_cross_entropy_with_logits(logit, target)
    return F.mse_loss(predicted, target)


@torch.no_grad()
def validation_loss(model, loader, arm, device):
    model.eval()
    total, n = 0.0, 0
    for images, labels, counts in loader.batches(64):
        predicted, logit = model(images)
        if arm["target"] == "cross_entropy":
            value = F.binary_cross_entropy_with_logits(logit, labels, reduction="sum")
        else:
            value = F.mse_loss(predicted, counts if arm["target"] == "count" else 7.0 * labels, reduction="sum")
        total += value.item()
        n += len(labels)
    return total / n


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    one, four = [], []
    for images, _, _ in loader.batches(64):
        views = four_views(model, images)
        one.append(views[0].cpu())
        four.append(views.mean(dim=0).cpu())
    return torch.cat(one).numpy(), torch.cat(four).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4, help="the paper uses 1e-4; other values go to <arm>_lr<value>")
    p.add_argument("--smoke", action="store_true", help="synthetic data: skip the dataset checks")
    a = p.parse_args()

    name = a.arm if a.lr == 1e-4 else f"{a.arm}_lr{a.lr:g}"
    done = a.out / name / f"seed_{a.seed}" / "result.json"
    if done.exists():
        print(f"skip {name} {a.seed}: already finished")
        return
    done.parent.mkdir(parents=True, exist_ok=True)
    arm, device = ARMS[a.arm], torch.device("cuda")
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, 6 / total))  # stay small on shared cards
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    set_seed(a.seed)

    released_train, test = load_samples(a.data_root, check=not a.smoke)
    train, validation = train_test_split(
        released_train, test_size=0.2, random_state=a.seed, stratify=[s[1] for s in released_train])
    train_loader, validation_loader, test_loader = (Images(v, device) for v in (train, validation, test))
    rng = torch.Generator().manual_seed(a.seed)  # same batches and augmentation for every arm of a seed

    set_seed(a.seed)
    model = Model(arm["heads"]).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimiser, T_0=10, T_mult=2)

    history, best, best_state, best_epoch, start = [], float("inf"), None, 0, time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        for images, labels, counts in train_loader.batches(a.batch_size, rng):
            # bfloat16 for training steps only; validation and test predictions stay in float32
            with torch.autocast("cuda", torch.bfloat16):
                loss = training_loss(model, images, labels, counts, arm)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
        value = validation_loss(model, validation_loader, arm, device)
        schedule.step()
        history.append(value)
        if value < best:
            best, best_epoch = value, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"{name} seed={a.seed} epoch={epoch:02d} val={value:.5f} t={time.time() - start:.0f}s", flush=True)

    columns = {"last": predict(model, test_loader, device)}
    model.load_state_dict(best_state)
    columns["selected"] = predict(model, test_loader, device)
    with (done.parent / "predictions.csv").open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["test_row", "majority_label", "ssa_vote_count",
                    "selected_1view", "selected_4view", "last_1view", "last_4view"])
        for i, (_, y, count) in enumerate(test):
            w.writerow([i, y, count] + [f"{columns[k][v][i]:.8f}" for k in ("selected", "last") for v in (0, 1)])
    done.write_text(json.dumps(dict(
        arm=a.arm, seed=a.seed, settings=arm, learning_rate=a.lr, epochs=a.epochs, best_epoch=best_epoch,
        validation_history=history, parameters=sum(q.numel() for q in model.parameters()),
        seconds=time.time() - start, device=torch.cuda.get_device_name(), torch=torch.__version__, timm=timm.__version__,
        synthetic=a.smoke), indent=1))


if __name__ == "__main__":
    main()
