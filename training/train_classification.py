"""Train ResNet-18 and DenseNet-121 for 2D FLAIR slice classification.

Inputs are the local, prepared manifest and .npy slices. Results/checkpoints must be
written outside the Git repository because the input data are medical images.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             average_precision_score)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SliceDataset(Dataset):
    def __init__(self, rows: list[dict], root: Path,
                 patient_bounds: dict[tuple[str, str], tuple[float, float]]):
        self.rows = rows
        self.root = root
        self.patient_bounds = patient_bounds

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        row = self.rows[i]
        image = np.load(self.root / row["image_path"]).astype(np.float32, copy=False)
        key = (row["dataset"], row["patient_id"])
        lo, hi = self.patient_bounds[key]
        if hi > lo:
            image = np.clip((image - lo) / (hi - lo), 0, 1)
            image[~np.isfinite(image)] = 0
            image[image <= 0] = 0
        else:
            image = np.zeros_like(image)
        x = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).repeat(3, 1, 1)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x.float(), torch.tensor(float(row["label"]), dtype=torch.float32), row


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1,
                 downsample: nn.Module | None = None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet18(nn.Module):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers.extend(BasicBlock(self.inplanes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(torch.flatten(self.avgpool(x), 1))


class DenseLayer(nn.Module):
    def __init__(self, in_features: int, growth: int = 32, bn_size: int = 4):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_features)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_features, bn_size * growth, kernel_size=1, bias=False)
        self.norm2 = nn.BatchNorm2d(bn_size * growth)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(bn_size * growth, growth, kernel_size=3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        new = self.conv1(self.relu1(self.norm1(x)))
        new = self.conv2(self.relu2(self.norm2(new)))
        return torch.cat([x, new], dim=1)


class DenseBlock(nn.Module):
    def __init__(self, count: int, in_features: int, growth: int = 32):
        super().__init__()
        for i in range(count):
            layer = DenseLayer(in_features + i * growth, growth)
            self.add_module(f"denselayer{i + 1}", layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.children():
            x = layer(x)
        return x


class Transition(nn.Sequential):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.add_module("norm", nn.BatchNorm2d(in_features))
        self.add_module("relu", nn.ReLU(inplace=True))
        self.add_module("conv", nn.Conv2d(in_features, out_features, kernel_size=1, bias=False))
        self.add_module("pool", nn.AvgPool2d(kernel_size=2, stride=2))


class DenseNet121(nn.Module):
    def __init__(self, num_classes: int = 1000):
        super().__init__()
        growth, features = 32, 64
        self.features = nn.Sequential()
        self.features.add_module("conv0", nn.Conv2d(3, features, kernel_size=7, stride=2, padding=3, bias=False))
        self.features.add_module("norm0", nn.BatchNorm2d(features))
        self.features.add_module("relu0", nn.ReLU(inplace=True))
        self.features.add_module("pool0", nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
        for idx, count in enumerate((6, 12, 24, 16), start=1):
            block = DenseBlock(count, features, growth)
            self.features.add_module(f"denseblock{idx}", block)
            features += count * growth
            if idx != 4:
                transition = Transition(features, features // 2)
                self.features.add_module(f"transition{idx}", transition)
                features //= 2
        self.features.add_module("norm5", nn.BatchNorm2d(features))
        self.classifier = nn.Linear(features, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.relu(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        return self.classifier(x)


WEIGHT_URLS = {
    "resnet18": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
    "densenet121": "https://download.pytorch.org/models/densenet121-a639ec97.pth",
}


def build_model(name: str, pretrained: bool) -> nn.Module:
    if name == "resnet18":
        model = ResNet18(1000)
        head = "fc"
    elif name == "densenet121":
        model = DenseNet121(1000)
        head = "classifier"
    else:
        raise ValueError(name)
    if pretrained:
        print(f"Loading ImageNet weights for {name}...", flush=True)
        state = torch.hub.load_state_dict_from_url(WEIGHT_URLS[name], map_location="cpu", progress=True)
        if name == "densenet121":
            state = {re.sub(r"\.conv\.(\d+)\.", r".conv\1.",
                            re.sub(r"\.norm\.(\d+)\.", r".norm\1.", key)): value
                     for key, value in state.items()}
        model.load_state_dict(state, strict=True)
    in_features = getattr(model, head).in_features
    setattr(model, head, nn.Linear(in_features, 1))
    return model


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compute_patient_bounds(rows: list[dict], root: Path) -> dict[tuple[str, str], tuple[float, float]]:
    """Compute robust intensity limits per patient, excluding zero background/padding."""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        key = (row["dataset"], row["patient_id"])
        grouped.setdefault(key, []).append(row)
    bounds = {}
    for key, patient_rows in grouped.items():
        values = []
        for row in patient_rows:
            image = np.load(root / row["image_path"]).astype(np.float32, copy=False)
            foreground = image[np.isfinite(image) & (image > 0)]
            if foreground.size:
                values.append(foreground)
        if not values:
            raise RuntimeError(f"Aucun pixel FLAIR de premier plan pour {key}.")
        lo, hi = np.percentile(np.concatenate(values), [1.0, 99.5])
        if not np.isfinite(lo) or not np.isfinite(hi):
            raise RuntimeError(f"Bornes d'intensité invalides pour {key}.")
        bounds[key] = (float(lo), float(hi))
    return bounds


def make_loaders(root: Path, rows: list[dict], batch_size: int,
                 patient_bounds: dict[tuple[str, str], tuple[float, float]]):
    datasets = {s: SliceDataset([r for r in rows if r["split"] == s], root, patient_bounds)
                for s in ("train", "validation", "test_interne")}
    if any(len(datasets[s]) == 0 for s in datasets):
        raise RuntimeError("Le manifeste doit contenir train, validation et test_interne.")
    def collate(batch):
        xs, ys, metadata = zip(*batch)
        return torch.stack(xs), torch.stack(ys), list(metadata)

    loaders = {
        "train": DataLoader(datasets["train"], batch_size=batch_size, shuffle=True,
                            num_workers=0, collate_fn=collate),
        "validation": DataLoader(datasets["validation"], batch_size=batch_size,
                                 shuffle=False, num_workers=0, collate_fn=collate),
        "test_interne": DataLoader(datasets["test_interne"], batch_size=batch_size,
                                    shuffle=False, num_workers=0, collate_fn=collate),
    }
    return loaders


def infer(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    probs, ys, metadata = [], [], []
    with torch.no_grad():
        for x, y, rows in loader:
            logits = model(x.to(device)).squeeze(1)
            probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            ys.extend(y.numpy().astype(int).tolist())
            metadata.extend(rows)
    return np.asarray(ys, dtype=int), np.asarray(probs, dtype=float), metadata


def select_threshold(y: np.ndarray, p: np.ndarray) -> float:
    candidates = np.arange(0.10, 0.901, 0.01)
    scores = [f1_score(y, p >= t, zero_division=0) for t in candidates]
    best = np.flatnonzero(np.isclose(scores, max(scores)))
    return float(candidates[best[np.argmin(np.abs(candidates[best] - 0.5))]])


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    return {
        "n_slices": int(len(y)), "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auc_roc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "auc_pr": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def train_one(name: str, args, rows: list[dict], device: torch.device,
              patient_bounds: dict[tuple[str, str], tuple[float, float]]) -> dict:
    loaders = make_loaders(args.data_dir, rows, args.batch_size, patient_bounds)
    model = build_model(name, not args.no_pretrained).float().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_epoch, patience = -1.0, 0, 0
    best_path = args.output_dir / f"{name}_best.pt"
    history = []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for x, y, _ in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x).squeeze(1)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(y)
            seen += len(y)
        yv, pv, _ = infer(model, loaders["validation"], device)
        val_auc = float(roc_auc_score(yv, pv)) if len(np.unique(yv)) == 2 else 0.0
        val_f1_at_half = float(f1_score(yv, pv >= 0.5, zero_division=0))
        train_loss = running / max(seen, 1)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "validation_auc_roc": val_auc, "validation_f1_at_0.5": val_f1_at_half})
        print(f"{name} epoch {epoch:02d}/{args.epochs}: loss={train_loss:.4f} "
              f"val_auc={val_auc:.4f} val_f1@0.5={val_f1_at_half:.4f}", flush=True)
        if val_auc > best_auc + 1e-5:
            best_auc, best_epoch, patience = val_auc, epoch, 0
            torch.save({"model": name, "epoch": epoch, "state_dict": model.state_dict(),
                        "validation_auc_roc": val_auc}, best_path)
        else:
            patience += 1
            if patience >= args.patience:
                print(f"{name}: early stopping at epoch {epoch}.", flush=True)
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    yv, pv, _ = infer(model, loaders["validation"], device)
    threshold = select_threshold(yv, pv)
    yt, pt, meta = infer(model, loaders["test_interne"], device)
    test_metrics = metrics(yt, pt, threshold)
    yv_metrics = metrics(yv, pv, threshold)
    checkpoint.update({
        "threshold": threshold,
        "preprocessing_id": "patient_percentile_1_99_5_v2",
        "intensity_normalization": {
            "method": "per-patient p1-p99.5 scaling to [0, 1]",
            "statistics_scope": "all retained prepared FLAIR slices for that patient",
            "statistics_pixels": "finite intensities > 0; zero background/padding excluded",
            "apply_same_bounds_to_every_slice": True,
        },
    })
    torch.save(checkpoint, best_path)
    with (args.output_dir / f"{name}_history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys())
        w.writeheader(); w.writerows(history)
    with (args.output_dir / f"{name}_test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["dataset", "patient_id", "volume_id", "slice_index", "label", "probability", "decision"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for row, y, p in zip(meta, yt, pt):
            w.writerow({"dataset": row["dataset"], "patient_id": row["patient_id"],
                        "volume_id": row["volume_id"], "slice_index": row["slice_index"],
                        "label": int(y), "probability": f"{p:.8f}",
                        "decision": int(p >= threshold)})
    summary = {
        "model": name, "pretrained_imagenet": not args.no_pretrained,
        "preprocessing_id": "patient_percentile_1_99_5_v2",
        "intensity_normalization": "Per-patient p1-p99.5 from all retained prepared slices; finite foreground values > 0; same bounds for every slice.",
        "best_epoch_by_validation_auc": best_epoch,
        "best_validation_auc_roc": best_auc,
        "threshold_selected_on_validation_by_f1": threshold,
        "validation_metrics_at_selected_threshold": yv_metrics,
        "test_interne_metrics": test_metrics,
        "training_seconds": round(time.time() - start, 1),
        "device": str(device),
    }
    (args.output_dir / f"{name}_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{name} internal test: " + json.dumps(test_metrics), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True,
                    help="prepared output folder containing manifest.csv and coupes/")
    ap.add_argument("--output-dir", type=Path, required=True,
                    help="must be outside the Git repository")
    ap.add_argument("--models", nargs="+", choices=["resnet18", "densenet121"],
                    default=["resnet18", "densenet121"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()
    args.data_dir = args.data_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]
    if args.output_dir == repo or repo in args.output_dir.parents:
        raise SystemExit("Les checkpoints et résultats doivent rester hors du dépôt Git.")
    manifest = args.data_dir / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"Manifeste introuvable : {manifest}")
    rows = load_rows(manifest)
    seed_everything(args.seed)
    torch.set_num_threads(min(12, os.cpu_count() or 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    patient_bounds = compute_patient_bounds(rows, args.data_dir)
    print(f"Computed per-patient intensity bounds for {len(patient_bounds)} patients.", flush=True)
    print(f"Device: {device}; train/val/test slices: " + "/".join(
        str(sum(r['split'] == s for r in rows)) for s in ("train", "validation", "test_interne")), flush=True)
    summaries = [train_one(name, args, rows, device, patient_bounds) for name in args.models]
    (args.output_dir / "comparison.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved summaries to", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
