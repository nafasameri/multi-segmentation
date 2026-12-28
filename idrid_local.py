#!/usr/bin/env python3
"""Train and run five-class IDRiD lesion and optic-disc segmentation locally.

Install dependencies with:
    python -m pip install torch segmentation-models-pytorch==0.3.4 Pillow numpy tqdm matplotlib mlflow

Examples:
    python idrid_local.py download
    python idrid_local.py train --epochs 30 --device auto
    python idrid_local.py evaluate
    python idrid_local.py predict path/to/fundus.jpg
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import urllib.request
import zipfile
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

try:
    from run_plots import evaluation_charts, prediction_chart, training_charts
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageFile
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from tqdm import tqdm
    import segmentation_models_pytorch as smp
except ImportError as exc:
    raise SystemExit(
        "A required package is missing. Install dependencies with:\n"
        "  python -m pip install torch segmentation-models-pytorch==0.3.4 Pillow numpy tqdm matplotlib\n"
        "For an NVIDIA GPU, install the PyTorch build that matches your CUDA version "
        "from https://pytorch.org/get-started/locally/"
    ) from exc

ImageFile.LOAD_TRUNCATED_IMAGES = False

CLASSES = ("MA", "HE", "EX", "SE", "OD")
COLORS = np.array(
    [[255, 0, 0], [255, 180, 0], [0, 255, 0], [0, 150, 255], [255, 0, 255]], dtype=np.uint8
)
URL = "https://zenodo.org/records/17219542/files/A.%20Segmentation.zip?download=1"
EXPECTED_MD5 = "bdf5cd10b8b14d62e1178dda245cff60"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _mlflow_metrics(metrics: dict[str, dict[str, float]], prefix: str = "") -> dict[str, float]:
    """Flatten per-class metrics into MLflow's scalar metric format."""
    return {
        f"{prefix}{lesion}_{name}": value
        for lesion, values in metrics.items()
        for name, value in values.items()
        if np.isfinite(value)
    }


@contextmanager
def _tracking(args, run_name, tags, params):
    if args.no_mlflow:
        yield None
        return
    try:
        import mlflow
    except ModuleNotFoundError as exc:
        if exc.name != "mlflow" or args.mlflow_tracking_uri:
            raise RuntimeError("Install MLflow with python -m pip install mlflow") from exc
        print("MLflow not installed; saving local outputs only.")
        yield None
        return
    if args.mlflow_tracking_uri:
        mlflow.set_tracking_uri(args.mlflow_tracking_uri)
    mlflow.set_experiment(args.mlflow_experiment)
    with mlflow.start_run(run_name=run_name, tags=tags):
        mlflow.log_params(params)
        yield mlflow


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(data_dir: Path) -> Path:
    """Download, verify, and extract the original IDRiD segmentation archive."""
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "A. Segmentation.zip"
    if not archive.exists():
        partial = archive.with_suffix(".part")
        print(f"Downloading IDRiD segmentation archive to {archive} (~584 MB)...")
        try:
            request = urllib.request.Request(URL, headers={"User-Agent": "IDRiD-local-segmentation/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output)
            actual = md5_file(partial)
            if actual != EXPECTED_MD5:
                raise ValueError(f"Archive checksum mismatch: expected {EXPECTED_MD5}, got {actual}")
            partial.replace(archive)
        finally:
            partial.unlink(missing_ok=True)

    actual = md5_file(archive)
    if actual != EXPECTED_MD5:
        raise ValueError(
            f"Checksum mismatch for {archive}. Remove the damaged file and run download again. "
            f"Expected {EXPECTED_MD5}, got {actual}."
        )

    extracted = data_dir / "extracted"
    marker = extracted / ".complete"
    if not marker.exists():
        extracted.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zipped:
            base = extracted.resolve()
            for entry in zipped.infolist():
                destination = (base / entry.filename).resolve()
                if not destination.is_relative_to(base):
                    raise ValueError(f"Unsafe path in dataset archive: {entry.filename}")
            zipped.extractall(extracted)
        marker.touch()
    print(f"Dataset ready: {extracted}")
    return extracted


def find_split(path: Path) -> str | None:
    components = [part.lower() for part in path.parts]
    if any("training" in part for part in components):
        return "train"
    if any("testing" in part or "test set" in part for part in components):
        return "test"
    return None


def index_dataset(root: Path) -> dict[str, list[dict[str, Any]]]:
    images: dict[tuple[str, str], Path] = {}
    masks: dict[tuple[str, str, str], Path] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        split = find_split(path.relative_to(root))
        if split is None:
            continue
        stem = path.stem.upper()
        if path.suffix.lower() in (".jpg", ".jpeg") and stem.startswith("IDRID_"):
            key = (split, stem)
            if key in images:
                raise ValueError(f"Duplicate image found for {key}: {path}")
            images[key] = path
        elif path.suffix.lower() in (".tif", ".tiff"):
            for lesion in CLASSES:
                if stem.endswith("_" + lesion):
                    key = (split, stem[: -(len(lesion) + 1)], lesion)
                    if key in masks:
                        raise ValueError(f"Duplicate mask found for {key}: {path}")
                    masks[key] = path

    orphans = [key for key in masks if (key[0], key[1]) not in images]
    if orphans:
        raise ValueError(f"Found masks without matching images: {orphans[:5]}")
    records: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    for (split, image_id), image_path in sorted(images.items()):
        records[split].append(
            {
                "id": image_id,
                "image": image_path,
                "masks": {c: masks.get((split, image_id, c)) for c in CLASSES},
            }
        )
    expected_images = {"train": 54, "test": 27}
    counts = {
        c: sum(r["masks"][c] is not None for items in records.values() for r in items)
        for c in CLASSES
    }
    if {key: len(value) for key, value in records.items()} != expected_images:
        raise ValueError(
            "Expected the official IDRiD split of 54 training and 27 test images, found "
            f"{len(records['train'])} and {len(records['test'])}. "
            "Check that you supplied the pixel-level segmentation archive."
        )
    expected_masks = {"MA": 81, "HE": 80, "EX": 81, "SE": 40, "OD": 81}
    if counts != expected_masks:
        raise ValueError(f"Unexpected mask counts {counts}; expected {expected_masks}.")
    print(f"Indexed 54 training and 27 test images. Mask files: {counts}")
    return records


def read_record(record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(Image.open(record["image"]).convert("RGB"), dtype=np.uint8)
    height, width = image.shape[:2]
    channel_masks = []
    for lesion in CLASSES:
        mask_path = record["masks"][lesion]
        if mask_path is None:
            mask = np.zeros((height, width), dtype=np.uint8)
        else:
            mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
            if mask.shape != (height, width):
                raise ValueError(f"Mask dimensions do not match image: {mask_path}")
            mask = (mask > 0).astype(np.uint8)
        channel_masks.append(mask)
    return image, np.stack(channel_masks, axis=-1), np.asarray(
        [record["masks"][name] is not None for name in CLASSES], dtype=bool
    )


def normalize_patch(image: np.ndarray) -> torch.Tensor:
    array = image.astype(np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


class PatchDataset(Dataset):
    """Sample patches on demand and cache only a few full-resolution images."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        patch_size: int,
        patches_per_image: int,
        cache_images: int = 2,
    ) -> None:
        self.records = records
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.cache_images = cache_images
        self.class_weights = np.asarray(
            [1.0 / max(1, sum(record["masks"][name] is not None for record in records)) for name in CLASSES],
            dtype=np.float64,
        )
        self.class_weights /= self.class_weights.sum()
        self.cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.records) * self.patches_per_image

    def _get_record(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        value = read_record(self.records[index])
        self.cache[index] = value
        if len(self.cache) > self.cache_images:
            self.cache.popitem(last=False)
        return value

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        record_index = item % len(self.records)
        image, mask, _ = self._get_record(record_index)
        patch = self.patch_size
        height, width = image.shape[:2]
        if height < patch or width < patch:
            bottom, right = max(0, patch - height), max(0, patch - width)
            image = np.pad(image, ((0, bottom), (0, right), (0, 0)))
            mask = np.pad(mask, ((0, bottom), (0, right), (0, 0)))
            height, width = image.shape[:2]

        if random.random() < 0.5 and mask.any():
            available = [i for i in range(len(CLASSES)) if mask[..., i].any()]
            available_weights = self.class_weights[available]
            available_weights /= available_weights.sum()
            channel = int(np.random.choice(available, p=available_weights))
            row_counts = mask[..., channel].sum(axis=1)
            row = int(np.searchsorted(np.cumsum(row_counts), random.randrange(int(row_counts.sum())) + 1))
            columns = np.flatnonzero(mask[row, :, channel])
            column = int(random.choice(columns))
            top = int(np.clip(row - random.randrange(patch), 0, height - patch))
            left = int(np.clip(column - random.randrange(patch), 0, width - patch))
        else:
            top = random.randrange(height - patch + 1)
            left = random.randrange(width - patch + 1)

        image_crop = image[top : top + patch, left : left + patch].copy()
        mask_crop = mask[top : top + patch, left : left + patch].copy()
        if random.random() < 0.5:
            image_crop = np.flip(image_crop, axis=1)
            mask_crop = np.flip(mask_crop, axis=1)
        if random.random() < 0.5:
            image_crop = np.flip(image_crop, axis=0)
            mask_crop = np.flip(mask_crop, axis=0)
        turns = random.randrange(4)
        if turns:
            image_crop = np.rot90(image_crop, turns)
            mask_crop = np.rot90(mask_crop, turns)
        if random.random() < 0.3:
            brightness = random.uniform(0.8, 1.2)
            contrast = random.uniform(0.8, 1.2)
            image_crop = np.clip(
                (image_crop.astype(np.float32) - 127.5) * contrast + 127.5,
                0,
                255,
            )
            image_crop = np.clip(image_crop * brightness, 0, 255).astype(np.uint8)

        target = torch.from_numpy(mask_crop.transpose(2, 0, 1).copy()).float()
        return normalize_patch(image_crop), target


def make_model(pretrained: bool) -> nn.Module:
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=len(CLASSES),
        activation=None,
    )


def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Normalize each class independently so frequent/background-heavy classes do not
    # suppress gradients for sparse lesions such as SE and MA.
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    positive = target.sum(dim=(0, 2, 3))
    negative = target.numel() / target.shape[1] - positive
    positive_weight = (negative / positive.clamp_min(1)).sqrt().clamp(1, 12)
    weights = torch.where(target > 0.5, positive_weight[None, :, None, None], 1.0)
    bce = (bce * weights).mean()
    probabilities = logits.sigmoid()
    dimensions = (0, 2, 3)
    dice = (2 * (probabilities * target).sum((2, 3)) + 1) / (
        probabilities.sum((2, 3)) + target.sum((2, 3)) + 1
    )
    valid = (positive > 0).to(target.dtype)
    class_weights = 1.0 / torch.sqrt(positive + 1.0)
    class_weights = class_weights * valid
    class_weights = class_weights / class_weights.mean()
    return bce + (1 - (dice.mean(dim=0) * class_weights).sum() / class_weights.sum().clamp_min(1e-6))


def positions(length: int, patch: int, stride: int) -> list[int]:
    if length <= patch:
        return [0]
    result = list(range(0, length - patch + 1, stride))
    if result[-1] != length - patch:
        result.append(length - patch)
    return result


@torch.inference_mode()
def predict_image(
    model: nn.Module,
    image: np.ndarray,
    device: torch.device,
    patch: int,
    stride: int,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    original_height, original_width = image.shape[:2]
    height, width = max(original_height, patch), max(original_width, patch)
    padded = np.pad(image, ((0, height - original_height), (0, width - original_width), (0, 0)))
    total = np.zeros((len(CLASSES), height, width), dtype=np.float32)
    count = np.zeros((height, width), dtype=np.float32)
    coords = [(y, x) for y in positions(height, patch, stride) for x in positions(width, patch, stride)]
    for start in range(0, len(coords), batch_size):
        batch_coords = coords[start : start + batch_size]
        batch = torch.stack(
            [normalize_patch(padded[y : y + patch, x : x + patch]) for y, x in batch_coords]
        ).to(device)
        probabilities = model(batch).sigmoid().cpu().numpy()
        for (top, left), probability in zip(batch_coords, probabilities):
            total[:, top : top + patch, left : left + patch] += probability
            count[top : top + patch, left : left + patch] += 1
    return (total / count[None, :, :])[:, :original_height, :original_width]


class Metrics:
    def __init__(self, bins: int = 256) -> None:
        self.bins = bins
        self.positive = np.zeros((len(CLASSES), bins), dtype=np.int64)
        self.negative = np.zeros((len(CLASSES), bins), dtype=np.int64)
        self.tp = np.zeros(len(CLASSES), dtype=np.int64)
        self.fp = np.zeros(len(CLASSES), dtype=np.int64)
        self.fn = np.zeros(len(CLASSES), dtype=np.int64)

    def update(
        self, probabilities: np.ndarray, mask: np.ndarray, threshold: float,
        valid_classes: np.ndarray | None = None,
    ) -> None:
        for channel in range(len(CLASSES)):
            if valid_classes is not None and not valid_classes[channel]:
                continue
            truth = mask[..., channel].astype(bool)
            scores = np.asarray(probabilities[channel], dtype=np.float32)
            # Keep histogram indices valid even if inference produced non-finite
            # values (for example, from a corrupt or numerically unstable checkpoint).
            scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)
            scores = np.clip(scores, 0.0, 1.0)
            predicted = scores >= threshold
            self.tp[channel] += np.count_nonzero(predicted & truth)
            self.fp[channel] += np.count_nonzero(predicted & ~truth)
            self.fn[channel] += np.count_nonzero(~predicted & truth)
            bins = np.minimum((scores * self.bins).astype(np.int32), self.bins - 1)
            self.positive[channel] += np.bincount(bins[truth], minlength=self.bins)
            self.negative[channel] += np.bincount(bins[~truth], minlength=self.bins)

    def result(self) -> dict[str, dict[str, float]]:
        result = {}
        for index, name in enumerate(CLASSES):
            tp, fp, fn = self.tp[index], self.fp[index], self.fn[index]
            dice_denominator = 2 * tp + fp + fn
            iou_denominator = tp + fp + fn
            dice = 2 * tp / dice_denominator if dice_denominator else float("nan")
            iou = tp / iou_denominator if iou_denominator else float("nan")
            true_positive = np.cumsum(self.positive[index, ::-1])
            false_positive = np.cumsum(self.negative[index, ::-1])
            total_positive = true_positive[-1]
            auprc = (
                float(
                    np.sum(
                        (self.positive[index, ::-1] / total_positive)
                        * (true_positive / np.maximum(true_positive + false_positive, 1))
                    )
                )
                if total_positive
                else float("nan")
            )
            result[name] = {"dice": float(dice), "iou": float(iou), "auprc_approx": auprc}
        return result


def evaluate(
    model: nn.Module,
    records: list[dict[str, Any]],
    device: torch.device,
    patch: int,
    stride: int,
    batch_size: int,
    threshold: float,
    charts: Path | None = None,
    split: str = "Test",
) -> dict[str, dict[str, float]]:
    metrics = Metrics()
    for record in tqdm(records, desc="Evaluating"):
        image, mask, valid_classes = read_record(record)
        probabilities = predict_image(model, image, device, patch, stride, batch_size)
        metrics.update(probabilities, mask, threshold, valid_classes)
        if charts is not None and record is records[0]:
            prediction_chart(charts, image, probabilities, CLASSES, threshold, mask)
    results = metrics.result()
    if charts is not None:
        evaluation_charts(charts, results, metrics.positive, metrics.negative, metrics.tp,
                          metrics.fp, metrics.fn, threshold, split)
    return results


def load_checkpoint(path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}. Train a model first.")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if tuple(checkpoint.get("classes", ())) != CLASSES:
        raise ValueError(f"Checkpoint classes do not match expected order {CLASSES}.")
    model = make_model(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


def _write_json(path: Path, value: Any) -> None:
    """Write JSON atomically so an interrupted run does not corrupt its metadata."""
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _run_id(run_name: str | None) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = f"-{run_name.strip()}" if run_name and run_name.strip() else ""
    safe_suffix = "".join(character if character.isalnum() or character in "-_" else "-" for character in suffix)
    return f"{timestamp}{safe_suffix}-{uuid4().hex[:8]}"


def _index_path(output_dir: Path) -> Path:
    return output_dir / "runs" / "index.json"


def _update_run_index(output_dir: Path) -> None:
    index_path = _index_path(output_dir)
    runs = []
    fields = ("run_id", "run_name", "created_at", "status", "epochs_recorded", "best_epoch", "best_validation_mean_dice")
    for path in index_path.parent.glob("*/run_metadata.json"):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        entry = {key: metadata.get(key) for key in fields}
        entry["path"] = path.parent.relative_to(output_dir).as_posix()
        runs.append(entry)
    runs.sort(key=lambda run: run["created_at"] or "", reverse=True)
    _write_json(index_path, {"schema_version": 1, "runs": runs})


def _latest_checkpoint(output_dir: Path) -> Path:
    index_path = _index_path(output_dir)
    if not index_path.exists():
        return output_dir / "best_model.pt"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    for run in index.get("runs", []):
        if run.get("status") == "completed":
            candidate = output_dir / run["path"] / "best_model.pt"
            if candidate.exists():
                return candidate
    return output_dir / "best_model.pt"


def _append_metrics(path: Path, epoch: int, loss: float, mean: float, validation: dict) -> None:
    row = {"epoch": epoch, "loss": loss, "mean_val_dice": mean}
    for name in CLASSES:
        for metric in ("dice", "iou"):
            row[f"{name}_{metric}"] = validation[name][metric]
    with path.open("a", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if epoch == 1:
            writer.writeheader()
        writer.writerow(row)


def train(args: argparse.Namespace) -> None:
    root = args.data_dir
    extracted = root / "extracted"
    if not extracted.exists() or not any(extracted.iterdir()):
        extracted = download_dataset(root)
    records = index_dataset(extracted)
    shuffled = records["train"].copy()
    random.Random(args.seed).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * args.validation_fraction))
    validation_records = shuffled[:validation_count]
    training_records = shuffled[validation_count:]
    test_records = records["test"]
    print(
        f"Using {len(training_records)} train, {len(validation_records)} validation, "
        f"and {len(test_records)} held-out test images."
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA GPU.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    print(f"Device: {device}")

    training_data = PatchDataset(training_records, args.patch_size, args.patches_per_image)
    loader = DataLoader(
        training_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = make_model(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = _run_id(args.run_name)
    run_dir = output_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "schema_version": 1,
        "run_id": run_id,
        "run_name": args.run_name,
        "epochs_recorded": 0,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "classes": list(CLASSES),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                      if key not in ("func", "mlflow_tracking_uri")},
        "dataset": {
            "train_images": len(training_records),
            "validation_images": len(validation_records),
            "test_images": len(test_records),
            "validation_fraction": args.validation_fraction,
            "seed": args.seed,
        },
        "artifacts": {
            "plots": "plots/",
            "checkpoint": "best_model.pt",
            "history": "history.json",
            "metrics": "training_metrics.csv",
            "test_metrics": "test_metrics.json",
            "metadata": "run_metadata.json",
        },
    }
    _write_json(run_dir / "run_metadata.json", metadata)
    _update_run_index(output_dir)
    print(f"Training run: {run_dir}")
    tags = {"stage": "train", "dataset": "IDRiD", "model": "Unet-resnet34", "source_run": run_id}
    params = {**metadata["arguments"], **metadata["dataset"], "device": str(device)}
    try:
        with _tracking(args, run_id, tags, params) as mlflow:
            if mlflow:
                metadata["mlflow_run_id"] = mlflow.active_run().info.run_id
            _train_epochs(args, model, optimizer, loader, device, validation_records, test_records,
                          run_dir, metadata, mlflow)
            if mlflow:
                _write_json(run_dir / "run_metadata.json", metadata)
                mlflow.log_artifacts(str(run_dir), artifact_path="run")
    except BaseException as exc:
        if metadata["status"] != "completed":
            metadata["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        raise
    finally:
        _write_json(run_dir / "run_metadata.json", metadata)
        _update_run_index(output_dir)


def _train_epochs(
    args: argparse.Namespace, model: nn.Module, optimizer: torch.optim.Optimizer,
    loader: DataLoader, device: torch.device, validation_records: list, test_records: list,
    run_dir: Path, metadata: dict[str, Any], mlflow=None,
) -> None:
    checkpoint_path = run_dir / "best_model.pt"
    history: list[dict[str, Any]] = []
    best_score = -1.0
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, threshold=0.002, min_lr=1e-6
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, masks in tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}"):
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), masks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)

        validation = evaluate(
            model,
            validation_records,
            device,
            args.patch_size,
            args.stride,
            args.batch_size,
            args.threshold,
            run_dir / "plots" / "validation",
            "Validation",
        )
        class_dice = np.asarray([validation[c]["dice"] for c in CLASSES], dtype=np.float64)
        mean_dice = float(np.nanmean(class_dice))
        # Harmonic mean prevents a collapsed class from being hidden by stronger ones.
        score = float(len(class_dice) / np.sum(1.0 / np.clip(class_dice, 1e-3, 1.0)))
        scheduler.step(score)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / len(loader.dataset),
            "validation": validation,
        }
        history.append(row)
        print(f"Epoch {epoch}: loss={row['train_loss']:.4f}, validation mean Dice={mean_dice:.4f}")
        if np.isfinite(score) and score > best_score:
            best_score = score
            metadata.update(best_epoch=epoch, best_validation_mean_dice=mean_dice,
                            best_validation_harmonic_dice=best_score)
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "validation": validation,
                    "validation_harmonic_dice": score,
                    "classes": CLASSES,
                    "patch_size": args.patch_size,
                    "stride": args.stride,
                },
                checkpoint_path,
            )
        _write_json(run_dir / "history.json", history)
        _append_metrics(run_dir / "training_metrics.csv", epoch, row["train_loss"], mean_dice, validation)
        if mlflow:
            mlflow.log_metrics(
                {
                    "train_loss": row["train_loss"],
                    "val_mean_dice": mean_dice,
                    **_mlflow_metrics(validation, "val_"),
                },
                step=epoch,
            )
        metadata["epochs_recorded"] = epoch
        _write_json(run_dir / "run_metadata.json", metadata)
        training_charts(run_dir / "plots", history, CLASSES)

    model, checkpoint = load_checkpoint(checkpoint_path, device)
    test_results = evaluate(
        model,
        test_records,
        device,
        args.patch_size,
        args.stride,
        args.batch_size,
        args.threshold,
        run_dir / "plots" / "test",
    )
    _write_json(run_dir / "test_metrics.json", test_results)
    if mlflow:
        mlflow.log_metrics(
            {
                "best_epoch": checkpoint["epoch"],
                "best_val_mean_dice": best_score,
                **_mlflow_metrics(test_results, "test_"),
            },
            step=checkpoint["epoch"],
        )
    metadata.update(
        {
            "status": "completed",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "test_metrics": test_results,
        }
    )
    print(f"Best checkpoint: {checkpoint_path} (epoch {checkpoint['epoch']})")
    print(f"Training run saved to: {run_dir}")
    print("Held-out test metrics:")
    print(json.dumps(test_results, indent=2))


def blend_overlay(image: np.ndarray, masks: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    result = image.astype(np.float32).copy()
    for channel, color in enumerate(COLORS):
        selected = masks[channel].astype(bool)
        result[selected] = result[selected] * (1 - alpha) + color * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def predict(args: argparse.Namespace) -> None:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA GPU.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    checkpoint_path = args.checkpoint or _latest_checkpoint(args.output_dir)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    image_path = args.image
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    patch = args.patch_size or int(checkpoint["patch_size"])
    stride = args.stride or int(checkpoint["stride"])
    probabilities = predict_image(model, image, device, patch, stride, args.batch_size)
    masks = probabilities >= args.threshold
    run_id = checkpoint_path.resolve().parent.name
    destination = args.output_dir / "predictions" / run_id / image_path.stem
    destination.mkdir(parents=True, exist_ok=True)
    for channel, lesion in enumerate(CLASSES):
        Image.fromarray((masks[channel] * 255).astype(np.uint8)).save(destination / f"{lesion}.png")
    Image.fromarray(blend_overlay(image, masks)).save(destination / "overlay.png")
    np.save(destination / "probabilities.npy", probabilities)
    prediction_chart(destination / "plots", image, probabilities, CLASSES, args.threshold)
    print(f"Prediction saved to: {destination}")


def evaluate_command(args: argparse.Namespace) -> None:
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA GPU.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    root = args.data_dir / "extracted"
    if not root.exists():
        root = download_dataset(args.data_dir)
    test_records = index_dataset(root)["test"]
    checkpoint_path = args.checkpoint or _latest_checkpoint(args.output_dir)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    destination = args.output_dir / "evaluations" / checkpoint_path.resolve().parent.name
    target = destination / f"threshold-{args.threshold}-{uuid4().hex[:8]}.json"
    source = checkpoint_path.resolve().parent.name
    tags = {"stage": "evaluate", "dataset": "IDRiD", "source_run": source}
    params = {"checkpoint": str(checkpoint_path), "best_epoch": checkpoint.get("epoch"),
              "patch_size": checkpoint["patch_size"], "stride": checkpoint["stride"],
              "batch_size": args.batch_size, "threshold": args.threshold, "device": str(device),
              "test_images": len(test_records)}
    with _tracking(args, f"evaluate-{source}", tags, params) as mlflow:
        result = evaluate(
            model,
            test_records,
            device,
            int(checkpoint["patch_size"]),
            int(checkpoint["stride"]),
            args.batch_size,
            args.threshold,
            target.with_suffix("") / "plots",
        )
        destination.mkdir(parents=True, exist_ok=True)
        _write_json(target, result)
        if mlflow:
            mlflow.log_metrics(_mlflow_metrics(result, "test_"))
            mlflow.log_artifact(str(target), artifact_path="evaluation")
            if target.with_suffix("").is_dir():
                mlflow.log_artifacts(str(target.with_suffix("")), artifact_path="evaluation")
    print(json.dumps(result, indent=2))
    print(f"Metrics saved to: {target}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and run IDRiD segmentation for MA, HE, EX, SE, and optic disc (OD)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download_parser = subparsers.add_parser("download", help="Download and extract the segmentation dataset.")
    download_parser.add_argument("--data-dir", type=Path, default=Path("idrid_data"))
    download_parser.set_defaults(func=lambda args: download_dataset(args.data_dir))

    train_parser = subparsers.add_parser("train", help="Train the model and evaluate the official test split.")
    train_parser.add_argument("--data-dir", type=Path, default=Path("idrid_data"))
    train_parser.add_argument("--output-dir", type=Path, default=Path("idrid_outputs"))
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--run-name", help="Optional experiment label, e.g. baseline")
    train_parser.add_argument("--patch-size", type=int, default=512)
    train_parser.add_argument("--stride", type=int, default=384)
    train_parser.add_argument("--patches-per-image", type=int, default=32)
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--workers", type=int, default=0)
    train_parser.add_argument("--learning-rate", type=float, default=1e-4)
    train_parser.add_argument("--validation-fraction", type=float, default=0.2)
    train_parser.add_argument("--threshold", type=float, default=0.5)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or another PyTorch device string.")
    train_parser.add_argument("--no-pretrained", action="store_true", help="Do not download ImageNet encoder weights.")
    train_parser.set_defaults(func=train)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate a saved model on the official test split.")
    evaluate_parser.add_argument("--data-dir", type=Path, default=Path("idrid_data"))
    evaluate_parser.add_argument("--output-dir", type=Path, default=Path("idrid_outputs"))
    evaluate_parser.add_argument("--checkpoint", type=Path, help="Checkpoint to evaluate; defaults to the latest training run.")
    evaluate_parser.add_argument("--batch-size", type=int, default=4)
    evaluate_parser.add_argument("--threshold", type=float, default=0.5)
    evaluate_parser.add_argument("--device", default="auto")
    evaluate_parser.set_defaults(func=evaluate_command)

    for subparser in (train_parser, evaluate_parser):
        subparser.add_argument("--no-mlflow", action="store_true", help="Disable optional MLflow tracking.")
        subparser.add_argument("--mlflow-experiment", default="IDRiD-Multi-Lesion")
        subparser.add_argument("--mlflow-tracking-uri", help="MLflow server URL or local file URI.")

    predict_parser = subparsers.add_parser("predict", help="Predict lesion masks for one fundus image.")
    predict_parser.add_argument("image", type=Path)
    predict_parser.add_argument("--output-dir", type=Path, default=Path("idrid_outputs"))
    predict_parser.add_argument("--checkpoint", type=Path, help="Checkpoint to use; defaults to the latest training run.")
    predict_parser.add_argument("--batch-size", type=int, default=4)
    predict_parser.add_argument("--patch-size", type=int, help="Defaults to the value saved in the checkpoint.")
    predict_parser.add_argument("--stride", type=int, help="Defaults to the value saved in the checkpoint.")
    predict_parser.add_argument("--threshold", type=float, default=0.5)
    predict_parser.add_argument("--device", default="auto")
    predict_parser.set_defaults(func=predict)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
