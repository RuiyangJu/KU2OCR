import os
import csv
import argparse
import json
import random
import math
from collections import Counter
from itertools import islice
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from torchvision.models import (
    resnet18,
    ResNet18_Weights,
    mobilenet_v3_large,
    MobileNet_V3_Large_Weights,
    efficientnet_b0,
    EfficientNet_B0_Weights,
)
from packed_dataset import PackedKuzushijiDataset, load_manifest, stage_local_cache


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


class EarlyStopping:
    """Monitor valid Top-1 in percentage points; patience=0 disables stop."""

    def __init__(self, patience=0, min_delta=0.01, min_epochs=50):
        if patience < 0 or min_epochs < 0 or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("Early stopping parameters must be finite and nonnegative")
        self.patience = patience
        self.min_delta = min_delta
        self.min_epochs = min_epochs
        self.best_score = -math.inf
        self.bad_epochs = 0

    def update(self, score, epoch):
        if not math.isfinite(score):
            raise ValueError("Validation Top-1 is not finite")
        # Small gains can accumulate beyond min_delta relative to this anchor.
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.patience > 0 and epoch >= self.min_epochs and self.bad_epochs >= self.patience


class KuzushijiDataset(Dataset):
    """
    Read image paths relative to dataset_root and integer labels from split CSVs.
    When classes is supplied, unicode/class_id must match the global mapping.
    The training entry point also checks book_id against book_splits.json.
    """
    def __init__(self, csv_path, dataset_root, transform=None, classes=None):
        self.dataset_root = Path(dataset_root)
        self.transform = transform
        self.samples = []
        self.class_counts = Counter()
        self.books = set()
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if not {"image_path", "class_id"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing image_path/class_id columns: {csv_path}")
            for row in reader:
                relative_path = row["image_path"]
                if Path(relative_path).is_absolute() or ".." in Path(relative_path).parts:
                    raise ValueError(f"Image paths must be relative to dataset_root: {relative_path}")
                class_id = int(row["class_id"])
                if class_id < 0 or (classes is not None and class_id >= len(classes)):
                    raise ValueError(f"Out-of-range class_id {class_id}: {csv_path}")
                if classes is not None and classes.get(row.get("unicode")) != class_id:
                    raise ValueError(f"Unicode/class_id disagrees with classes.json: {row}")
                # Store relative strings rather than a million heavyweight Path objects.
                self.samples.append((relative_path, class_id))
                self.class_counts[class_id] += 1
                if row.get("book_id"):
                    self.books.add(row["book_id"])
        if not self.samples:
            raise ValueError(f"Empty dataset split: {csv_path}")
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, index):
        image_path, label = self.samples[index]
        with Image.open(self.dataset_root / image_path) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label
class SquarePad:
    """Pad an image to a square using a white background."""
    def __init__(self, fill=255):
        self.fill = fill
    def __call__(self, image):
        width, height = image.size
        max_side = max(width, height)
        pad_left = (max_side - width) // 2
        pad_right = max_side - width - pad_left
        pad_top = (max_side - height) // 2
        pad_bottom = max_side - height - pad_top
        return transforms.functional.pad(
            image,
            padding=(pad_left, pad_top, pad_right, pad_bottom),
            fill=self.fill,
        )
def build_transforms(image_size=64, square_pad=True, preprocessed=False):
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    spatial = ([] if preprocessed else
               ([SquarePad()] if square_pad else []) + [transforms.Resize((image_size, image_size))])
    train_transform = transforms.Compose([
        *spatial,
        transforms.RandomAffine(
            degrees=5,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
            fill=255,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=imagenet_mean,
            std=imagenet_std,
        ),
    ])
    valid_transform = transforms.Compose([
        *spatial,
        transforms.ToTensor(),
        transforms.Normalize(
            mean=imagenet_mean,
            std=imagenet_std,
        ),
    ])
    return train_transform, valid_transform
def build_model(model_name, num_classes, pretrained=True):
    if model_name == "mobilenet_v3_large":
        weights = (
            MobileNet_V3_Large_Weights.DEFAULT
            if pretrained
            else None
        )
        model = mobilenet_v3_large(
            weights=weights
        )
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(
            in_features,
            num_classes,
        )
    elif model_name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "efficientnet_b0":
        weights = (
            EfficientNet_B0_Weights.DEFAULT
            if pretrained
            else None
        )
        model = efficientnet_b0(
            weights=weights
        )
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(
            in_features,
            num_classes,
        )
    else:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )
    return model
@torch.no_grad()
def accuracy_topk(
    logits,
    targets,
    topk=(1, 5),
):
    max_k = min(max(topk), logits.size(1))
    _, pred = logits.topk(
        max_k,
        dim=1,
        largest=True,
        sorted=True,
    )
    pred = pred.t()
    correct = pred.eq(
        targets.view(1, -1).expand_as(pred)
    )
    results = []
    for k in topk:
        correct_k = (
            correct[:k]
            .reshape(-1)
            .float()
            .sum()
        )
        results.append(
            correct_k.item()
        )
    return results
def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    scaler,
    max_batches=None,
    log_interval=100,
    show_progress=True,
    progress_desc="Train",
):
    model.train()
    total_loss = 0.0
    total_samples = 0
    correct_top1 = 0
    correct_top5 = 0
    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    # Explicit disable=False keeps the bar visible when the batch script uses tee.
    with tqdm(total=total_batches, desc=progress_desc, unit="batch",
              dynamic_ncols=True, mininterval=1.0, disable=not show_progress) as progress:
        for step, (images, labels) in enumerate(islice(loader, total_batches), start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                logits = model(images)
                loss = criterion(logits, labels)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            batch_size = labels.size(0)
            batch_loss = loss.item()
            total_loss += batch_loss * batch_size
            total_samples += batch_size
            top1, top5 = accuracy_topk(logits, labels, topk=(1, 5))
            correct_top1 += top1
            correct_top5 += top5
            if show_progress:
                progress.set_postfix_str(
                    f"loss={total_loss / total_samples:.4f}, "
                    f"Top1={100.0 * correct_top1 / total_samples:.2f}%",
                    refresh=False,
                )
            elif log_interval and step % log_interval == 0:
                print(f"Train batch {step}/{total_batches}: loss={batch_loss:.4f}", flush=True)
            progress.update(1)
    avg_loss = (
        total_loss / total_samples
    )
    top1_acc = (
        100.0
        * correct_top1
        / total_samples
    )
    top5_acc = (
        100.0
        * correct_top5
        / total_samples
    )
    return (
        avg_loss,
        top1_acc,
        top5_acc,
    )
@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
    max_batches=None,
    show_progress=True,
    progress_desc="Valid",
):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    correct_top1 = 0
    correct_top5 = 0
    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    with tqdm(total=total_batches, desc=progress_desc, unit="batch",
              dynamic_ncols=True, mininterval=1.0, disable=not show_progress) as progress:
        for images, labels in islice(loader, total_batches):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            top1, top5 = accuracy_topk(logits, labels, topk=(1, 5))
            correct_top1 += top1
            correct_top5 += top5
            if show_progress:
                progress.set_postfix_str(
                    f"loss={total_loss / total_samples:.4f}, "
                    f"Top1={100.0 * correct_top1 / total_samples:.2f}%",
                    refresh=False,
                )
            progress.update(1)
    avg_loss = (
        total_loss / total_samples
    )
    top1_acc = (
        100.0
        * correct_top1
        / total_samples
    )
    top5_acc = (
        100.0
        * correct_top5
        / total_samples
    )
    return (
        avg_loss,
        top1_acc,
        top5_acc,
    )
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_root",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=[
            "resnet18",
            "mobilenet_v3_large",
            "efficientnet_b0",
        ],
    )
    parser.add_argument(
        "--fold",
        type=int,
        required=True,
        choices=[0, 1, 2, 3, 4],
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=None,
        help="Inferred from classes.json; an explicit value must match it.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "outputs" / "ce_fivefold"),
    )
    parser.add_argument(
        "--no_pretrained",
        action="store_true",
    )
    parser.add_argument("--stretch", action="store_true", help="Resize directly instead of preserving aspect ratio with square padding.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_batches", type=int, help="Limit batches for a smoke test, not a full training run.")
    parser.add_argument("--max_valid_batches", type=int, help="Limit validation batches for a smoke test.")
    parser.add_argument("--log_interval", type=int, default=100,
                        help="Print training batch logs every N batches when --no_progress is used; 0 disables them.")
    parser.add_argument("--no_progress", action="store_true",
                        help="Disable training/validation progress bars (useful for plain text logs).")
    parser.add_argument("--data_backend", choices=["auto", "images", "packed"], default="auto",
                        help="Use packed RGB shards when available; images reads the original character files.")
    parser.add_argument("--packed_root", help="Packed cache directory; defaults to dataset_root/packed_<image_size>.")
    parser.add_argument("--cache_dir", default="/dev/shm/ku2_ocr_cache",
                        help="Local disk or RAM-backed directory for shared RGB shards; defaults to /dev/shm/ku2_ocr_cache (copied once per host, recreated after reboot).")
    parser.add_argument("--no_local_cache", action="store_true",
                        help="Read packed shards directly, without copying them to a local disk.")
    parser.add_argument("--no_cudnn_benchmark", action="store_false", dest="cudnn_benchmark",
                        help="Disable cuDNN convolution autotuning (enabled by default on CUDA).")
    parser.set_defaults(cudnn_benchmark=True)
    parser.add_argument("--weights_cache", default=str(Path(__file__).absolute().parent / "torch_cache"),
                        help="Local Torch Hub cache directory for pretrained weights.")
    parser.add_argument("--early_stop_patience", type=int, default=0,
                        help="Epochs without significant valid Top-1 improvement; 0 disables early stopping.")
    parser.add_argument("--early_stop_min_delta", type=float, default=0.01,
                        help="Significant valid Top-1 gain in percentage points (0.01 = 80.00%% to above 80.01%%).")
    parser.add_argument("--early_stop_min_epochs", type=int, default=50,
                        help="Minimum completed epochs before early stopping is allowed; 0 allows immediate stopping.")
    args = parser.parse_args()
    for key in ("epochs", "batch_size", "image_size"):
        if getattr(args, key) <= 0:
            parser.error(f"--{key} must be positive")
    if args.num_workers < 0 or args.lr <= 0 or args.weight_decay < 0 or args.log_interval < 0:
        parser.error("Invalid num_workers/lr/weight_decay/log_interval")
    for key in ("max_train_batches", "max_valid_batches"):
        if getattr(args, key) is not None and getattr(args, key) <= 0:
            parser.error(f"--{key} must be positive")
    classes_path = Path(args.dataset_root) / "classes.json"
    if args.early_stop_patience < 0 or args.early_stop_min_epochs < 0:
        parser.error("Early stopping patience/min_epochs must be nonnegative")
    if not math.isfinite(args.early_stop_min_delta) or args.early_stop_min_delta < 0:
        parser.error("Early stopping min_delta must be finite and nonnegative")
    with classes_path.open(encoding="utf-8") as handle:
        classes = json.load(handle)
    if not classes or any(type(value) is not int for value in classes.values()) or sorted(classes.values()) != list(range(len(classes))):
        raise ValueError("classes.json must map Unicode labels to consecutive IDs starting at zero")
    if args.num_classes is not None and args.num_classes != len(classes):
        parser.error(f"--num_classes={args.num_classes} disagrees with classes.json ({len(classes)})")
    args.num_classes = len(classes)
    torch.hub.set_dir(args.weights_cache)
    cuda_available = torch.cuda.is_available() if args.device != "cpu" else False
    if args.device == "cuda" and not cuda_available:
        raise RuntimeError("CUDA requested but unavailable; check the PyTorch build and GPU driver")
    device = torch.device("cuda" if cuda_available else "cpu")
    print(f"Device: {device}")
    print(f"Classes: {args.num_classes} (from {classes_path})", flush=True)
    random.seed(args.seed)
    np.random.seed(args.seed % (2 ** 32))
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = args.cudnn_benchmark
        print(f"cuDNN benchmark: {'enabled' if args.cudnn_benchmark else 'disabled'}", flush=True)
    run_name = f"{args.model}_fold{args.fold}_ce"
    output_dir = os.path.join(args.output_dir, run_name)
    if os.path.exists(os.path.join(output_dir, "log.csv")):
        raise FileExistsError(f"Run already exists: {output_dir}; choose a new --output_dir")
    train_csv = os.path.join(
        args.dataset_root,
        "splits",
        f"fold{args.fold}_train.csv",
    )
    valid_csv = os.path.join(
        args.dataset_root,
        "splits",
        f"fold{args.fold}_valid.csv",
    )
    packed_name = f"packed_{args.image_size}" + ("_stretch" if args.stretch else "")
    packed_root = Path(args.packed_root or Path(args.dataset_root) / packed_name)
    use_packed = (args.data_backend == "packed" or
                  args.data_backend == "auto" and (packed_root / "manifest.json").is_file())
    train_transform, valid_transform = (
        build_transforms(
            image_size=args.image_size,
            square_pad=not args.stretch,
            preprocessed=use_packed,
        )
    )
    if use_packed:
        manifest = load_manifest(packed_root, args.dataset_root, args.image_size, not args.stretch)
        if manifest["num_classes"] != args.num_classes:
            raise ValueError("Packed cache class mapping disagrees with classes.json")
        local_root = (packed_root if args.no_local_cache else
                      stage_local_cache(packed_root, manifest, args.cache_dir, not args.no_progress))
        print(f"Data backend: packed RGB shards at {local_root}", flush=True)
        train_dataset = PackedKuzushijiDataset(local_root, manifest, args.fold, "train", train_transform)
        valid_dataset = PackedKuzushijiDataset(local_root, manifest, args.fold, "valid", valid_transform)
    else:
        print("Data backend: individual character images", flush=True)
        train_dataset = KuzushijiDataset(train_csv, args.dataset_root, train_transform, classes)
        valid_dataset = KuzushijiDataset(valid_csv, args.dataset_root, valid_transform, classes)
    if train_dataset.books & valid_dataset.books:
        raise ValueError("Book leakage between train and valid CSVs")
    with (Path(args.dataset_root) / "book_splits.json").open(encoding="utf-8") as handle:
        expected_books = json.load(handle)[f"fold{args.fold}"]
    if train_dataset.books != set(expected_books["train"]) or valid_dataset.books != set(expected_books["valid"]):
        raise ValueError("CSV book membership disagrees with book_splits.json")
    unseen = set(valid_dataset.class_counts) - set(train_dataset.class_counts)
    unseen_samples = sum(valid_dataset.class_counts[label] for label in unseen)
    print(f"Valid-only classes: {len(unseen)}, characters: {unseen_samples:,} "
          f"({100 * unseen_samples / len(valid_dataset):.3f}% of validation)", flush=True)
    if args.max_train_batches is not None or args.max_valid_batches is not None:
        print("SMOKE TEST: metrics use limited batches and are not full-fold results.", flush=True)
    print(
        f"Train samples: "
        f"{len(train_dataset):,}"
    )
    print(
        f"Valid samples: "
        f"{len(valid_dataset):,}"
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(
            args.num_workers > 0
        ),
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(args.seed),
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(
            args.num_workers > 0
        ),
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(args.seed + 1),
    )
    model = build_model(
        model_name=args.model,
        num_classes=args.num_classes,
        pretrained=not args.no_pretrained,
    )
    model = model.to(device)
    num_params = sum(
        p.numel()
        for p in model.parameters()
    )
    print(
        f"Model: {args.model}"
    )
    print(
        f"Parameters: "
        f"{num_params / 1e6:.2f} M"
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
        )
    )
    scaler = (
        torch.amp.GradScaler("cuda")
        if device.type == "cuda"
        else None
    )
    os.makedirs(
        output_dir,
        exist_ok=True,
    )
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump({**vars(args), "classes": classes, "torch_version": torch.__version__,
                   "device_used": str(device), "data_backend_used": "packed" if use_packed else "images",
                   "packed_build_id": manifest["build_id"] if use_packed else None,
                   "cudnn_benchmark_used": device.type == "cuda" and args.cudnn_benchmark},
                  handle, ensure_ascii=False, indent=2)
    log_path = os.path.join(
        output_dir,
        "log.csv",
    )
    with open(
        log_path,
        "w",
        newline="",
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "lr",
            "train_loss",
            "train_top1",
            "train_top5",
            "valid_loss",
            "valid_top1",
            "valid_top5",
            "early_stop_bad_epochs",
        ])
    best_top1 = -1.0
    best_epoch = 0
    stopped_early = False
    early_stop = EarlyStopping(args.early_stop_patience, args.early_stop_min_delta,
                               args.early_stop_min_epochs)
    if early_stop.patience:
        print(f"Early stopping: valid Top-1, patience={early_stop.patience}, "
              f"min_delta={early_stop.min_delta} percentage points, "
              f"min_epochs={early_stop.min_epochs}", flush=True)
    else:
        print("Early stopping: disabled", flush=True)
    for epoch in range(
        1,
        args.epochs + 1,
    ):
        train_loss, train_top1, train_top5 = (
            train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                scaler=scaler,
                max_batches=args.max_train_batches,
                log_interval=args.log_interval,
                show_progress=not args.no_progress,
                progress_desc=f"[{epoch:03d}/{args.epochs}] Train",
            )
        )
        valid_loss, valid_top1, valid_top5 = (
            validate(
                model=model,
                loader=valid_loader,
                criterion=criterion,
                device=device,
                max_batches=args.max_valid_batches,
                show_progress=not args.no_progress,
                progress_desc=f"[{epoch:03d}/{args.epochs}] Valid",
            )
        )
        current_lr = (
            optimizer
            .param_groups[0]["lr"]
        )
        should_stop = early_stop.update(valid_top1, epoch)
        print(
            f"[{epoch:03d}/{args.epochs}] "
            f"LR={current_lr:.6f} | "
            f"Train Loss={train_loss:.4f} "
            f"Top1={train_top1:.2f} "
            f"Top5={train_top5:.2f} | "
            f"Valid Loss={valid_loss:.4f} "
            f"Top1={valid_top1:.2f} "
            f"Top5={valid_top5:.2f}"
        )
        with open(
            log_path,
            "a",
            newline="",
        ) as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                current_lr,
                train_loss,
                train_top1,
                train_top5,
                valid_loss,
                valid_top1,
                valid_top5,
                early_stop.bad_epochs,
            ])
        if valid_top1 > best_top1:
            best_top1 = valid_top1
            best_epoch = epoch
            checkpoint = {
                "epoch": epoch,
                "model_name": args.model,
                "fold": args.fold,
                "num_classes": args.num_classes,
                "classes": classes,
                "args": vars(args),
                "model_state_dict":
                    model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "valid_top1":
                    valid_top1,
                "valid_top5":
                    valid_top5,
            }
            torch.save(
                checkpoint,
                os.path.join(
                    output_dir,
                    "best.pth",
                ),
            )
            print(
                f"Best checkpoint updated: "
                f"Top-1 = {best_top1:.2f}%"
            )
        scheduler.step()
        if early_stop.patience:
            print(f"Early stop counter: {early_stop.bad_epochs}/{early_stop.patience} "
                  f"(significant best Top-1={early_stop.best_score:.4f}%)", flush=True)
        if should_stop:
            stopped_early = True
            print(f"Early stopping at epoch {epoch}: no significant valid Top-1 gain "
                  f"for {early_stop.bad_epochs} epochs. Best checkpoint is from epoch {best_epoch}.",
                  flush=True)
            break
    with open(os.path.join(output_dir, "training_summary.json"), "w", encoding="utf-8") as handle:
        json.dump({"epochs_completed": epoch, "max_epochs": args.epochs,
                   "stopped_early": stopped_early,
                   "stop_reason": "early_stopping" if stopped_early else "max_epochs",
                   "best_epoch": best_epoch, "best_valid_top1": best_top1,
                   "early_stop_patience": early_stop.patience,
                   "early_stop_min_delta": early_stop.min_delta,
                   "early_stop_min_epochs": early_stop.min_epochs}, handle, indent=2)
    print(
        f"\nTraining finished."
    )
    print(
        f"Best validation Top-1: "
        f"{best_top1:.2f}% (epoch {best_epoch})"
    )
if __name__ == "__main__":
    main()
