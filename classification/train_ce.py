import os
import csv
import argparse
import json
import random
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from torchvision.models import (
    resnet18,
    ResNet18_Weights,
    mobilenet_v3_large,
    MobileNet_V3_Large_Weights,
    efficientnet_b0,
    EfficientNet_B0_Weights,
)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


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
def build_transforms(image_size=128, square_pad=True):
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    padding = [SquarePad()] if square_pad else []
    train_transform = transforms.Compose([
        *padding,
        transforms.Resize((image_size, image_size)),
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
        *padding,
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=imagenet_mean,
            std=imagenet_std,
        ),
    ])
    return train_transform, valid_transform
def build_model(model_name, num_classes, pretrained=True):
    if model_name == "resnet18":
        weights = (
            ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )
        model = resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(
            in_features,
            num_classes,
        )
    elif model_name == "mobilenet_v3_large":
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
):
    model.train()
    total_loss = 0.0
    total_samples = 0
    correct_top1 = 0
    correct_top5 = 0
    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(
            device,
            non_blocking=True,
        )
        labels = labels.to(
            device,
            non_blocking=True,
        )
        optimizer.zero_grad(
            set_to_none=True
        )
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda"),
        ):
            logits = model(images)
            loss = criterion(
                logits,
                labels,
            )
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        batch_size = labels.size(0)
        total_loss += (
            loss.item() * batch_size
        )
        total_samples += batch_size
        top1, top5 = accuracy_topk(
            logits,
            labels,
            topk=(1, 5),
        )
        correct_top1 += top1
        correct_top5 += top5
        if log_interval and step % log_interval == 0:
            print(f"Train batch {step}/{len(loader)}: loss={loss.item():.4f}", flush=True)
        if max_batches is not None and step >= max_batches:
            break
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
):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    correct_top1 = 0
    correct_top5 = 0
    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(
            device,
            non_blocking=True,
        )
        labels = labels.to(
            device,
            non_blocking=True,
        )
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=(device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, labels)
        batch_size = labels.size(0)
        total_loss += (
            loss.item() * batch_size
        )
        total_samples += batch_size
        top1, top5 = accuracy_topk(
            logits,
            labels,
            topk=(1, 5),
        )
        correct_top1 += top1
        correct_top5 += top5
        if max_batches is not None and step >= max_batches:
            break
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
        default=256,
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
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
        default=128,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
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
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--weights_cache", default=str(Path(__file__).absolute().parent / "torch_cache"),
                        help="Local Torch Hub cache directory for pretrained weights.")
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
    train_transform, valid_transform = (
        build_transforms(
            image_size=args.image_size,
            square_pad=not args.stretch,
        )
    )
    train_dataset = KuzushijiDataset(
        csv_path=train_csv,
        dataset_root=args.dataset_root,
        transform=train_transform,
        classes=classes,
    )
    valid_dataset = KuzushijiDataset(
        csv_path=valid_csv,
        dataset_root=args.dataset_root,
        transform=valid_transform,
        classes=classes,
    )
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
                   "device_used": str(device)}, handle, ensure_ascii=False, indent=2)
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
        ])
    best_top1 = -1.0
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
            )
        )
        valid_loss, valid_top1, valid_top5 = (
            validate(
                model=model,
                loader=valid_loader,
                criterion=criterion,
                device=device,
                max_batches=args.max_valid_batches,
            )
        )
        current_lr = (
            optimizer
            .param_groups[0]["lr"]
        )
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
            ])
        if valid_top1 > best_top1:
            best_top1 = valid_top1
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
    print(
        f"\nTraining finished."
    )
    print(
        f"Best validation Top-1: "
        f"{best_top1:.2f}%"
    )
if __name__ == "__main__":
    main()
