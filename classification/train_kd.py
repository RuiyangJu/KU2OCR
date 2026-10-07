"""Train a full-vocabulary student with CE and masked METOM distillation.

From classification/:
    python train_kd.py --model resnet18 --fold 0 --device cuda

Uses original images, the existing book folds, and the teacher's native processor.
Only teacher-covered targets receive KD; every target receives full-vocabulary CE.
best.pth contains only the student model and is compatible with test_ce.py.
"""

import argparse
import csv
import json
import math
import os
import random
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from train_ce import (EarlyStopping, KuzushijiDataset, SquarePad, accuracy_topk,
                      build_model, build_transforms, seed_worker, validate)
from test_metom import load_model, model_classes


BASE_DIR = Path(__file__).absolute().parent


def build_shared_indices(classes, teacher_classes):
    """Preserve teacher output order, including supplementary Unicode characters."""
    if (not classes or any(type(i) is not int for i in classes.values())
            or sorted(classes.values()) != list(range(len(classes)))):
        raise ValueError("Student classes must have consecutive integer IDs starting at zero")
    if (not teacher_classes or any(type(i) is not int for i in teacher_classes.values())
            or sorted(teacher_classes.values()) != list(range(len(teacher_classes)))):
        raise ValueError("Teacher classes must have consecutive integer IDs starting at zero")
    missing = set(teacher_classes) - set(classes)
    if missing:
        raise ValueError(f"Teacher classes absent from student: {sorted(missing)[:10]}")
    ordered = sorted(teacher_classes, key=teacher_classes.__getitem__)
    return torch.tensor([classes[label] for label in ordered], dtype=torch.long)


class MaskedKDLoss(torch.nn.Module):
    """T² KL(teacher || student) averaged over covered targets in this batch.

    teacher_logits contains ONLY covered rows, in their original batch order.
    CE is deliberately separate and always uses the full student vocabulary.
    """

    def __init__(self, num_classes, shared_indices, temperature=4.0):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be finite and positive")
        indices = torch.as_tensor(shared_indices, dtype=torch.long).clone()
        if (indices.ndim != 1 or not len(indices) or indices.min() < 0
                or indices.max() >= num_classes or indices.unique().numel() != len(indices)):
            raise ValueError("Shared indices must be unique valid student class IDs")
        self.num_classes = num_classes
        self.temperature = temperature
        self.register_buffer("shared_indices", indices)
        lookup = torch.zeros(num_classes, dtype=torch.bool)
        lookup[indices] = True
        self.register_buffer("shared_lookup", lookup)

    def forward(self, student_logits, teacher_logits, targets):
        if student_logits.ndim != 2 or student_logits.shape != (len(targets), self.num_classes):
            raise ValueError("Student logits do not match targets/student vocabulary")
        mask = self.shared_lookup[targets]
        student_shared = student_logits[mask].index_select(1, self.shared_indices)
        if teacher_logits.shape != student_shared.shape:
            raise ValueError("Teacher logits must contain covered rows in batch order")
        if student_shared.size(0) == 0:
            return student_logits.sum() * 0.0
        temperature = self.temperature
        return F.kl_div(
            F.log_softmax(student_shared.float() / temperature, dim=1),
            F.softmax(teacher_logits.detach().float() / temperature, dim=1),
            reduction="batchmean",
        ) * temperature**2


class KDViews:
    """CE student preprocessing and native-size teacher view with shared affine draws.

    Each view is resized as its model expects before applying the same angle,
    relative translation and scale. The student keeps CE's square padding policy;
    the teacher keeps its official direct resize policy.
    """

    def __init__(self, image_size, square_pad, processor):
        self.student_spatial = transforms.Compose([
            *([SquarePad()] if square_pad else []),
            transforms.Resize((image_size, image_size)),
        ])
        self.student_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.image_size = image_size
        self.teacher_size = (processor.size["width"], processor.size["height"])
        self.teacher_resample = int(processor.resample)

    def __call__(self, image):
        student = self.student_spatial(image)
        teacher = image.resize(self.teacher_size, resample=self.teacher_resample)
        angle, translation, scale, shear = transforms.RandomAffine.get_params(
            [-5.0, 5.0], [0.05, 0.05], [0.95, 1.05], None,
            [self.image_size, self.image_size],
        )
        teacher_translation = [
            int(round(translation[0] * self.teacher_size[0] / self.image_size)),
            int(round(translation[1] * self.teacher_size[1] / self.image_size)),
        ]
        student = transforms.functional.affine(
            student, angle, translation, scale, shear, fill=255,
        )
        teacher = transforms.functional.affine(
            teacher, angle, teacher_translation, scale, shear, fill=255,
        )
        return self.student_tensor(student), teacher


class KDCollator:
    """Process teacher views only for covered targets; preserve selected row order."""

    def __init__(self, processor, shared_indices, kd_enabled=True):
        self.processor = processor
        self.shared_ids = set(shared_indices.tolist())
        self.kd_enabled = kd_enabled
        self.empty_shape = (0, 3, processor.size["height"], processor.size["width"])

    def __call__(self, samples):
        views, labels = zip(*samples)
        students, teachers = zip(*views)
        covered = [image for image, label in zip(teachers, labels) if label in self.shared_ids]
        pixels = (self.processor(images=covered, return_tensors="pt")["pixel_values"]
                  if covered and self.kd_enabled else torch.empty(self.empty_shape))
        return torch.stack(students), pixels, torch.tensor(labels, dtype=torch.long)


@torch.no_grad()
def teacher_forward(teacher, pixels, device, batch_size, amp=False):
    outputs = []
    for chunk in pixels.split(batch_size):
        if not len(chunk):
            continue
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp and device.type == "cuda"):
            output = teacher(pixel_values=chunk.to(device, non_blocking=True))
        # Native METOM returns a Tensor; support ModelOutput adapters as well.
        outputs.append((output if isinstance(output, torch.Tensor) else output.logits).float())
    return torch.cat(outputs, dim=0)


def train_one_epoch(model, teacher, loader, kd_loss, optimizer, device, scaler,
                    kd_weight, teacher_batch_size, teacher_amp=False, max_batches=None,
                    log_interval=100, show_progress=True, progress_desc="Train"):
    model.train()
    teacher.eval()
    totals = dict(loss=0.0, ce=0.0, kd=0.0, samples=0, shared_samples=0, top1=0, top5=0)
    batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    with tqdm(total=batches, desc=progress_desc, unit="batch", dynamic_ncols=True,
              mininterval=1.0, disable=not show_progress) as progress:
        for step, (images, teacher_pixels, labels) in enumerate(islice(loader, batches), 1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            # Complete no-grad teacher chunks before building the student graph.
            teacher_logits = (teacher_forward(teacher, teacher_pixels, device,
                                              teacher_batch_size, teacher_amp)
                              if kd_weight and len(teacher_pixels) else None)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                logits = model(images)
                ce = F.cross_entropy(logits, labels)
            kd = (kd_loss(logits, teacher_logits, labels) if teacher_logits is not None
                  else logits.float().sum() * 0.0)
            loss = ce + kd_weight * kd
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite training loss at batch {step}")
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            size = len(labels)
            shared_count = int(kd_loss.shared_lookup[labels].sum().item())
            totals["samples"] += size
            totals["shared_samples"] += shared_count
            for name, value in [("loss", loss), ("ce", ce), ("kd", kd)]:
                totals[name] += value.item() * size
            top1, top5 = accuracy_topk(logits, labels)
            totals["top1"] += top1
            totals["top5"] += top5
            message = (f"CE={totals['ce'] / totals['samples']:.4f}, "
                       f"KD={totals['kd'] / totals['samples']:.4f}, "
                       f"Top1={100 * totals['top1'] / totals['samples']:.2f}%")
            if show_progress:
                progress.set_postfix_str(message, refresh=False)
            elif log_interval and step % log_interval == 0:
                print(f"Train batch {step}/{batches}: {message}, shared={shared_count}/{size}", flush=True)
            progress.update(1)
    if not totals["samples"]:
        raise ValueError("Training loader produced no samples")
    return {
        "train_loss": totals["loss"] / totals["samples"],
        "train_ce_loss": totals["ce"] / totals["samples"],
        "train_kd_loss": totals["kd"] / totals["samples"],
        "train_top1": 100 * totals["top1"] / totals["samples"],
        "train_top5": 100 * totals["top5"] / totals["samples"],
        "train_samples": totals["samples"],
        "train_shared_samples": totals["shared_samples"],
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset_root", default=str(BASE_DIR / "dataset"))
    parser.add_argument("--model", required=True,
                        choices=["resnet18", "efficientnet_b0", "mobilenet_v3_large"])
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    parser.add_argument("--output_dir", default=str(BASE_DIR / "outputs/kd_fivefold"))
    parser.add_argument("--num_classes", type=int, help="Optional check against classes.json")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cpu_threads", type=int, default=8)
    parser.add_argument("--stretch", action="store_true")
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--no_cudnn_benchmark", action="store_false", dest="cudnn_benchmark")
    parser.set_defaults(cudnn_benchmark=True)
    parser.add_argument("--weights_cache", default=str(BASE_DIR / "torch_cache"))
    parser.add_argument("--teacher_dir", default=str(BASE_DIR / "models/Metom"))
    parser.add_argument("--teacher_repo_id", default="SakanaAI/Metom")
    parser.add_argument("--teacher_revision", default="main")
    parser.add_argument("--allow_teacher_download", action="store_true",
                        help="Download missing teacher files; local-only by default")
    parser.add_argument("--teacher_batch_size", type=int, default=128,
                        help="No-grad teacher forward chunk size, independent of student batch size")
    parser.add_argument("--teacher_amp", action="store_true", help="FP16 teacher on CUDA; FP32 by default")
    parser.add_argument("--attn_implementation", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--kd_weight", type=float, default=1.0,
                        help="Lambda in CE + lambda * T^2 * masked KL; 0 is a CE ablation")
    parser.add_argument("--max_train_batches", type=int, help="Smoke test only")
    parser.add_argument("--max_valid_batches", type=int, help="Smoke test only")
    parser.add_argument("--no_progress", action="store_true")
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--early_stop_patience", type=int, default=0)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.01)
    parser.add_argument("--early_stop_min_epochs", type=int, default=50)
    args = parser.parse_args(argv)
    for key in ["epochs", "batch_size", "image_size", "teacher_batch_size", "cpu_threads"]:
        if getattr(args, key) <= 0:
            parser.error(f"--{key} must be positive")
    for key in ["max_train_batches", "max_valid_batches"]:
        if getattr(args, key) is not None and getattr(args, key) <= 0:
            parser.error(f"--{key} must be positive")
    for key in ["lr", "temperature"]:
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f"--{key} must be finite and positive")
    for key in ["weight_decay", "kd_weight", "early_stop_min_delta"]:
        if not math.isfinite(getattr(args, key)) or getattr(args, key) < 0:
            parser.error(f"--{key} must be finite and nonnegative")
    for key in ["num_workers", "log_interval", "early_stop_patience", "early_stop_min_epochs"]:
        if getattr(args, key) < 0:
            parser.error(f"--{key} must be nonnegative")
    if args.teacher_amp and args.device == "cpu":
        parser.error("--teacher_amp requires CUDA")
    return args


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.dataset_root)
    output = Path(args.output_dir) / f"{args.model}_fold{args.fold}_kd"
    if (output / "log.csv").exists():
        raise FileExistsError(f"Run already exists: {output}; choose a new --output_dir")
    with (root / "classes.json").open(encoding="utf-8") as handle:
        classes = json.load(handle)
    # Validate before loading large models/data; same global mapping as CE.
    build_shared_indices(classes, classes)
    if args.num_classes is not None and args.num_classes != len(classes):
        raise ValueError("--num_classes disagrees with classes.json")
    args.num_classes = len(classes)
    torch.set_num_threads(args.cpu_threads)
    cuda_available = args.device != "cpu" and torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if cuda_available else "cpu")
    if args.teacher_amp and device.type != "cuda":
        raise ValueError("--teacher_amp requires CUDA")
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = args.cudnn_benchmark
    torch.hub.set_dir(args.weights_cache)

    # Teacher construction must not change the student's initial RNG state.
    with torch.random.fork_rng(devices=[]):
        processor, teacher, teacher_path = load_model(SimpleNamespace(
            model_dir=Path(args.teacher_dir), repo_id=args.teacher_repo_id,
            revision=args.teacher_revision, local_files_only=not args.allow_teacher_download,
            attn_implementation=args.attn_implementation,
        ))
    teacher.requires_grad_(False)
    teacher.eval()
    teacher_classes = model_classes(teacher)
    shared_indices = build_shared_indices(classes, teacher_classes)
    kd_loss = MaskedKDLoss(len(classes), shared_indices, args.temperature).to(device)
    model = build_model(args.model, len(classes), pretrained=not args.no_pretrained).to(device)
    teacher.to(device)
    parameters = sum(p.numel() for p in model.parameters())

    train_dataset = KuzushijiDataset(
        root / "splits" / f"fold{args.fold}_train.csv", root,
        KDViews(args.image_size, not args.stretch, processor), classes,
    )
    _, valid_transform = build_transforms(args.image_size, square_pad=not args.stretch)
    valid_dataset = KuzushijiDataset(
        root / "splits" / f"fold{args.fold}_valid.csv", root, valid_transform, classes,
    )
    with (root / "book_splits.json").open(encoding="utf-8") as handle:
        books = json.load(handle)[f"fold{args.fold}"]
    if train_dataset.books & valid_dataset.books:
        raise ValueError("Book leakage between train and validation splits")
    if train_dataset.books != set(books["train"]) or valid_dataset.books != set(books["valid"]):
        raise ValueError("CSV book membership disagrees with book_splits.json")
    shared_train = sum(train_dataset.class_counts[i] for i in shared_indices.tolist())
    valid_only = set(valid_dataset.class_counts) - set(train_dataset.class_counts)
    print(f"Device: {device}; student={args.model}, Params={parameters / 1e6:.6f}M", flush=True)
    print(f"Classes: student={len(classes)}, teacher={len(teacher_classes)}, "
          f"extra={len(classes) - len(teacher_classes)}", flush=True)
    print(f"Train={len(train_dataset):,}, Valid={len(valid_dataset):,}; "
          f"KD-covered train={shared_train:,} ({100 * shared_train / len(train_dataset):.3f}%); "
          f"valid-only classes={len(valid_only)}", flush=True)
    print(f"Original image backend; student={args.image_size}x{args.image_size}, "
          f"teacher={processor.size}; T={args.temperature}, lambda={args.kd_weight}; "
          f"teacher chunk={args.teacher_batch_size}", flush=True)
    if args.max_train_batches is not None or args.max_valid_batches is not None:
        print("SMOKE TEST: limited-batch metrics are not full-fold results.", flush=True)
    loader_options = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                          pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
                          worker_init_fn=seed_worker)
    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
        collate_fn=KDCollator(processor, shared_indices, args.kd_weight > 0), **loader_options,
    )
    valid_loader = DataLoader(
        valid_dataset, shuffle=False, generator=torch.Generator().manual_seed(args.seed + 1),
        **loader_options,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    early_stop = EarlyStopping(args.early_stop_patience, args.early_stop_min_delta,
                               args.early_stop_min_epochs)
    kd_metadata = {
        "method": "masked_kd", "teacher_dir": str(teacher_path),
        "teacher_num_classes": len(teacher_classes), "teacher_classes": teacher_classes,
        "shared_indices": shared_indices.tolist(), "temperature": args.temperature,
        "kd_weight": args.kd_weight,
        "teacher_input_size": {"height": int(processor.size["height"]),
                               "width": int(processor.size["width"])},
        "teacher_frozen": True,
        "kd_reduction": "T^2 * KL(teacher || student), mean over covered samples per batch",
        "train_kd_loss_log_reduction": "batch-size-weighted mean of the per-batch masked KD objective",
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "config.json").open("w", encoding="utf-8") as handle:
        json.dump({**vars(args), **kd_metadata, "classes": classes,
                   "torch_version": str(torch.__version__), "device_used": str(device),
                   "data_backend_used": "images", "student_params": parameters,
                   "train_samples": len(train_dataset), "train_shared_samples": shared_train,
                   "cudnn_benchmark_used": device.type == "cuda" and args.cudnn_benchmark},
                  handle, ensure_ascii=False, indent=2)
    fields = ["epoch", "lr", "train_loss", "train_ce_loss", "train_kd_loss", "train_top1",
              "train_top5", "train_samples", "train_shared_samples", "valid_loss", "valid_top1",
              "valid_top5", "early_stop_bad_epochs"]
    with (output / "log.csv").open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=fields).writeheader()
    best_top1, best_epoch, stopped_early = -1.0, 0, False
    for epoch in range(1, args.epochs + 1):
        metrics = train_one_epoch(
            model, teacher, train_loader, kd_loss, optimizer, device, scaler, args.kd_weight,
            args.teacher_batch_size, args.teacher_amp, args.max_train_batches, args.log_interval,
            not args.no_progress, f"[{epoch:03d}/{args.epochs}] Train KD",
        )
        valid_loss, valid_top1, valid_top5 = validate(
            model, valid_loader, torch.nn.CrossEntropyLoss(), device,
            max_batches=args.max_valid_batches, show_progress=not args.no_progress,
            progress_desc=f"[{epoch:03d}/{args.epochs}] Valid",
        )
        should_stop = early_stop.update(valid_top1, epoch)
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], **metrics,
               "valid_loss": valid_loss, "valid_top1": valid_top1, "valid_top5": valid_top5,
               "early_stop_bad_epochs": early_stop.bad_epochs}
        with (output / "log.csv").open("a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=fields).writerow(row)
        print(f"[{epoch:03d}/{args.epochs}] LR={row['lr']:.6f} | "
              f"Train Loss={metrics['train_loss']:.4f} CE={metrics['train_ce_loss']:.4f} "
              f"KD={metrics['train_kd_loss']:.4f} Top1={metrics['train_top1']:.2f} "
              f"Top5={metrics['train_top5']:.2f} | Valid Loss={valid_loss:.4f} "
              f"Top1={valid_top1:.2f} Top5={valid_top5:.2f} | "
              f"shared={metrics['train_shared_samples']}/{metrics['train_samples']}", flush=True)
        if valid_top1 > best_top1:
            best_top1, best_epoch = valid_top1, epoch
            torch.save({"epoch": epoch, "model_name": args.model, "fold": args.fold,
                        "num_classes": len(classes), "classes": classes, "args": vars(args),
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "valid_top1": valid_top1, "valid_top5": valid_top5,
                        "kd": kd_metadata}, output / "best.pth")
            print(f"Best student checkpoint updated: Top-1={best_top1:.2f}%", flush=True)
        scheduler.step()
        if should_stop:
            stopped_early = True
            print(f"Early stopping at epoch {epoch}; best checkpoint epoch={best_epoch}.", flush=True)
            break
    with (output / "training_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"epochs_completed": epoch, "max_epochs": args.epochs,
                   "stopped_early": stopped_early,
                   "stop_reason": "early_stopping" if stopped_early else "max_epochs",
                   "best_epoch": best_epoch, "best_valid_top1": best_top1,
                   "early_stop_patience": args.early_stop_patience,
                   "early_stop_min_delta": args.early_stop_min_delta,
                   "early_stop_min_epochs": args.early_stop_min_epochs,
                   "smoke_test": args.max_train_batches is not None or args.max_valid_batches is not None},
                  handle, indent=2)
    print(f"Training finished. Best Top-1={best_top1:.2f}%; student: {output / 'best.pth'}", flush=True)


if __name__ == "__main__":
    main()
