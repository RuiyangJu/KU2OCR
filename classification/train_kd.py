"""Train a full-vocabulary student with CE and masked METOM distillation.

From classification/:
    python train_kd.py --model efficientnet_b0 --fold 0 --method skd --device cuda
    python train_kd.py --model efficientnet_b0 --fold 0 --method lskd --device cuda
    python train_kd.py --model efficientnet_b0 --fold 0 --method dkd --device cuda

Uses paired packed caches when available, existing book folds, and native teacher preprocessing.
Uses existing torchdistill KD/DIST/SKD, torchdistill LogitStdKDLoss (LSKD),
and mdistiller dkd_loss (DKD).
Only teacher-covered targets receive distillation; every target receives full-vocabulary CE.
best.pth contains only the student model and is compatible with test_ce.py.
"""

import argparse
import csv
import json
import math
import os
import random
import shutil
import time
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from train_ce import (EarlyStopping, KuzushijiDataset, SquarePad, accuracy_topk,
                      build_model, build_transforms, seed_worker, validate)
from test_metom import load_model, model_classes
from packed_dataset import PackedKuzushijiDataset, load_manifest, stage_local_cache
from distillation_methods import METHODS, COMPONENTS, MaskedDistillationLoss, MaskedKDLoss


BASE_DIR = Path(__file__).absolute().parent
EXTRA_METHODS = ("lskd", "dkd")
METHOD_CHOICES = tuple(sorted(set(METHODS).union(EXTRA_METHODS)))
ALL_COMPONENTS = tuple(dict.fromkeys((*COMPONENTS, *EXTRA_METHODS)))


def loader_shm_reserve_bytes(args, teacher_size):
    """Budget both persistent loaders' queued FP32 batches and IPC headroom."""
    if args.num_workers == 0:
        return 0
    gib = 1024 ** 3
    student_bytes = args.batch_size * 3 * args.image_size ** 2 * 4
    teacher_bytes = args.batch_size * 3 * teacher_size ** 2 * 4 if args.kd_weight else 0
    slots = args.num_workers * args.prefetch_factor + 2
    estimated = math.ceil(1.5 * slots * (2 * student_bytes + teacher_bytes)) + gib
    return max(math.ceil(args.shm_reserve_gb * gib), estimated)


def check_loader_shm_space(reserve_bytes, shm_path="/dev/shm"):
    if not reserve_bytes or not Path(shm_path).is_dir():
        return
    free_bytes = shutil.disk_usage(shm_path).free
    if free_bytes < reserve_bytes:
        raise RuntimeError(
            f"DataLoader needs {reserve_bytes / 1024**3:.2f} GiB reserved in {shm_path}, "
            f"but only {free_bytes / 1024**3:.2f} GiB is free. "
            "Stop training before removing unused temporary cache copies from "
            "/dev/shm/ku2_ocr_cache (keep the original dataset/packed_* files). "
            "The next run prioritizes the teacher cache and reads any cache that "
            "cannot be staged in place. --num_workers 0 bypasses worker IPC."
        )


def stage_kd_caches(student_root, student_manifest, teacher_root, teacher_manifest,
                    cache_dir, show_progress, reserve_bytes):
    """Prioritize native teacher RGB, whose per-sample payload is larger."""
    paths = {"student": student_root, "teacher": teacher_root}
    for role, source, manifest in (("teacher", teacher_root, teacher_manifest),
                                   ("student", student_root, student_manifest)):
        try:
            paths[role] = stage_local_cache(source, manifest, cache_dir, show_progress,
                                            reserve_bytes=reserve_bytes)
        except OSError as exc:
            print(f"{role.capitalize()} cache will be read in place "
                  f"(local staging unavailable): {exc}", flush=True)
    return paths["student"], paths["teacher"]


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



class MaskedExternalDistillationLoss(nn.Module):
    """Add LSKD and DKD without changing the existing distillation_methods.py.

    Student logits are over the full vocabulary, teacher logits over Metom's
    smaller vocabulary. Student columns are selected in *teacher* class order;
    only samples whose GT is covered by Metom receive distillation.

    LSKD: use torchdistill.losses.mid_level.LogitStdKDLoss (KL-only output).
    DKD:  call the original mdistiller.distillers.DKD.dkd_loss directly.
    """

    def __init__(self, num_classes, shared_indices, temperature, method,
                 lskd_eps=1e-7, dkd_alpha=1.0, dkd_beta=8.0,
                 dkd_warmup_epochs=20):
        super().__init__()
        if method not in EXTRA_METHODS:
            raise ValueError(f"Unsupported external KD method: {method}")
        if shared_indices.numel() < 2:
            raise ValueError("LSKD / DKD require at least two teacher classes")
        if shared_indices.ndim != 1 or shared_indices.unique().numel() != shared_indices.numel():
            raise ValueError("shared_indices must contain distinct student class IDs")
        if (shared_indices < 0).any() or (shared_indices >= num_classes).any():
            raise ValueError("shared_indices contain an out-of-range student class ID")

        self.method = method
        self.temperature = float(temperature)
        self.dkd_alpha = float(dkd_alpha)
        self.dkd_beta = float(dkd_beta)
        self.dkd_warmup_epochs = int(dkd_warmup_epochs)
        self.epoch = 1
        self.register_buffer("shared_indices", shared_indices.clone().long())

        covered = torch.zeros(num_classes, dtype=torch.bool)
        covered[shared_indices] = True
        self.register_buffer("shared_lookup", covered)

        # global student ID -> local Metom column index (-1 means uncovered).
        local_lookup = torch.full((num_classes,), -1, dtype=torch.long)
        local_lookup[shared_indices] = torch.arange(len(shared_indices))
        self.register_buffer("student_to_teacher", local_lookup)

        if method == "lskd":
            try:
                from torchdistill.losses.mid_level import LogitStdKDLoss
            except ImportError as exc:
                raise ImportError(
                    "LSKD requires torchdistill with LogitStdKDLoss. "
                    "Install/use your current bundled torchdistill version."
                ) from exc
            self.reference_loss = LogitStdKDLoss(
                student_module_path=".", student_module_io="output",
                teacher_module_path=".", teacher_module_io="output",
                temperature=self.temperature, eps=lskd_eps,
                alpha=0.0, beta=1.0, reduction="batchmean",
            )
        else:
            try:
                # Import the real loss function from the official mdistiller package.
                from mdistiller.distillers.DKD import dkd_loss
            except ImportError as exc:
                raise ImportError(
                    "DKD requires the official mdistiller package. "
                    "Clone https://github.com/megvii-research/mdistiller "
                    "and run `pip install -e ./mdistiller` from its parent directory."
                ) from exc
            self.reference_loss = dkd_loss

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def compute_loss(self, student_logits, teacher_logits, labels):
        # The collator creates teacher pixels ONLY for covered GT targets,
        # maintaining exactly their original order in each student batch.
        covered_rows = self.shared_lookup[labels]
        count = int(covered_rows.sum().item())
        if teacher_logits.shape != (count, self.shared_indices.numel()):
            raise ValueError(
                f"Teacher logits shape {tuple(teacher_logits.shape)} must be "
                f"({count}, {self.shared_indices.numel()}) after covered-row selection"
            )
        if not count:
            zero = student_logits.float().sum() * 0.0
            return zero, {self.method: zero}

        # Compute KD outside autocast, with FP32 for numerical stability.
        student_shared = student_logits[covered_rows].float().index_select(
            1, self.shared_indices
        )
        teacher_shared = teacher_logits.float().detach()

        if self.method == "lskd":
            # torchdistill's LogitStdKDLoss with alpha=0 returns *unscaled*
            # KL (batchmean); multiply T^2 here to match conventional KD.
            io_s = {".": {"output": student_shared}}
            io_t = {".": {"output": teacher_shared}}
            loss = self.reference_loss(io_s, io_t) * (self.temperature ** 2)
        else:
            # mdistiller DKD needs local targets in the *teacher's* class order.
            local_targets = self.student_to_teacher[labels[covered_rows]]
            if (local_targets < 0).any():
                raise RuntimeError("Uncovered label survived the DKD row mask")
            loss = self.reference_loss(
                student_shared, teacher_shared, local_targets,
                self.dkd_alpha, self.dkd_beta, self.temperature,
            )
            # Match the original mdistiller DKD epoch warm-up mechanism.
            if self.dkd_warmup_epochs:
                loss = loss * min(self.epoch / self.dkd_warmup_epochs, 1.0)

        return loss, {self.method: loss}


class KDViews:
    """CE student preprocessing and native-size teacher view with shared affine draws.

    Each view is resized as its model expects before applying the same angle,
    relative translation and scale. The student keeps CE's square padding policy;
    the teacher keeps its official direct resize policy.
    """

    def __init__(self, image_size, square_pad, processor, preprocessed=False):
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
        self.preprocessed = preprocessed

    def __call__(self, image):
        if self.preprocessed:
            student, teacher = image
        else:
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


class PackedKDDataset(torch.utils.data.Dataset):
    """Pair identically indexed caches without decoding/opening original image files."""

    def __init__(self, student_root, student_manifest, teacher_root, teacher_manifest,
                 fold, transform):
        for key in ["source_sha256", "num_samples", "num_classes", "books"]:
            if student_manifest[key] != teacher_manifest[key]:
                raise ValueError(f"Student/teacher packed caches disagree: {key}")
        self.student = PackedKuzushijiDataset(student_root, student_manifest, fold, "train")
        self.teacher = PackedKuzushijiDataset(teacher_root, teacher_manifest, fold, "train")
        if not np.array_equal(self.student.indices, self.teacher.indices):
            raise ValueError("Student/teacher packed split row order differs")
        if not np.array_equal(self.student.labels, self.teacher.labels):
            raise ValueError("Student/teacher packed class IDs differ")
        self.transform = transform
        self.class_counts = self.student.class_counts
        self.books = self.student.books

    def __len__(self):
        return len(self.student)

    def __getitem__(self, index):
        student, label = self.student[index]
        teacher, teacher_label = self.teacher[index]
        if label != teacher_label:
            raise ValueError("Student/teacher sample labels differ")
        return self.transform((student, teacher)), label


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
        pixels = (self.processor(images=covered, return_tensors="pt", do_resize=False)["pixel_values"]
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
                    log_interval=100, show_progress=True, progress_desc="Train", ce_weight=1.0):
    model.train()
    teacher.eval()
    totals = dict(loss=0.0, ce=0.0, kd=0.0, samples=0, shared_samples=0, top1=0, top5=0,
                  data_seconds=0.0, step_seconds=0.0)
    component_totals = {name: 0.0 for name in ALL_COMPONENTS}
    batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    with tqdm(total=batches, desc=progress_desc, unit="batch", dynamic_ncols=True,
              mininterval=1.0, disable=not show_progress) as progress:
        last_end = time.perf_counter()
        for step, (images, teacher_pixels, labels) in enumerate(islice(loader, batches), 1):
            step_start = time.perf_counter()
            data_wait = step_start - last_end
            totals["data_seconds"] += data_wait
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
            if teacher_logits is not None:
                kd, components = kd_loss.compute_loss(logits, teacher_logits, labels)
            else:
                kd = logits.float().sum() * 0.0
                components = {name: kd for name in COMPONENTS}
            loss = ce_weight * ce + kd_weight * kd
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
            for name, value in components.items():
                component_totals[name] += value.item() * size
            top1, top5 = accuracy_topk(logits, labels)
            totals["top1"] += top1
            totals["top5"] += top5
            step_seconds = time.perf_counter() - step_start
            totals["step_seconds"] += step_seconds
            message = (f"CE={totals['ce'] / totals['samples']:.4f}, "
                       f"{kd_loss.method.upper()}={totals['kd'] / totals['samples']:.4f}, "
                       f"Top1={100 * totals['top1'] / totals['samples']:.2f}%, "
                       f"data={data_wait:.2f}s, step={step_seconds:.2f}s")
            if show_progress:
                progress.set_postfix_str(message, refresh=False)
            elif log_interval and step % log_interval == 0:
                print(f"Train batch {step}/{batches}: {message}, shared={shared_count}/{size}", flush=True)
            progress.update(1)
            last_end = time.perf_counter()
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
        "train_data_seconds": totals["data_seconds"],
        "train_step_seconds": totals["step_seconds"],
        **{f"train_{name}_loss": value / totals["samples"] for name, value in component_totals.items()},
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
    parser.add_argument("--prefetch_factor", type=int, default=1,
                        help="Batches prefetched per worker; used only with num_workers > 0")
    parser.add_argument("--shm_reserve_gb", type=float, default=4.0,
                        help="Minimum /dev/shm space for DataLoader; raised to the estimated queue budget")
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
    parser.add_argument("--data_backend", choices=["auto", "images", "packed"], default="auto",
                        help="Packed requires both native student and teacher caches")
    parser.add_argument("--packed_root", help="Defaults to dataset_root/packed_<image_size>[_stretch]")
    parser.add_argument("--teacher_packed_root", help="Defaults to dataset_root/packed_<teacher_size>_metom")
    parser.add_argument("--cache_dir", default="/dev/shm/ku2_ocr_cache")
    parser.add_argument("--no_local_cache", action="store_true", help="Read both caches in place")
    parser.add_argument("--teacher_dir", default=str(BASE_DIR / "models/Metom"))
    parser.add_argument("--teacher_repo_id", default="SakanaAI/Metom")
    parser.add_argument("--teacher_revision", default="main")
    parser.add_argument("--allow_teacher_download", action="store_true",
                        help="Download missing teacher files; local-only by default")
    parser.add_argument("--teacher_batch_size", type=int, default=128,
                        help="No-grad teacher forward chunk size, independent of student batch size")
    parser.add_argument("--teacher_amp", action="store_true", help="FP16 teacher on CUDA; FP32 by default")
    parser.add_argument("--attn_implementation", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--method", choices=METHOD_CHOICES, default="kd")
    parser.add_argument("--lskd_eps", type=float, default=1e-7,
                        help="torchdistill LogitStdKDLoss numerical stabilizer")
    parser.add_argument("--dkd_alpha", type=float, default=1.0,
                        help="mdistiller DKD target-class term coefficient")
    parser.add_argument("--dkd_beta", type=float, default=8.0,
                        help="mdistiller DKD non-target term coefficient")
    parser.add_argument("--dkd_warmup_epochs", type=int, default=20,
                        help="DKD loss warmup; 0 disables warmup")
    parser.add_argument("--dist_beta", type=float, default=1.0)
    parser.add_argument("--dist_gamma", type=float, default=1.0)
    parser.add_argument("--skd_mode", choices=["paper", "code"], default="code",
                        help="torchdistill SKD reference mode (recorded in config)")
    parser.add_argument("--skd_tikhonov", type=float, default=0.1)
    parser.add_argument("--skd_instance_weight", type=float, default=1.0)
    parser.add_argument("--skd_direction_weight", type=float, default=1.0)
    parser.add_argument("--ce_weight", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--kd_weight", type=float, default=1.0,
                        help="Lambda in ce_weight * CE + lambda * masked distillation; 0 is a CE ablation")
    parser.add_argument("--max_train_batches", type=int, help="Smoke test only")
    parser.add_argument("--max_valid_batches", type=int, help="Smoke test only")
    parser.add_argument("--no_progress", action="store_true")
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--early_stop_patience", type=int, default=0)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.01)
    parser.add_argument("--early_stop_min_epochs", type=int, default=50)
    args = parser.parse_args(argv)
    for key in ["epochs", "batch_size", "image_size", "teacher_batch_size", "cpu_threads", "prefetch_factor"]:
        if getattr(args, key) <= 0:
            parser.error(f"--{key} must be positive")
    for key in ["max_train_batches", "max_valid_batches"]:
        if getattr(args, key) is not None and getattr(args, key) <= 0:
            parser.error(f"--{key} must be positive")
    for key in ["lr", "temperature", "skd_tikhonov", "lskd_eps"]:
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f"--{key} must be finite and positive")
    for key in ["weight_decay", "kd_weight", "ce_weight", "dist_beta", "dist_gamma", "shm_reserve_gb",
                "skd_instance_weight", "skd_direction_weight", "early_stop_min_delta",
                "dkd_alpha", "dkd_beta"]:
        if not math.isfinite(getattr(args, key)) or getattr(args, key) < 0:
            parser.error(f"--{key} must be finite and nonnegative")
    for key in ["num_workers", "log_interval", "early_stop_patience", "early_stop_min_epochs",
                "dkd_warmup_epochs"]:
        if getattr(args, key) < 0:
            parser.error(f"--{key} must be nonnegative")
    if args.teacher_amp and args.device == "cpu":
        parser.error("--teacher_amp requires CUDA")
    return args


def main(argv=None):
    args = parse_args(argv)
    root = Path(args.dataset_root)
    output = Path(args.output_dir) / f"{args.model}_fold{args.fold}_{args.method}"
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
    if args.method in EXTRA_METHODS:
        kd_loss = MaskedExternalDistillationLoss(
            len(classes), shared_indices, args.temperature, args.method,
            lskd_eps=args.lskd_eps,
            dkd_alpha=args.dkd_alpha, dkd_beta=args.dkd_beta,
            dkd_warmup_epochs=args.dkd_warmup_epochs,
        ).to(device)
    else:
        kd_loss = MaskedDistillationLoss(
            len(classes), shared_indices, args.temperature, args.method,
            args.dist_beta, args.dist_gamma, args.skd_mode, args.skd_tikhonov,
            args.skd_instance_weight, args.skd_direction_weight,
        ).to(device)
    model = build_model(args.model, len(classes), pretrained=not args.no_pretrained).to(device)
    teacher.to(device)
    parameters = sum(p.numel() for p in model.parameters())

    packed_root = Path(args.packed_root or root / (
        f"packed_{args.image_size}" + ("_stretch" if args.stretch else "")))
    teacher_size = int(processor.size["height"])
    shm_reserve = loader_shm_reserve_bytes(args, teacher_size)
    check_loader_shm_space(shm_reserve)
    teacher_packed_root = Path(args.teacher_packed_root or root / f"packed_{teacher_size}_metom")
    use_packed = (args.data_backend == "packed" or args.data_backend == "auto"
                  and (packed_root / "manifest.json").is_file()
                  and (teacher_packed_root / "manifest.json").is_file())
    _, valid_transform = build_transforms(args.image_size, square_pad=not args.stretch,
                                          preprocessed=use_packed)
    cache_metadata = {}
    if use_packed:
        if processor.size["width"] != teacher_size or int(processor.resample) != 3:
            raise ValueError("Packed teacher requires square native inputs with bicubic resize")
        student_manifest = load_manifest(packed_root, root, args.image_size, not args.stretch)
        teacher_manifest = load_manifest(teacher_packed_root, root, teacher_size, False, "bicubic")
        if student_manifest["num_classes"] != len(classes) or teacher_manifest["num_classes"] != len(classes):
            raise ValueError("Packed cache class count disagrees with classes.json")
        student_local, teacher_local = packed_root, teacher_packed_root
        if not args.no_local_cache:
            cache_root = Path(args.cache_dir).expanduser()
            cache_root.mkdir(parents=True, exist_ok=True)
            on_shm = (Path("/dev/shm").is_dir()
                      and cache_root.stat().st_dev == Path("/dev/shm").stat().st_dev)
            cache_reserve = max(512 * 1024 ** 2, shm_reserve) if on_shm else 512 * 1024 ** 2
            student_local, teacher_local = stage_kd_caches(
                packed_root, student_manifest, teacher_packed_root, teacher_manifest,
                args.cache_dir, not args.no_progress, cache_reserve,
            )
        train_dataset = PackedKDDataset(
            student_local, student_manifest, teacher_local, teacher_manifest, args.fold,
            KDViews(args.image_size, not args.stretch, processor, preprocessed=True),
        )
        valid_dataset = PackedKuzushijiDataset(student_local, student_manifest, args.fold,
                                               "valid", valid_transform)
        cache_metadata = {"student_packed_build_id": student_manifest["build_id"],
                          "teacher_packed_build_id": teacher_manifest["build_id"],
                          "cache_priority": "teacher",
                          "student_cache_used": str(student_local), "teacher_cache_used": str(teacher_local)}
        print(f"Packed student: {student_local}\nPacked teacher: {teacher_local}", flush=True)
    else:
        train_dataset = KuzushijiDataset(
            root / "splits" / f"fold{args.fold}_train.csv", root,
            KDViews(args.image_size, not args.stretch, processor), classes,
        )
        valid_dataset = KuzushijiDataset(
            root / "splits" / f"fold{args.fold}_valid.csv", root, valid_transform, classes,
        )
    with (root / "book_splits.json").open(encoding="utf-8") as handle:
        books = json.load(handle)[f"fold{args.fold}"]
    if train_dataset.books & valid_dataset.books:
        raise ValueError("Book leakage between train and validation splits")
    if train_dataset.books != set(books["train"]) or valid_dataset.books != set(books["valid"]):
        raise ValueError("CSV book membership disagrees with book_splits.json")
    shared_train = sum(train_dataset.class_counts.get(i, 0) for i in shared_indices.tolist())
    valid_only = set(valid_dataset.class_counts) - set(train_dataset.class_counts)
    method_source = "mdistiller" if args.method == "dkd" else "torchdistill"
    print(f"Method: {args.method.upper()} ({method_source}); SKD mode: {args.skd_mode}", flush=True)
    print(f"Device: {device}; student={args.model}, Params={parameters / 1e6:.6f}M", flush=True)
    print(f"Classes: student={len(classes)}, teacher={len(teacher_classes)}, "
          f"extra={len(classes) - len(teacher_classes)}", flush=True)
    print(f"Train={len(train_dataset):,}, Valid={len(valid_dataset):,}; "
          f"KD-covered train={shared_train:,} ({100 * shared_train / len(train_dataset):.3f}%); "
          f"valid-only classes={len(valid_only)}", flush=True)
    print(f"Data backend: {'paired packed RGB' if use_packed else 'original images'}; "
          f"student={args.image_size}x{args.image_size}, "
          f"teacher={processor.size}; T={args.temperature}, lambda={args.kd_weight}; "
          f"teacher chunk={args.teacher_batch_size}", flush=True)
    if args.max_train_batches is not None or args.max_valid_batches is not None:
        print("SMOKE TEST: limited-batch metrics are not full-fold results.", flush=True)
    check_loader_shm_space(shm_reserve)
    print(f"DataLoader: workers={args.num_workers}, prefetch_factor="
          f"{args.prefetch_factor if args.num_workers else 'disabled'}, "
          f"/dev/shm reserve={shm_reserve / 1024**3:.2f} GiB", flush=True)
    loader_options = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                          pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
                          worker_init_fn=seed_worker)
    if args.num_workers:
        loader_options["prefetch_factor"] = args.prefetch_factor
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
        "method": args.method,
        "loss_library": method_source,
        "loss_library_path": (
            "mdistiller.distillers.DKD.dkd_loss" if args.method == "dkd"
            else "torchdistill.losses.mid_level.LogitStdKDLoss" if args.method == "lskd"
            else str(BASE_DIR / "torchdistill/torchdistill/losses/mid_level.py")
        ),
        "skd_mode": args.skd_mode if args.method == "skd" else None, "teacher_dir": str(teacher_path),
        "teacher_num_classes": len(teacher_classes), "teacher_classes": teacher_classes,
        "shared_indices": shared_indices.tolist(), "temperature": args.temperature,
        "kd_weight": args.kd_weight,
        "teacher_input_size": {"height": int(processor.size["height"]),
                               "width": int(processor.size["width"])},
        "teacher_frozen": True,
        "kd_reduction": "distillation on covered rows and teacher-ordered shared columns",
        "loss_formula": "ce_weight * CE(all classes/samples) + kd_weight * distillation",
        "single_covered_sample": "DIST intra and SKD direction skipped (undefined batch relation)",
        "lskd_applies_temperature_squared_outside_torchdistill": args.method == "lskd",
        "lskd_eps": args.lskd_eps if args.method == "lskd" else None,
        "dkd_alpha": args.dkd_alpha if args.method == "dkd" else None,
        "dkd_beta": args.dkd_beta if args.method == "dkd" else None,
        "dkd_warmup_epochs": args.dkd_warmup_epochs if args.method == "dkd" else None,
        "ce_weight": args.ce_weight, "dist_beta": args.dist_beta, "dist_gamma": args.dist_gamma,
        "skd_instance_weight": args.skd_instance_weight,
        "skd_direction_weight": args.skd_direction_weight, "skd_tikhonov": args.skd_tikhonov,
        "train_kd_loss_log_reduction": "batch-size-weighted mean of the per-batch masked KD objective",
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "config.json").open("w", encoding="utf-8") as handle:
        json.dump({**vars(args), **kd_metadata, "classes": classes,
                   "torch_version": str(torch.__version__), "device_used": str(device),
                   "data_backend_used": "packed" if use_packed else "images", **cache_metadata,
                   "loader_shm_reserve_gb": shm_reserve / 1024**3,
                   "student_params": parameters,
                   "train_samples": len(train_dataset), "train_shared_samples": shared_train,
                   "cudnn_benchmark_used": device.type == "cuda" and args.cudnn_benchmark},
                  handle, ensure_ascii=False, indent=2)
    fields = ["epoch", "lr", "train_loss", "train_ce_loss", "train_kd_loss", "train_top1",
              "train_top5", "train_samples", "train_shared_samples", "train_data_seconds",
              "train_step_seconds", "valid_loss", "valid_top1",
              "valid_top5", "early_stop_bad_epochs"]
    fields += [f"train_{name}_loss" for name in ALL_COMPONENTS]
    with (output / "log.csv").open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=fields).writeheader()
    best_top1, best_epoch, stopped_early = -1.0, 0, False
    for epoch in range(1, args.epochs + 1):
        if args.method == "dkd":
            kd_loss.set_epoch(epoch)
        metrics = train_one_epoch(
            model, teacher, train_loader, kd_loss, optimizer, device, scaler, args.kd_weight,
            args.teacher_batch_size, args.teacher_amp, args.max_train_batches, args.log_interval,
            not args.no_progress, f"[{epoch:03d}/{args.epochs}] Train {args.method.upper()}", args.ce_weight,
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
              f"{args.method.upper()}={metrics['train_kd_loss']:.4f} Top1={metrics['train_top1']:.2f} "
              f"Top5={metrics['train_top5']:.2f} | Valid Loss={valid_loss:.4f} "
              f"Top1={valid_top1:.2f} Top5={valid_top5:.2f} | "
              f"shared={metrics['train_shared_samples']}/{metrics['train_samples']} | "
              f"data={metrics['train_data_seconds']:.1f}s step={metrics['train_step_seconds']:.1f}s", flush=True)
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

