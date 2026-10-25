import argparse
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import time

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler

from data import (CharacterDataset, FILL, box_quads, normalize, plan_tiles,
                  read_all, read_rgb, region_target, seed_worker)
from geometry import COUNT_PEAK_DEFAULTS
from loss import RegionLoss
from model import RegionNet
from train import DEFAULT_CONFIG as PRETRAIN_CONFIG, atomic_checkpoint, merge_config


BASE = Path(__file__).resolve().parent
EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
DEFAULT_CONFIG = {
    "checkpoint": None, "output": "runs/ndl_finetune",
    "dataset": None, "images": None, "labels": None, "selection": None,
    "valid_masks": None, "val_dataset": None, "val_images": None,
    "val_labels": None, "val_selection": None, "val_valid_masks": None,
    "codh_dataset": None, "replay_ratio": None, "seed": 123,
    "training_scope": "ndl_finetune",
    "data": {
        "target_geometry": "quadrilateral-v1", "sampling": "reviewed-lines-v1",
        "input_size": 1280, "line_short_side": 96, "tile_overlap": 128,
        "max_scaled_pixels": 20000000, "orientation": "auto",
        "color_jitter": 0.10, "gaussian_sigma": 0.25, "box_expansion": 0.0,
        "allow_empty": False,
    },
    "train": {
        "batch_size": 4, "workers": 4, "max_steps": 2000, "max_epochs": None,
        "learning_rate": 2e-5, "weight_decay": 5e-4,
        "lr_decay_steps": 1000, "lr_gamma": 0.5, "amp": True,
        "negative_ratio": 3.0, "empty_negative_pixels": 500,
        "gradient_clip": 5.0, "freeze_bn": True,
        "checkpoint_every": 200, "validate_every": 200, "log_every": 10,
    },
}


def read_reviewed(images, labels, selection=None):
    images, labels = Path(images), Path(labels)
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError(f"Expected image and label directories: {images}, {labels}")
    if selection:
        names = []
        for row in Path(selection).read_text().splitlines():
            row = row.strip()
            if not row or row.startswith("#"):
                continue
            if Path(row).name != row or row in (".", ".."):
                raise ValueError("Selection entries must be flat image/label filenames or stems")
            name = Path(row).stem if Path(row).suffix.lower() in (*EXTENSIONS, ".txt") else row
            if name in names:
                raise ValueError(f"Duplicate selection: {name}")
            names.append(name)
        paths = [labels / f"{name}.txt" for name in names]
    else:
        paths = sorted(labels.glob("*.txt"))
    if not paths:
        raise ValueError("No reviewed YOLO labels selected")
    records = []
    for label in paths:
        if not label.is_file():
            raise FileNotFoundError(f"Missing selected label: {label}")
        matches = [images / (label.stem + extension)
                   for extension in (*EXTENSIONS, *(e.upper() for e in EXTENSIONS))
                   if (images / (label.stem + extension)).is_file()]
        matches = list(dict.fromkeys(matches))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one image for {label.name}; found {matches}")
        records.append((matches[0].resolve(), label.resolve()))
    return records


def reviewed_boxes(path, width, height, allow_empty=False):
    boxes = []
    for number, row in enumerate(Path(path).read_text().splitlines(), 1):
        if not row.strip():
            continue
        values = np.asarray([float(v) for v in row.split()], dtype=np.float64)
        if values.shape != (5,) or not np.isfinite(values).all():
            raise ValueError(f"{path}:{number}: expected finite class cx cy w h")
        label, cx, cy, bw, bh = values
        if label < 0 or label != int(label) or bw <= 0 or bh <= 0:
            raise ValueError(f"{path}:{number}: invalid class or box size")
        edges = np.array([cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2])
        if np.any(edges < -1e-6) or np.any(edges > 1 + 1e-6):
            raise ValueError(f"{path}:{number}: character box extends outside the image")
        boxes.append(np.clip(edges, 0, 1) * [width, height, width, height])
    if not boxes and not allow_empty:
        raise ValueError(f"Empty label: {path}; use --allow-empty only for reviewed blank images")
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) and len(np.unique(np.round(boxes, 6), axis=0)) != len(boxes):
        raise ValueError(f"Duplicate character boxes: {path}")
    return boxes


def padded_valid(valid, x, y, size):
    height, width = valid.shape
    th, tw = min(size, height-y), min(size, width-x)
    ph, pw = ((th+31)//32)*32, ((tw+31)//32)*32
    pixels = np.zeros((ph, pw), dtype=np.uint8)
    pixels[:th, :tw] = valid[y:y+th, x:x+tw]
    return pixels, th, tw


class ReviewedLineDataset(Dataset):
    def __init__(self, records, settings, valid_masks=None, augment=True):
        self.settings, self.augment = dict(settings), augment
        self.size = settings["input_size"]
        self.records, self.tiles, self.manifest = [], [], []
        digest = hashlib.sha256()
        for path, label in records:
            with Image.open(path) as image:
                width, height = image.size
            boxes = reviewed_boxes(label, width, height, settings["allow_empty"])
            orientation = settings["orientation"]
            vertical = height >= width if orientation == "auto" else orientation == "vertical"
            scale = settings["line_short_side"] / (width if vertical else height)
            rw, rh = max(1, round(width*scale)), max(1, round(height*scale))
            if rw*rh > settings["max_scaled_pixels"]:
                raise ValueError(f"Scaled line too large: {path}")
            scaled = boxes * [rw/width, rh/height, rw/width, rh/height]
            mask_path = Path(valid_masks) / f"{path.stem}.png" if valid_masks else None
            valid = np.ones((rh, rw), dtype=np.uint8)
            if mask_path:
                valid = self.read_valid(mask_path, width, height, rw, rh)
            positions, _ = plan_tiles(scaled, rw, rh, self.size,
                                      settings["tile_overlap"], settings["gaussian_sigma"])
            covered = np.zeros(len(boxes), dtype=bool)
            retained = []
            for x, y in positions:
                pixels, th, tw = padded_valid(valid, x, y, self.size)
                relative = scaled - [x, y, x, y]
                target, mask = region_target(box_quads(relative), pixels,
                                             settings["gaussian_sigma"], settings["box_expansion"])
                if not (mask > 0.5).any():
                    continue
                retained.append((x, y))
                full = ((relative[:, :2] >= -1e-5).all(axis=1)
                        & (relative[:, 2:] <= [tw+1e-5, th+1e-5]).all(axis=1))
                for index in np.flatnonzero(full):
                    cx, cy = np.floor((relative[index, :2]+relative[index, 2:])/4).astype(int)
                    if (0 <= cy < mask.shape[1] and 0 <= cx < mask.shape[2]
                            and mask[0, cy, cx] > 0.5 and target[0, cy, cx] >= 0.1):
                        covered[index] = True
            if not retained or not covered.all():
                raise ValueError(f"{path}: no valid positive center for characters "
                                 f"{np.flatnonzero(~covered).tolist()}; inspect masks/boxes or increase input_size")
            index = len(self.records)
            self.records.append((path, label, width, height, rw, rh, scaled, mask_path))
            self.tiles.extend((index, x, y) for x, y in retained)
            record = {"image": str(path), "label": str(label), "width": width, "height": height,
                      "scaled_width": rw, "scaled_height": rh, "characters": len(boxes),
                      "vertical": vertical, "valid_mask": str(mask_path) if mask_path else None,
                      "tiles": retained}
            self.manifest.append(record)
            digest.update(json.dumps(record, sort_keys=True).encode())
            digest.update(label.read_bytes())
            # Detect changed inputs on resume without hashing multi-gigabyte replay images.
            stat = path.stat()
            digest.update(f"{stat.st_size},{stat.st_mtime_ns}".encode())
            if mask_path:
                digest.update(mask_path.read_bytes())
        self.fingerprint = digest.hexdigest()

    @staticmethod
    def read_valid(path, width, height, rw, rh):
        if not path.is_file():
            raise FileNotFoundError(f"Missing valid mask: {path}")
        with Image.open(path) as image:
            if image.size != (width, height):
                raise ValueError(f"Valid mask/image size mismatch: {path}")
            mask = (np.asarray(image.convert("L")) > 0).astype(np.uint8)
        return cv2.resize(mask, (rw, rh), interpolation=cv2.INTER_NEAREST)

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, index):
        record, x, y = self.tiles[index]
        path, _, width, height, rw, rh, boxes, mask_path = self.records[record]
        image = read_rgb(path)
        if image.shape[:2] != (height, width):
            raise ValueError(f"Image dimensions changed: {path}")
        image = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
        valid = (self.read_valid(mask_path, width, height, rw, rh) if mask_path
                 else np.ones((rh, rw), dtype=np.uint8))
        pixels, th, tw = padded_valid(valid, x, y, self.size)
        patch = np.full((*pixels.shape, 3), FILL, dtype=np.uint8)
        patch[:th, :tw] = image[y:y+th, x:x+tw]
        amount = self.settings["color_jitter"] if self.augment else 0
        if amount:
            patch = patch.astype(np.float32)
            gray = patch.mean(axis=2, keepdims=True)
            patch = gray + random.uniform(1-amount, 1+amount)*(patch-gray)
            patch = ((patch-127.5)*random.uniform(1-amount, 1+amount)
                     + 127.5 + random.uniform(-amount, amount)*255)
            patch = np.clip(patch, 0, 255).astype(np.uint8)
        # Unknown areas supply no supervised loss. Keep their appearance as context.
        patch[th:, :] = FILL
        patch[:, tw:] = FILL
        target, mask = region_target(box_quads(boxes)-[x, y], pixels,
                                     self.settings["gaussian_sigma"], self.settings["box_expansion"])
        return normalize(patch), target, mask


def collate_tiles(batch):
    height = max(item[0].shape[1] for item in batch)
    width = max(item[0].shape[2] for item in batch)
    background = normalize(np.full((1, 1, 3), FILL, dtype=np.uint8))
    images = background[None].expand(len(batch), 3, height, width).clone()
    target = torch.zeros((len(batch), 1, height//2, width//2))
    mask = torch.zeros_like(target)
    for index, (image, truth, valid) in enumerate(batch):
        h, w = image.shape[1:]
        images[index, :, :h, :w] = image
        target[index, :, :h//2, :w//2] = truth
        mask[index, :, :h//2, :w//2] = valid
    return images, target, mask


class ReplaySampler(Sampler):
    def __init__(self, ndl_count, replay_count, ratio, seed):
        self.ndl_count, self.replay_count = ndl_count, replay_count
        self.extra = math.ceil(ndl_count*ratio/(1-ratio)) if replay_count else 0
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return self.ndl_count + self.extra

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed+self.epoch)
        indices = torch.arange(self.ndl_count)
        if self.extra:
            extra = torch.randint(self.replay_count, (self.extra,), generator=generator)+self.ndl_count
            indices = torch.cat((indices, extra))
        return iter(indices[torch.randperm(len(indices), generator=generator)].tolist())


def check_holdout(train_records, val_records):
    def page_key(path):
        return path.stem.split("__bbox_", 1)[0]
    train_paths = {path.resolve() for path, _ in train_records}
    train_pages = {page_key(path) for path, _ in train_records}
    overlap = [str(path) for path, _ in val_records
               if path.resolve() in train_paths or page_key(path) in train_pages]
    if overlap:
        raise ValueError(f"Train/validation images or NDL source pages overlap: {overlap[:5]}")


def set_train_mode(model, freeze_bn):
    model.train()
    if freeze_bn:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()


def finish_epoch(epoch, next_batch, batches, updates, skipped_batches, amp_overflows):
    if updates == 0 and skipped_batches == 0:
        if amp_overflows:
            # A tiny epoch may contain only GradScaler calibration skips. Retry
            # with its reduced scale without consuming the requested epoch budget.
            return epoch, 0
        raise RuntimeError("No optimizer updates in an epoch; check valid masks")
    return (epoch+1, 0) if next_batch >= batches else (epoch, next_batch)


@torch.inference_mode()
def evaluate(model, loader, criterion, device, amp):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        images, target, mask = [item.to(device, non_blocking=True) for item in batch]
        with torch.autocast(device_type=device.type, enabled=amp):
            loss = criterion(model(images), target, mask)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss")
        total += loss.item()*len(images)
        count += len(images)
    return total/count


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint", type=Path, help="Initial region weights; new optimizer and step=0")
    weights.add_argument("--resume", type=Path, help="Resume this script's last.pt with optimizer state")
    parser.add_argument("--config", type=Path, help="Optional JSON overrides; relative paths use its directory")
    for name in ("dataset", "images", "labels", "selection", "valid-masks", "val-dataset",
                 "val-images", "val-labels", "val-selection", "val-valid-masks", "codh-dataset", "output"):
        parser.add_argument("--"+name, type=Path)
    for name in ("batch-size", "workers", "max-steps", "epochs", "save-every", "validate-every",
                 "log-every", "input-size", "line-short-side", "tile-overlap", "seed"):
        parser.add_argument("--"+name, type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lr-decay-steps", type=int, help="Optimizer updates between learning-rate decays")
    parser.add_argument("--replay-ratio", type=float, help="CODH fraction of sampled tiles; default 0.25 with --codh-dataset")
    parser.add_argument("--orientation", choices=("auto", "vertical", "horizontal"))
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--allow-empty", action="store_true", help="Allow reviewed blank line images")
    parser.add_argument("--train-bn", action="store_true", help="Update BatchNorm statistics; default freezes statistics")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Check labels, masks and tile coverage; write nothing")
    return parser.parse_args(argv)


def configure(args, checkpoint):
    resume = args.resume is not None
    config = deepcopy(checkpoint["config"] if resume else DEFAULT_CONFIG)
    if not resume:
        source = checkpoint.get("config", {})
        for name in ("gaussian_sigma", "box_expansion"):
            if name in source.get("data", {}):
                config["data"][name] = source["data"][name]
        if "line_short_side" in source.get("predict", {}):
            config["data"]["line_short_side"] = source["predict"]["line_short_side"]
    config_base = args.config.resolve().parent if args.config else BASE
    if args.config:
        merge_config(config, json.loads(args.config.read_text()))
    path_keys = ("checkpoint", "dataset", "images", "labels", "selection", "valid_masks",
                 "val_dataset", "val_images", "val_labels", "val_selection", "val_valid_masks",
                 "codh_dataset", "output")
    for name in path_keys:
        value = getattr(args, name, None)
        if value is not None:
            config[name] = str(value.resolve())
        elif config.get(name) is not None:
            config[name] = str((config_base/config[name]).resolve())
    for prefix in ("", "val_"):
        root = config.get(prefix+"dataset")
        for name, folder in (("images", "images"), ("labels", "labels")):
            key = prefix+name
            if root and not config.get(key):
                config[key] = str(Path(root)/folder)
    if not config.get("images") or not config.get("labels"):
        raise ValueError("Provide --dataset with images/labels, or both --images and --labels")
    if bool(config.get("val_images")) != bool(config.get("val_labels")):
        raise ValueError("Validation requires both --val-images and --val-labels, or --val-dataset")
    if not config.get("val_images") and (config.get("val_selection") or config.get("val_valid_masks")):
        raise ValueError("Validation selection/masks require a validation dataset")
    for name in ("batch_size", "workers", "max_steps", "validate_every", "log_every", "lr_decay_steps"):
        if getattr(args, name) is not None:
            config["train"][name] = getattr(args, name)
    for name in ("input_size", "line_short_side", "tile_overlap", "orientation"):
        if getattr(args, name) is not None:
            config["data"][name] = getattr(args, name)
    for name in ("seed", "replay_ratio"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    if args.lr is not None:
        config["train"]["learning_rate"] = args.lr
    if args.epochs is not None:
        config["train"]["max_epochs"] = args.epochs
        if args.max_steps is None:
            config["train"]["max_steps"] = None
    elif args.max_steps is not None:
        config["train"]["max_epochs"] = None
    if args.save_every is not None:
        config["train"]["checkpoint_every"] = args.save_every
    if args.allow_empty:
        config["data"]["allow_empty"] = True
    if args.train_bn:
        config["train"]["freeze_bn"] = False
    if args.no_amp:
        config["train"]["amp"] = False
    if config["replay_ratio"] is None:
        config["replay_ratio"] = 0.25 if config["codh_dataset"] else 0.0
    if not 0 <= config["replay_ratio"] < 1:
        raise ValueError("replay_ratio must be in [0, 1)")
    if config["replay_ratio"] and not config["codh_dataset"]:
        raise ValueError("Positive replay_ratio requires --codh-dataset")
    settings, data = config["train"], config["data"]
    if data["input_size"] < 64 or data["input_size"] % 32:
        raise ValueError("input_size must be a multiple of 32 and >= 64")
    if not 1 <= data["line_short_side"] <= data["input_size"]:
        raise ValueError("Require 1 <= line_short_side <= input_size")
    if not 0 <= data["tile_overlap"] < data["input_size"]:
        raise ValueError("Require 0 <= tile_overlap < input_size")
    if data["orientation"] not in ("auto", "vertical", "horizontal"):
        raise ValueError("Invalid orientation")
    if data["sampling"] != "reviewed-lines-v1" or data["target_geometry"] != "quadrilateral-v1":
        raise ValueError("Unsupported fine-tuning sampling/target geometry")
    if not 0 <= data["color_jitter"] <= 1 or data["max_scaled_pixels"] < 1:
        raise ValueError("Invalid color_jitter/max_scaled_pixels")
    if (not math.isfinite(data["gaussian_sigma"]) or data["gaussian_sigma"] <= 0
            or not math.isfinite(data["box_expansion"]) or data["box_expansion"] < 0):
        raise ValueError("Invalid Gaussian target settings")
    for key in ("learning_rate", "weight_decay", "lr_gamma", "gradient_clip", "negative_ratio"):
        if not math.isfinite(settings[key]):
            raise ValueError(f"{key} must be finite")
    for key in ("batch_size", "checkpoint_every", "validate_every", "log_every", "lr_decay_steps", "empty_negative_pixels"):
        if settings[key] < 1:
            raise ValueError(f"{key} must be >= 1")
    if settings["workers"] < 0 or settings["learning_rate"] <= 0 or settings["weight_decay"] < 0:
        raise ValueError("Invalid worker count or optimizer settings")
    if not 0 < settings["lr_gamma"] <= 1 or settings["gradient_clip"] <= 0 or settings["negative_ratio"] <= 0:
        raise ValueError("Invalid LR decay, gradient clip or negative ratio")
    limits = [settings["max_steps"], settings["max_epochs"]]
    if all(value is None for value in limits) or any(value is not None and value < 1 for value in limits):
        raise ValueError("Set positive max_steps and/or max_epochs")
    if config["training_scope"] != "ndl_finetune":
        raise ValueError("Expected training_scope=ndl_finetune")
    if not resume:
        config["predict"] = dict(COUNT_PEAK_DEFAULTS, **deepcopy(PRETRAIN_CONFIG["predict"]))
        config["predict"].update(checkpoint.get("config", {}).get("predict", {}))
        if args.config:
            config["predict"].update(json.loads(args.config.read_text()).get("predict", {}))
        # Preserve the trained inference scale in checkpoints consumed by predict.py.
        config["predict"]["line_short_side"] = data["line_short_side"]
    return config


def replay_fingerprint(records, dataset):
    digest = hashlib.sha256(dataset.plan_fingerprint.encode())
    for path, label in records:
        digest.update(str(path).encode())
        digest.update(label.read_bytes())
        stat = path.stat()
        digest.update(f"{stat.st_size},{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def main(argv=None):
    args = parse_args(argv)
    # Resolve the initialization path before reading its embedded configuration.
    overrides = json.loads(args.config.read_text()) if args.config else {}
    config_base = args.config.resolve().parent if args.config else BASE
    source_path = args.resume or args.checkpoint
    if source_path is None:
        if not overrides.get("checkpoint"):
            raise ValueError("A new fine-tuning run requires --checkpoint (or checkpoint in --config)")
        source_path = config_base/overrides["checkpoint"]
    source_path = source_path.resolve()
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "regionscore-v1":
        raise ValueError("Expected a trusted regionscore-v1 checkpoint")
    if args.resume and checkpoint.get("config", {}).get("training_scope") != "ndl_finetune":
        raise ValueError("--resume requires a finetune.py checkpoint; use --checkpoint for initial CODH weights")
    config = configure(args, checkpoint)
    settings, data = config["train"], config["data"]
    cv2.setNumThreads(0)
    records = read_reviewed(config["images"], config["labels"], config["selection"])
    val_records = (read_reviewed(config["val_images"], config["val_labels"], config["val_selection"])
                   if config["val_images"] else [])
    check_holdout(records, val_records)
    ndl = ReviewedLineDataset(records, data, config["valid_masks"])
    validation = ReviewedLineDataset(val_records, data, config["val_valid_masks"], augment=False) if val_records else None
    replay, replay_hash = None, None
    if config["codh_dataset"] and config["replay_ratio"]:
        replay_records = read_all(config["codh_dataset"])
        replay_data = dict(data, sampling="sequential-tiles-v1")
        replay = CharacterDataset(replay_records, replay_data)
        replay_hash = replay_fingerprint(replay_records, replay)
    sampler = ReplaySampler(len(ndl), len(replay) if replay else 0, config["replay_ratio"], config["seed"])
    fingerprints = {"ndl": ndl.fingerprint, "validation": validation.fingerprint if validation else None,
                    "codh": replay_hash}
    config["dataset_fingerprints"] = fingerprints
    config["training_images"], config["training_tiles"] = len(records), len(ndl)
    config["steps_per_epoch"] = math.ceil(len(sampler)/settings["batch_size"])
    report = {"train_images": len(records), "train_characters": sum(r["characters"] for r in ndl.manifest),
              "ndl_tiles": len(ndl), "replay_tiles_per_epoch": sampler.extra,
              "val_images": len(val_records), "val_tiles": len(validation) if validation else 0,
              "steps_per_epoch": config["steps_per_epoch"], "fingerprints": fingerprints,
              "review_contract": "Provided YOLO labels cover every character in each selected line, except valid-mask=0 areas"}
    if args.resume:
        old = checkpoint["config"]
        for key in ("data", "seed", "images", "labels", "selection", "valid_masks", "val_images", "val_labels",
                    "val_selection", "val_valid_masks", "codh_dataset", "replay_ratio", "dataset_fingerprints", "output", "predict"):
            if old.get(key) != config.get(key):
                raise ValueError(f"Resume configuration or data changed: {key}")
        mutable = {"max_steps", "max_epochs", "checkpoint_every", "validate_every", "log_every"}
        if {k:v for k,v in old["train"].items() if k not in mutable} != {k:v for k,v in settings.items() if k not in mutable}:
            raise ValueError("Resume optimizer/batch/worker settings changed; use --checkpoint for a new fine-tuning run")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        print("Dry run complete; no files or weights written.", flush=True)
        return
    output = Path(config["output"])
    if not args.resume and output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is nonempty: {output}; choose a new --output or use --resume")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu")
    seed = config["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
    model = RegionNet(pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    amp = bool(settings["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = RegionLoss(settings["negative_ratio"], settings["empty_negative_pixels"])
    step, epoch, next_batch = 0, 0, 0
    best_val, last_val_step = None, -1
    initialization = {"checkpoint": str(source_path), "source_step": checkpoint.get("step"),
                      "optimizer_reset": not bool(args.resume)}
    if args.resume:
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        step, epoch, next_batch = checkpoint["step"], checkpoint["epoch"], checkpoint["next_batch"]
        best_val, last_val_step = checkpoint.get("best_val_loss"), checkpoint.get("last_val_step", -1)
        initialization = checkpoint["initialization"]
    del checkpoint
    output.mkdir(parents=True, exist_ok=True)
    (output/"config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2)+"\n")
    (output/"dataset_manifest.json").write_text(json.dumps(dict(report, train=ndl.manifest,
        validation=validation.manifest if validation else []), ensure_ascii=False, indent=2)+"\n")
    generator = torch.Generator()
    loader_options = dict(batch_size=settings["batch_size"], num_workers=settings["workers"],
                          collate_fn=collate_tiles, worker_init_fn=seed_worker,
                          pin_memory=device.type == "cuda", persistent_workers=False)
    train_loader = DataLoader(ConcatDataset([ndl, replay]) if replay else ndl,
                              sampler=sampler, generator=generator, **loader_options)
    val_loader = (DataLoader(validation, shuffle=False, generator=torch.Generator().manual_seed(seed),
                             **loader_options) if validation else None)

    def finished():
        return ((settings["max_steps"] is not None and step >= settings["max_steps"])
                or (settings["max_epochs"] is not None and epoch >= settings["max_epochs"]))

    def save(filename="last.pt"):
        atomic_checkpoint(output/filename, {
            "format": "regionscore-v1", "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "config": config, "step": step, "epoch": epoch,
            "next_batch": next_batch, "best_val_loss": best_val, "last_val_step": last_val_step,
            "initialization": initialization,
        })

    print(f"Fine-tuning on {device}; step={step}; lr={settings['learning_rate']}; "
          f"freeze_bn={settings['freeze_bn']}; initialization={initialization}", flush=True)
    if not val_loader:
        print("No held-out validation labels: saving last.pt only; no best-validation claim.", flush=True)
    metrics_path = output/"metrics.csv"
    new_metrics = not metrics_path.exists()
    recent, recent_count, started = 0.0, 0, time.monotonic()
    consecutive_amp_overflows = 0
    with metrics_path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new_metrics:
            writer.writerow(["step", "epoch", "event", "learning_rate", "train_loss", "val_loss", "seconds"])

        def log(event, lr, train_loss="", val_loss=""):
            writer.writerow([step, epoch, event, lr, train_loss, val_loss, time.monotonic()-started])
            handle.flush()

        def validate():
            nonlocal best_val, last_val_step
            loss = evaluate(model, val_loader, criterion, device, amp)
            last_val_step = step
            log("validation", optimizer.param_groups[0]["lr"], val_loss=loss)
            if best_val is None or loss < best_val:
                best_val = loss
                save("best.pt")
            print(f"step={step} val_loss={loss:.6f} best_val_loss={best_val:.6f}", flush=True)
            set_train_mode(model, settings["freeze_bn"])

        while not finished():
            sampler.epoch = epoch
            generator.manual_seed(seed+epoch)
            random.seed(seed+epoch); np.random.seed((seed+epoch) % 2**32); torch.manual_seed(seed+epoch)
            skip_batches, epoch_start = next_batch, step
            epoch_amp_overflows = 0
            set_train_mode(model, settings["freeze_bn"])
            for batch_index, batch in enumerate(train_loader):
                if batch_index < skip_batches:
                    continue
                images, target, mask = [item.to(device, non_blocking=True) for item in batch]
                next_batch = batch_index+1
                lr = settings["learning_rate"]*settings["lr_gamma"]**(step//settings["lr_decay_steps"])
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    loss = criterion(model(images), target, mask)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=not amp)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer); scaler.update()
                if amp and scaler.get_scale() < previous_scale:
                    epoch_amp_overflows += 1
                    consecutive_amp_overflows += 1
                    if consecutive_amp_overflows >= 32:
                        raise RuntimeError("32 consecutive AMP overflows; inspect gradients or retry with --no-amp")
                    continue
                consecutive_amp_overflows = 0
                step += 1
                recent += loss.item(); recent_count += 1
                if step % settings["log_every"] == 0 or finished():
                    mean = recent/recent_count
                    print(f"step={step} epoch={epoch} lr={lr:.3g} loss={mean:.6f}", flush=True)
                    log("train", lr, train_loss=mean)
                    recent, recent_count = 0.0, 0
                if val_loader and step % settings["validate_every"] == 0:
                    validate()
                if step % settings["checkpoint_every"] == 0:
                    save()
                if finished():
                    break
            if step == epoch_start and skip_batches == 0 and epoch_amp_overflows:
                print(f"AMP calibration skipped epoch={epoch}; retrying with scale={scaler.get_scale():.1f}", flush=True)
            epoch, next_batch = finish_epoch(epoch, next_batch, len(train_loader),
                                             step-epoch_start, skip_batches, epoch_amp_overflows)
        if recent_count:
            log("train", optimizer.param_groups[0]["lr"], train_loss=recent/recent_count)
        if val_loader and last_val_step != step:
            validate()
        save()
    print(f"Finished: {output/'last.pt'}", flush=True)


if __name__ == "__main__":
    main()
