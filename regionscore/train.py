import argparse
import csv
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import CharacterDataset, read_all, seed_worker
from loss import RegionLoss
from model import RegionNet


DEFAULT_CONFIG = {
    "dataset": "../detection/dataset",
    "output": "runs/resnet50_codh_tiles",
    "training_scope": "all_codh",
    "seed": 123,
    "model": {"pretrained": True},
    "data": {
        "target_geometry": "quadrilateral-v1",
        "input_size": 1280,
        "sampling": "sequential-tiles-v1",
        "tile_overlap": 256,
        "color_jitter": 0.15,
        "gaussian_sigma": 0.25,
        "box_expansion": 0.0,
    },
    "train": {
        # Local RTX PRO 6000 Blackwell (96 GB): 1280px crops with CUDA AMP.
        "batch_size": 32,
        "workers": 8,
        # Stop after 50,000 successful optimizer updates, without an epoch limit.
        "max_epochs": None,
        "max_steps": 50000,
        "learning_rate": 0.0002,
        "weight_decay": 0.0005,
        "lr_decay_epochs": 6,  # Fallback only when lr_decay_steps is None.
        "lr_decay_steps": 10000,
        "lr_gamma": 0.5,
        "negative_ratio": 3.0,
        "empty_negative_pixels": 500,
        "amp": True,
        "gradient_clip": 5.0,
        "checkpoint_every_epochs": 1,
        "checkpoint_every": None,
        "log_every": 10,
    },
    "predict": {
        "line_short_side": 96,
        "tile_size": 1280,
        "tile_overlap": 128,
        "tile_batch_size": 4,
        "max_scaled_pixels": 20000000,
        "peak_threshold": 0.20,
        "minimum_mean_peak": 0.40,
        "minimum_gap_ratio": 0.15,
        "maximum_gap_ratio": 3.0,
        "spacing_weight": 0.15,
        "overlap_fraction": 0.08,
        "minimum_line_short_side": 3,
        "minimum_pitch_width_ratio": 0.15,
        "maximum_pitch_width_ratio": 4.0,
        "maximum_characters": 200,
        "reject_text_symbols": "[]［］〓□※�",
    },
}


def merge_config(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge_config(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def atomic_checkpoint(path, payload):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def dataset_fingerprint(records):
    digest = hashlib.sha256()
    for image, label in records:
        digest.update(image.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(label.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description="Train region scores on every CODH image/label pair.")
    parser.add_argument("--config", type=Path, help="Optional JSON overrides; defaults are built in")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--input-size", type=int, help="Square crop side, a multiple of 32; default 1280")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--max-steps", type=int, help="Total optimizer update limit; default 50000 for a new run; disables the epoch limit unless --epochs is also set")
    parser.add_argument("--epochs", type=int, help="Optional total epoch limit; used instead of the step limit unless --max-steps is also set")
    parser.add_argument("--save-every", type=int, help="Checkpoint interval in optimizer updates")
    parser.add_argument("--resume", type=Path, help="Trusted full-CODH checkpoint produced by this train.py")
    parser.add_argument("--no-pretrained", action="store_true", help="Offline/random encoder initialization")
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("format") != "regionscore-v1":
            raise ValueError("Unsupported checkpoint")
        if checkpoint["config"].get("training_scope") != "all_codh":
            raise ValueError("Fold checkpoints cannot resume full-CODH training; start a new run")
        if checkpoint["config"]["data"].get("sampling") != "sequential-tiles-v1":
            raise ValueError("Random-crop checkpoints cannot resume sequential tiles; start a new run")
    if args.config:
        config_base = args.config.resolve().parent
        config = merge_config(deepcopy(DEFAULT_CONFIG), json.loads(args.config.read_text()))
    elif checkpoint:
        config_base = Path(__file__).resolve().parent
        config = deepcopy(checkpoint["config"])
    else:
        config_base = Path(__file__).resolve().parent
        config = deepcopy(DEFAULT_CONFIG)
    settings = config["train"]
    if config.get("training_scope") != "all_codh" or "fold" in settings:
        raise ValueError("Only full-CODH training is supported; remove old fold configuration")
    for name in ("batch_size", "workers", "max_steps"):
        value = getattr(args, name)
        if value is not None:
            settings[name] = value
    if args.epochs is not None:
        settings["max_epochs"] = args.epochs
        if args.max_steps is None:
            settings["max_steps"] = None
    elif args.max_steps is not None:
        settings["max_epochs"] = None
    if args.save_every is not None:
        settings["checkpoint_every"] = args.save_every
    if args.input_size is not None:
        config["data"]["input_size"] = args.input_size
    if args.no_pretrained:
        config["model"]["pretrained"] = False
    dataset_root = (args.dataset.resolve() if args.dataset else
                    (config_base / config["dataset"]).resolve())
    output = (args.output.resolve() if args.output else
              (config_base / config["output"]).resolve())
    config["dataset"], config["output"] = str(dataset_root), str(output)
    if settings["batch_size"] < 1 or settings["workers"] < 0:
        raise ValueError("Invalid batch size or worker count")
    max_epochs = settings.get("max_epochs")
    if max_epochs is not None and max_epochs < 1:
        raise ValueError("max_epochs must be >= 1")
    if settings["max_steps"] is not None and settings["max_steps"] < 1:
        raise ValueError("max_steps must be >= 1")
    if settings["max_steps"] is None and max_epochs is None:
        raise ValueError("Set max_steps or max_epochs")
    if settings["log_every"] < 1:
        raise ValueError("log_every must be >= 1")
    for name in ("checkpoint_every", "lr_decay_steps"):
        if settings[name] is not None and settings[name] < 1:
            raise ValueError(f"{name} must be >= 1")
    if not 0 < settings["lr_gamma"] <= 1 or settings["learning_rate"] <= 0:
        raise ValueError("Invalid learning rate settings")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu")
    cv2.setNumThreads(0)
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True

    records = read_all(dataset_root)
    fingerprint = dataset_fingerprint(records)
    config["dataset_fingerprint"] = fingerprint
    config["training_images"] = len(records)
    if checkpoint:
        old = checkpoint["config"]
        if old["data"] != config["data"] or old.get("dataset_fingerprint") != fingerprint:
            raise ValueError("Resume requires the same crop/target settings and full dataset annotations")
        if old["seed"] != seed:
            raise ValueError("Resume seed changed")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}; choose --output or use --resume")

    train_set = CharacterDataset(records, config["data"])
    generator = torch.Generator()
    train_loader = DataLoader(
        train_set, batch_size=settings["batch_size"], shuffle=False,
        generator=generator, drop_last=False,
        num_workers=settings["workers"], pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker, persistent_workers=False,
    )
    config["training_tiles"] = len(train_set)
    config["tile_fingerprint"] = train_set.plan_fingerprint
    config["coverage"] = train_set.coverage
    config["steps_per_epoch"] = len(train_loader)
    for step_key, epoch_key in (("lr_decay_steps", "lr_decay_epochs"),
                                ("checkpoint_every", "checkpoint_every_epochs")):
        if settings[step_key] is None:
            interval = settings[epoch_key]
            if not math.isfinite(interval) or interval <= 0:
                raise ValueError(f"{epoch_key} must be positive")
            settings[step_key] = max(1, math.ceil(interval * len(train_loader)))
    if checkpoint:
        old = checkpoint["config"]
        if old.get("tile_fingerprint") != train_set.plan_fingerprint:
            raise ValueError("Resume tile plan or image dimensions changed")
        for key in ("batch_size", "workers", "learning_rate", "weight_decay",
                    "lr_decay_steps", "lr_gamma", "negative_ratio", "empty_negative_pixels"):
            if old["train"][key] != settings[key]:
                raise ValueError(f"Resume setting changed: {key}")
    if settings["max_steps"] is None:
        settings["max_steps"] = len(train_loader) * max_epochs
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    model = RegionNet(pretrained=config["model"]["pretrained"] and checkpoint is None).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    amp = bool(settings["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = RegionLoss(settings["negative_ratio"], settings["empty_negative_pixels"])
    step, epoch, next_batch = 0, 0, 0
    if checkpoint:
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint["scaler"]:
            scaler.load_state_dict(checkpoint["scaler"])
        step, epoch = checkpoint["step"], checkpoint["epoch"]
        next_batch = checkpoint["next_batch"]
        del checkpoint
    print(f"device={device} scope=all_codh train_pages={len(records)} "
          f"train_tiles={len(train_set)} "
          f"input={train_set.size}x{train_set.size} batch={settings['batch_size']} "
          f"parameters={sum(p.numel() for p in model.parameters()):,} step={step} "
          f"max_steps={settings['max_steps']} max_epochs={max_epochs}", flush=True)
    print(f"Coverage: {train_set.coverage}; sampling=sequential-tiles-v1", flush=True)
    print("No held-out validation set; saving last.pt without a best-validation claim.", flush=True)

    def save():
        atomic_checkpoint(output / "last.pt", {
            "format": "regionscore-v1", "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "config": config, "step": step, "epoch": epoch, "next_batch": next_batch,
        })

    metrics_path = output / "metrics.csv"
    new_metrics = not metrics_path.exists()
    model.train()
    recent, recent_count, start = 0.0, 0, time.monotonic()
    with metrics_path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new_metrics:
            writer.writerow(["step", "epoch", "learning_rate", "train_loss"])
        while (step < settings["max_steps"]
               and (max_epochs is None or epoch < max_epochs)):
            epoch_start_step = step
            generator.manual_seed(seed + epoch)
            random.seed(seed + epoch)
            np.random.seed((seed + epoch) % (2 ** 32))
            torch.manual_seed(seed + epoch)
            skip_batches = next_batch
            for batch_index, batch in enumerate(train_loader):
                if batch_index < skip_batches:
                    continue
                images, target, mask = [x.to(device, non_blocking=True) for x in batch]
                next_batch = batch_index + 1
                if not (mask > 0.5).any():
                    continue
                lr = settings["learning_rate"] * settings["lr_gamma"] ** (
                    step // settings["lr_decay_steps"])
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    prediction = model(images)
                    loss = criterion(prediction, target, mask)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"],
                                               error_if_nonfinite=not amp)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if amp and scaler.get_scale() < previous_scale:
                    continue
                step += 1
                recent += loss.item()
                recent_count += 1
                if step % settings["log_every"] == 0 or step == settings["max_steps"]:
                    mean_loss = recent / recent_count
                    print(f"step={step} epoch={epoch} lr={lr:.3g} loss={mean_loss:.6f} "
                          f"seconds={time.monotonic() - start:.1f}", flush=True)
                    writer.writerow([step, epoch, lr, mean_loss])
                    handle.flush()
                    recent, recent_count = 0.0, 0
                if step % settings["checkpoint_every"] == 0 or step == settings["max_steps"]:
                    save()
                    print(f"Saved last.pt at step {step}", flush=True)
                if step >= settings["max_steps"]:
                    break
            else:
                if step == epoch_start_step and skip_batches == 0:
                    raise RuntimeError("No optimizer updates in an epoch: check valid masks and AMP overflow")
                epoch += 1
                next_batch = 0
                continue
            break
        if recent_count:
            mean_loss = recent / recent_count
            print(f"step={step} epoch={epoch} lr={lr:.3g} loss={mean_loss:.6f} "
                  f"seconds={time.monotonic() - start:.1f}", flush=True)
            writer.writerow([step, epoch, lr, mean_loss])
            handle.flush()
    # Epoch limits can finish below max_steps when invalid/overflow batches were skipped.
    if step < settings["max_steps"]:
        save()
        print(f"Saved last.pt at epoch limit {epoch}, step {step}", flush=True)
    print(f"Finished: {output / 'last.pt'}", flush=True)


if __name__ == "__main__":
    main()
