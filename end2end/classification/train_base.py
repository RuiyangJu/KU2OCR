import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

from prepare_data import canonical_unicode, prepare_data, write_json


OUTPUT_DIR = Path(__file__).resolve().parent
CLASSIFICATION_DIR = OUTPUT_DIR.parents[1] / "classification"
MODEL = "resnet18"
METHOD = "kd"
LR_SCHEDULE_EPOCHS = 100  # Match the original train_kd.py experiments.
TEACHER_NUM_CLASSES = 2703


def check_vocabulary(args, classes, report):
    config = json.loads((args.teacher_dir / "config.json").read_text(encoding="utf-8"))
    teacher_classes = {canonical_unicode(label): index for index, label in enumerate(config["labels"])}
    if len(config["labels"]) != TEACHER_NUM_CLASSES or len(teacher_classes) != TEACHER_NUM_CLASSES:
        raise ValueError("The teacher must have 2703 unique Unicode classes.")
    missing = set(teacher_classes) - set(classes)
    if missing:
        raise ValueError(f"Characters in the teacher vocabulary are missing from the full training mapping: {sorted(missing)[:10]}")
    counts = json.loads((args.output_dir / "class_counts.json").read_text(encoding="utf-8"))
    shared = {label: {**counts[label], "teacher_class_id": teacher_classes[label]}
              for label in teacher_classes}
    extra = {label: counts[label] for label in classes if label not in teacher_classes}
    write_json(args.output_dir / "shared_classes.json", shared)
    write_json(args.output_dir / "extra_classes.json", extra)
    report.update(model_name=MODEL, method=METHOD, epochs=args.epochs,
                  lr_schedule_epochs=LR_SCHEDULE_EPOCHS,
                  shared_num_classes=len(shared), extra_num_classes=len(extra),
                  shared_samples=sum(item["id_samples"] + item["ood_samples"] for item in shared.values()),
                  extra_samples=sum(item["id_samples"] + item["ood_samples"] for item in extra.values()),
                  shared_loss="CE + KD", extra_loss="CE only")
    write_json(args.output_dir / "data_report.json", report)
    print(f"shared={len(shared):,} classes: CE + KD; extra={len(extra):,} classes: CE only", flush=True)
    return teacher_classes


class PairedImages:
    def __init__(self, student, teacher, transform):
        if len(student) != len(teacher):
            raise ValueError("Student and teacher caches have different sample counts.")
        self.student, self.teacher, self.transform = student, teacher, transform

    def __len__(self):
        return len(self.student)

    def __getitem__(self, index):
        image, label = self.student[index]
        teacher_image, teacher_label = self.teacher[index]
        if label != teacher_label:
            raise ValueError("Student and teacher cache labels do not match.")
        return self.transform((image, teacher_image)), label


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset_root", type=Path, default=CLASSIFICATION_DIR / "dataset_codh")
    parser.add_argument("--ood_root", type=Path, default=CLASSIFICATION_DIR / "dataset_hi")
    parser.add_argument("--output_dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=97)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--prefetch_factor", type=int, default=1)
    parser.add_argument("--cpu_threads", type=int, default=8)
    parser.add_argument("--shm_reserve_gb", type=float, default=4.0)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument("--stretch", action="store_true")
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--no_cudnn_benchmark", action="store_false", dest="cudnn_benchmark", default=True)
    parser.add_argument("--teacher_dir", type=Path, default=CLASSIFICATION_DIR / "models/Metom")
    parser.add_argument("--teacher_batch_size", type=int, default=128)
    parser.add_argument("--teacher_amp", action="store_true")
    parser.add_argument("--attn_implementation", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--ce_weight", type=float, default=1.0)
    parser.add_argument("--kd_weight", type=float, default=1.0)
    parser.add_argument("--data_backend", choices=["auto", "images", "packed"], default="auto",
                        help="auto/packed prepare ID and HI student/teacher caches before training; images bypasses caches")
    parser.add_argument("--packed_root", type=Path)
    parser.add_argument("--teacher_packed_root", type=Path)
    parser.add_argument("--ood_packed_root", type=Path)
    parser.add_argument("--ood_teacher_packed_root", type=Path)
    parser.add_argument("--cache_dir", "--cache-dir", type=Path, default=Path("/dev/shm/ku2_ocr_cache"),
                        help="Local staging and HI build directory; defaults to /dev/shm/ku2_ocr_cache")
    parser.add_argument("--no_local_cache", "--no-local-cache", action="store_true",
                        help="Use packed files in place without copying to local storage")
    parser.add_argument("--cache_workers", type=int, default=16, help="Workers used only to build missing caches")
    parser.add_argument("--cache_shard_size", type=int, default=65536)
    parser.add_argument("--cache_only", "--cache-only", action="store_true",
                        help="Prepare/stage caches and exit without loading models or starting training")
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--no_progress", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify_images", action="store_true", help="Check each image path; this may be slow on network storage")
    parser.add_argument("--max_train_batches", type=int, help="Limit batches for a smoke test; save output as smoke_model.pth")
    args = parser.parse_args(argv)
    for key in ("epochs", "batch_size", "prefetch_factor", "cpu_threads", "image_size", "teacher_batch_size",
                "cache_workers", "cache_shard_size"):
        if getattr(args, key) <= 0:
            parser.error(f"--{key} must be a positive integer.")
    if args.num_workers < 0 or args.log_interval < 0:
        parser.error("num_workers/log_interval must be nonnegative.")
    if args.max_train_batches is not None and args.max_train_batches <= 0:
        parser.error("--max_train_batches must be a positive integer.")
    for key in ("lr", "temperature"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f"--{key} must be a finite positive number.")
    for key in ("weight_decay", "ce_weight", "kd_weight", "shm_reserve_gb"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) < 0:
            parser.error(f"--{key} must be a finite nonnegative number.")
    if args.ce_weight <= 0:
        parser.error("--ce_weight must be greater than 0 so that new characters outside the teacher vocabulary can also be learned.")
    if args.teacher_amp and args.device == "cpu":
        parser.error("--teacher_amp requires CUDA.")
    if args.cache_only and args.data_backend == "images":
        parser.error("--cache_only requires --data_backend auto or packed.")
    for key in ("dataset_root", "ood_root", "output_dir", "teacher_dir"):
        setattr(args, key, getattr(args, key).resolve())
    return args


def export_inference_model(model, metadata, epoch, destination, image_size, square_pad):
    import torch

    classes = metadata["classes"]
    artifact = {
        "format_version": 1, "model_name": MODEL, "method": METHOD,
        "fold": None, "epoch": epoch, "num_classes": len(classes),
        "classes": classes, "index_to_unicode": sorted(classes, key=classes.__getitem__),
        "classes_sha256": metadata["classes_sha256"],
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "args": {"model": MODEL, "method": METHOD, "epochs": epoch,
                 "image_size": image_size, "stretch": not square_pad},
        "kd": {"method": METHOD, "temperature": metadata["args"]["temperature"],
               "ce_weight": metadata["args"]["ce_weight"], "kd_weight": metadata["args"]["kd_weight"],
               "teacher_num_classes": metadata["teacher_num_classes"]},
        "lr_schedule_epochs": metadata["lr_schedule_epochs"],
        "preprocessing": {"color_mode": "RGB", "image_size": image_size,
                          "square_pad": square_pad, "padding_fill": 255,
                          "resize_interpolation": "bilinear",
                          "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "training_samples": metadata["training_samples"],
        "validation_enabled": False, "smoke_test": metadata["smoke_test"],
        "shared_num_classes": metadata["shared_num_classes"],
        "extra_num_classes": metadata["extra_num_classes"],
        "shared_loss": "CE + KD", "extra_loss": "CE only",
    }
    destination = Path(destination)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        torch.save(artifact, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def train(args, classes, report, run_dir, expected_teacher_classes):
    os.environ["HF_MODULES_CACHE"] = str(args.output_dir / ".hf_modules")
    os.environ["HF_HOME"] = str(args.output_dir / ".hf_cache")
    sys.path.insert(0, str(CLASSIFICATION_DIR))
    import numpy as np
    import torch
    from torch.utils.data import ConcatDataset, DataLoader
    import train_kd as kd
    from train_ce import KuzushijiDataset, build_model, seed_worker
    from packed_training import prepare_packed_data, full_packed_pair

    args.model, args.method, args.num_classes = MODEL, METHOD, len(classes)
    torch.set_num_threads(args.cpu_threads)
    available = torch.cuda.is_available() if args.device != "cpu" else False
    if args.device == "cuda" and not available:
        raise RuntimeError("CUDA is unavailable; check the original training environment and drivers.")
    device = torch.device("cuda" if available else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = args.cudnn_benchmark

    weights_cache = args.output_dir / "torch_cache"
    checkpoints = weights_cache / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    if not args.no_pretrained:
        for source in (CLASSIFICATION_DIR / "torch_cache/checkpoints").glob(f"{MODEL}*.pth"):
            destination = checkpoints / source.name
            if not destination.exists():
                shutil.copy2(source, destination)
    torch.hub.set_dir(str(weights_cache))

    with torch.random.fork_rng(devices=[]):
        processor, teacher, teacher_path = kd.load_model(SimpleNamespace(
            model_dir=args.teacher_dir, repo_id="SakanaAI/Metom", revision="main",
            local_files_only=True, attn_implementation=args.attn_implementation,
        ))
    teacher_classes = kd.model_classes(teacher)
    if teacher_classes != expected_teacher_classes:
        raise ValueError("The loaded teacher output order does not match the verified 2703-class vocabulary.")
    shared_indices = kd.build_shared_indices(classes, teacher_classes)
    raw_views = kd.KDViews(args.image_size, not args.stretch, processor)
    teacher_size = int(processor.size["height"])
    use_packed = args.data_backend != "images"
    cache_metadata = {"data_backend_used": "images"}
    if use_packed:
        local, manifests, cache_metadata = prepare_packed_data(args, classes, report, processor)
        paired_views = kd.KDViews(args.image_size, not args.stretch, processor, preprocessed=True)
        id_dataset, ood_dataset = [
            full_packed_pair(local[f"{prefix}_student"], manifests[f"{prefix}_student"],
                             local[f"{prefix}_teacher"], manifests[f"{prefix}_teacher"],
                             paired_views, PairedImages) for prefix in ("ID", "HI")
        ]
        write_json(args.output_dir / "cache_report.json", cache_metadata)
    else:
        id_dataset = KuzushijiDataset(args.output_dir / "id_train_all.csv", args.dataset_root,
                                      transform=raw_views, classes=classes)
        ood_dataset = KuzushijiDataset(args.output_dir / "ood_train_all.csv", args.ood_root,
                                       transform=raw_views, classes=classes)
    dataset = ConcatDataset([id_dataset, ood_dataset])
    if len(dataset) != report["total_samples"]:
        raise ValueError("The total training sample count does not match the data validation report.")

    kd.check_loader_shm_space(kd.loader_shm_reserve_bytes(args, teacher_size))
    # Finish cache preparation before allocating models/optimizer on the GPU.
    teacher.requires_grad_(False).eval().to(device)
    kd_loss = kd.MaskedDistillationLoss(
        len(classes), shared_indices, args.temperature, method=METHOD,
    ).to(device)
    model = build_model(MODEL, len(classes), pretrained=not args.no_pretrained).to(device)
    loader_options = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                          pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
                          worker_init_fn=seed_worker)
    if args.num_workers:
        loader_options["prefetch_factor"] = args.prefetch_factor
    loader = DataLoader(dataset, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
                        collate_fn=kd.KDCollator(processor, shared_indices, args.kd_weight > 0), **loader_options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Stop after epoch 97 without compressing the original 100-epoch LR schedule.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=LR_SCHEDULE_EPOCHS)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    serialized_args = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    metadata = {
        "model_name": MODEL, "method": METHOD, "fold": None, "num_classes": len(classes),
        "classes": classes, "classes_sha256": report["classes_sha256"],
        "teacher_classes": teacher_classes, "teacher_num_classes": len(teacher_classes),
        "shared_indices": shared_indices.tolist(), "teacher_dir": str(teacher_path),
        "teacher_frozen": True, "args": serialized_args,
        **cache_metadata,
        "training_samples": len(dataset), "validation_enabled": False,
        "shared_num_classes": len(teacher_classes), "extra_num_classes": len(classes) - len(teacher_classes),
        "shared_loss": "CE + KD", "extra_loss": "CE only",
        "lr_schedule_epochs": LR_SCHEDULE_EPOCHS,
        "smoke_test": args.max_train_batches is not None,
        "loss_formula": "ce_weight * CE(all classes/samples) + kd_weight * T^2 * KL(teacher-covered rows/columns)",
        "kd": {"method": METHOD, "temperature": args.temperature,
               "ce_weight": args.ce_weight, "kd_weight": args.kd_weight,
               "teacher_num_classes": len(teacher_classes)},
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", {**metadata, "data_report": report})
    print(f"{MODEL} + {METHOD.upper()}; device={device}; epochs={args.epochs}; classes={len(classes):,}", flush=True)
    print(f"Cosine learning-rate schedule: T_max={LR_SCHEDULE_EPOCHS}; pretrained={not args.no_pretrained}", flush=True)
    print(f"Teacher classes={len(teacher_classes):,}; training images={len(dataset):,}; backend={metadata['data_backend_used']}", flush=True)
    fields = None
    for epoch in range(1, args.epochs + 1):
        metrics = kd.train_one_epoch(
            model, teacher, loader, kd_loss, optimizer, device, scaler,
            args.kd_weight, args.teacher_batch_size, teacher_amp=args.teacher_amp,
            max_batches=args.max_train_batches, log_interval=args.log_interval,
            show_progress=not args.no_progress, progress_desc=f"[{epoch:03d}/{args.epochs}] Train {METHOD.upper()}",
            ce_weight=args.ce_weight,
        )
        current_lr = optimizer.param_groups[0]["lr"]
        row = {"epoch": epoch, "lr": current_lr, **metrics}
        fields = fields or list(row)
        with (run_dir / "log.csv").open("w" if epoch == 1 else "a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row)
        scheduler.step()
        checkpoint = {**metadata, "epoch": epoch, "model_state_dict": model.state_dict(),
                      "optimizer_state_dict": optimizer.state_dict(),
                      "scheduler_state_dict": scheduler.state_dict(),
                      "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                      "train_metrics": metrics}
        temporary = run_dir / "last.pth.tmp"
        torch.save(checkpoint, temporary)
        os.replace(temporary, run_dir / "last.pth")
        print(f"[{epoch:03d}/{args.epochs}] Loss={metrics['train_loss']:.4f} "
              f"CE={metrics['train_ce_loss']:.4f} KD={metrics['train_kd_loss']:.4f} "
              f"Top1={metrics['train_top1']:.2f}% Top5={metrics['train_top5']:.2f}%", flush=True)

    filename = "smoke_model.pth" if args.max_train_batches is not None else "final_model.pth"
    export_inference_model(model, metadata, args.epochs, args.output_dir / filename,
                           args.image_size, not args.stretch)
    write_json(run_dir / "training_summary.json", {
        "epochs_completed": args.epochs, "model_name": MODEL, "method": METHOD,
        "lr_schedule_epochs": LR_SCHEDULE_EPOCHS,
        "num_classes": len(classes), "training_samples": len(dataset),
        "validation_enabled": False, "early_stopping_enabled": False,
        "smoke_test": args.max_train_batches is not None, "final_model": str(args.output_dir / filename),
    })
    print(f"Final weights: {args.output_dir / filename}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    suffix = "_smoke" if args.max_train_batches is not None else ""
    run_dir = args.output_dir / f"{MODEL}_{METHOD}_final_{args.epochs}epochs{suffix}"
    if not args.dry_run and not args.cache_only and (run_dir / "log.csv").exists():
        raise FileExistsError(f"Training logs already exist for this run; choose a different --output_dir: {run_dir}")
    classes, report = prepare_data(args.dataset_root, args.ood_root, args.output_dir, args.verify_images)
    teacher_classes = check_vocabulary(args, classes, report)
    if args.dry_run:
        print("Data/Unicode checks completed; training was not started.", flush=True)
        return
    if args.cache_only:
        sys.path.insert(0, str(CLASSIFICATION_DIR))
        from packed_training import prepare_packed_data
        config = json.loads((args.teacher_dir / "preprocessor_config.json").read_text())
        processor = SimpleNamespace(size=config["size"], resample=config["resample"])
        _, _, metadata = prepare_packed_data(args, classes, report, processor)
        write_json(args.output_dir / "cache_report.json", metadata)
        print(f"Caches ready: {args.output_dir / 'cache_report.json'}; training was not started.", flush=True)
        return
    train(args, classes, report, run_dir, teacher_classes)


if __name__ == "__main__":
    main()
