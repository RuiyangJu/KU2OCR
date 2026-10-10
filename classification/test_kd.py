"""Evaluate KD, DIST or SKD student checkpoints on OOD images.

From classification/:
    python test_kd.py --method kd --model efficientnet_b0 --device cuda
    python test_kd.py --method dist --folds 0 1 --device cuda
    python test_kd.py --checkpoint outputs/kd_fivefold/efficientnet_b0_fold0_skd/best.pth

Uses the same all-sample OOD protocol as test_ce.py. Only the student is loaded;
the teacher and distillation loss libraries are not needed for inference.
"""

import argparse
import csv
import math
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from prepare_ood_dataset import BASE_DIR, mapping_sha256, prepare_dataset, write_json
from test_ce import (FLOPS_CONVENTION, OODDataset, evaluate,
                     load_checkpoint as load_student_checkpoint, model_complexity)
from train_ce import build_model, build_transforms


METHODS = ("kd", "dist", "skd")


def load_checkpoint(path, expected_method=None):
    """Validate student/class metadata and identify the training loss method."""
    checkpoint = load_student_checkpoint(path)
    metadata = checkpoint.get("kd")
    if not isinstance(metadata, dict) or metadata.get("method") not in METHODS:
        raise ValueError(f"Expected a train_kd.py KD/DIST/SKD student checkpoint: {path}")
    method = metadata["method"]
    configured_method = checkpoint["args"].get("method")
    if configured_method is not None and configured_method != method:
        raise ValueError(f"Checkpoint args.method disagrees with kd.method: {path}")
    if expected_method is not None and method != expected_method:
        raise ValueError(f"Expected {expected_method.upper()}, found {method.upper()}: {path}")
    return checkpoint


def save_results(output_dir, results):
    """Keep the method in CSV rows and aggregate folds of each student model."""
    fields = ["method", "skd_mode", "model", "fold", "checkpoint", "checkpoint_epoch",
              "image_size", "params", "params_m", "flops", "gflops", "total_samples",
              "evaluated_samples", "top1", "top5", "smoke_test", "device", "precision",
              "elapsed_seconds"]
    csv_path = output_dir / "results.csv"
    temporary = csv_path.with_name(csv_path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        os.replace(temporary, csv_path)
    finally:
        temporary.unlink(missing_ok=True)
    summary = {
        "num_checkpoints": len(results),
        "method": results[0]["method"],
        "aggregation": "unweighted mean and population std across folds, not an ensemble",
        "accuracy_unit": "percent",
        "evaluation_protocol": "all_samples",
        "top1_top5_population": "all OOD samples; unmapped labels (-1) count as incorrect",
        "flops_convention": FLOPS_CONVENTION,
        "smoke_test": any(row["smoke_test"] for row in results),
        "results": results,
    }
    for name in ("top1", "top5", "params_m", "gflops"):
        values = [row[name] for row in results]
        summary[name + "_mean"] = statistics.mean(values)
        summary[name + "_std"] = statistics.pstdev(values)
    write_json(output_dir / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset_root", type=Path, default=BASE_DIR / "dataset_ood")
    parser.add_argument("--checkpoint", type=Path, nargs="+",
                        help="Explicit best.pth files for one model/method; infer method when omitted.")
    parser.add_argument("--checkpoint_root", type=Path, default=BASE_DIR / "outputs/kd_fivefold")
    parser.add_argument("--method", type=str.lower, choices=METHODS,
                        help="KD/DIST/SKD; defaults to kd for discovery, or checkpoint metadata.")
    parser.add_argument("--model", choices=["efficientnet_b0", "mobilenet_v3_large", "resnet18"],
                        default="efficientnet_b0", help="Used only for checkpoint discovery.")
    parser.add_argument("--folds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--cpu_threads", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--amp", action="store_true", help="Use FP16 autocast on CUDA; FP32 by default.")
    parser.add_argument("--max_batches", type=int, help="Smoke test only; separate default output directory.")
    parser.add_argument("--no_progress", action="store_true")
    parser.add_argument("--verify_images", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.cpu_threads <= 0 or args.num_workers < 0:
        parser.error("batch_size/cpu_threads must be positive and num_workers nonnegative")
    if args.max_batches is not None and args.max_batches <= 0:
        parser.error("--max_batches must be positive")
    torch.set_num_threads(args.cpu_threads)
    cuda_available = args.device != "cpu" and torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        parser.error("CUDA requested but unavailable")
    device = torch.device("cuda" if cuda_available else "cpu")
    if args.amp and device.type != "cuda":
        parser.error("--amp requires CUDA")

    selected_method = args.method or (None if args.checkpoint else "kd")
    checkpoints = args.checkpoint or [
        args.checkpoint_root / f"{args.model}_fold{fold}_{selected_method}/best.pth"
        for fold in args.folds
    ]
    if len({path.resolve() for path in checkpoints}) != len(checkpoints):
        parser.error("Duplicate checkpoints/folds")
    for path in checkpoints:
        if not path.is_file():
            raise FileNotFoundError(path)
    first = load_checkpoint(checkpoints[0], selected_method)
    method = first["kd"]["method"]
    model_name = first["model_name"]
    classes = first["classes"]
    # Validate the whole selection before preparing data or writing test results.
    seen_folds = set()
    for index, path in enumerate(checkpoints):
        checkpoint = first if index == 0 else load_checkpoint(path, method)
        if checkpoint["model_name"] != model_name or checkpoint["classes"] != classes:
            raise ValueError(f"Checkpoints must share one student model and class mapping: {path}")
        if checkpoint["fold"] in seen_folds:
            raise ValueError(f"Duplicate checkpoint fold: {path}")
        seen_folds.add(checkpoint["fold"])
        if (checkpoint["args"]["image_size"] != first["args"]["image_size"]
                or checkpoint["args"].get("stretch", False) != first["args"].get("stretch", False)
                or (method == "skd" and checkpoint["kd"].get("skd_mode") != first["kd"].get("skd_mode"))):
            raise ValueError(f"Checkpoints must share preprocessing and SKD mode: {path}")
        del checkpoint

    report = prepare_dataset(args.dataset_root, classes, args.verify_images)
    output_dir = args.output_dir or (
        BASE_DIR / "outputs/ood_test" / model_name / method
        / ("smoke" if args.max_batches is not None else "full")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Method: {method.upper()}; student: {model_name}; device: {device}; "
          f"test samples: {report['total_samples']:,}", flush=True)
    if args.max_batches is not None:
        print("SMOKE TEST: limited batches; these are not full-dataset accuracies.", flush=True)
    results = []
    for index, path in enumerate(checkpoints):
        checkpoint = first if index == 0 else load_checkpoint(path, method)
        config = checkpoint["args"]
        image_size = config["image_size"]
        model = build_model(model_name, len(classes), pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        complexity = model_complexity(model, image_size)
        _, transform = build_transforms(image_size=image_size,
                                        square_pad=not config.get("stretch", False), preprocessed=False)
        dataset = OODDataset(args.dataset_root / "splits/test.csv", args.dataset_root,
                             transform=transform, classes=classes)
        if len(dataset) != report["total_samples"]:
            raise ValueError("Test CSV sample count disagrees with ood_report.json")
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=device.type == "cuda")
        model.to(device)
        print(f"{path.parent.name}: Params={complexity['params_m']:.6f} M; "
              f"FLOPs={complexity['gflops']:.6f} G at {image_size}x{image_size}", flush=True)
        metrics = evaluate(model, loader, device, args.amp, args.max_batches, not args.no_progress)
        row = {
            "method": method,
            "skd_mode": checkpoint["kd"].get("skd_mode") if method == "skd" else None,
            "model": model_name,
            "fold": checkpoint["fold"],
            "checkpoint": str(path.absolute()),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "checkpoint_valid_top1": checkpoint.get("valid_top1"),
            "image_size": image_size,
            "square_pad": not config.get("stretch", False),
            "dataset_root": str(args.dataset_root.absolute()),
            "classes_sha256": mapping_sha256(classes),
            "labels_sha256": report["labels_sha256"],
            "num_classes": len(classes),
            "total_samples": report["total_samples"],
            "evaluation_protocol": "all_samples",
            "smoke_test": args.max_batches is not None,
            "complete_dataset": metrics["evaluated_samples"] == report["total_samples"],
            "device": str(device),
            "precision": "fp16_autocast" if args.amp else "fp32",
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "torch_version": str(torch.__version__),
            "tested_at_utc": datetime.now(timezone.utc).isoformat(),
            **complexity,
            **metrics,
        }
        if not all(math.isfinite(row[key]) for key in ("top1", "top5")):
            raise RuntimeError("Non-finite accuracy")
        write_json(output_dir / f"{model_name}_fold{checkpoint['fold']}_{method}.json", row)
        results.append(row)
        save_results(output_dir, results)
        print(f"Top-1={row['top1']:.4f}%; Top-5={row['top5']:.4f}%; "
              f"evaluated={row['evaluated_samples']:,}", flush=True)
        del loader, dataset, model, checkpoint
        if index == 0:
            del first
    print(f"Saved: {output_dir / 'results.csv'} and {output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
