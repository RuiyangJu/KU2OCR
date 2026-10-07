"""Evaluate train_ce.py checkpoints on OOD images and save complexity/accuracy metrics."""
import argparse
import csv
import math
import os
import statistics
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from prepare_ood_dataset import BASE_DIR, mapping_sha256, prepare_dataset, write_json
from train_ce import KuzushijiDataset, accuracy_topk, build_model, build_transforms


FLOPS_CONVENTION = (
    "torch.utils.flop_counter.FlopCounterMode; batch=1; FP32 forward; "
    "multiply-add=2 FLOPs; registered operators only (primarily convolution/matmul); "
    "bias, normalization, activation, pooling and other unregistered ops excluded"
)


class OODDataset(KuzushijiDataset):
    """Reuse the training image reader; retain every sample, including label -1."""

    def __init__(self, csv_path, dataset_root, transform, classes):
        self.dataset_root = Path(dataset_root)
        self.transform = transform
        self.samples = []
        with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not {"image_path", "unicode", "class_id"}.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing image_path/unicode/class_id columns: {csv_path}")
            for row in reader:
                relative = row["image_path"]
                path = Path(relative)
                if not relative or path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid relative image path: {relative}")
                label = int(row["class_id"])
                if (not row["unicode"] or label < -1 or label >= len(classes)
                        or classes.get(row["unicode"], -1) != label):
                    raise ValueError(f"Unicode/class_id disagrees with checkpoint mapping: {row}")
                self.samples.append((relative, label))
        if not self.samples:
            raise ValueError(f"Empty test dataset: {csv_path}")


def load_checkpoint(path):
    # train_ce.py saves tensors and primitive metadata; no model pickle is required.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {"model_name", "num_classes", "classes", "args", "model_state_dict", "fold"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError(f"Expected a train_ce.py checkpoint: {path}")
    classes = checkpoint["classes"]
    if (not isinstance(classes, dict) or not classes
            or any(type(value) is not int for value in classes.values())
            or sorted(classes.values()) != list(range(len(classes)))
            or len(classes) != checkpoint["num_classes"]):
        raise ValueError(f"Invalid checkpoint class mapping: {path}")
    if checkpoint["args"].get("image_size", 0) <= 0:
        raise ValueError(f"Missing/invalid checkpoint image_size: {path}")
    return checkpoint


@torch.inference_mode()
def model_complexity(model, image_size):
    from torch.utils.flop_counter import FlopCounterMode

    model.eval()
    params = sum(parameter.numel() for parameter in model.parameters())
    with FlopCounterMode(display=False) as counter:
        model(torch.zeros(1, 3, image_size, image_size))
    flops = int(counter.get_total_flops())
    if flops <= 0:
        raise RuntimeError("FLOPs profiler did not count any operations")
    return {
        "params": params,
        "params_m": params / 1e6,
        "flops": flops,
        "gflops": flops / 1e9,
        "macs": flops // 2,
        "flops_input_shape": [1, 3, image_size, image_size],
        "flops_convention": FLOPS_CONVENTION,
        "flops_by_operator": {str(op): int(count)
                              for op, count in counter.flop_counts["Global"].items()},
    }


@torch.inference_mode()
def evaluate(model, loader, device, amp=False, max_batches=None, show_progress=True):
    model.eval()
    batches = len(loader) if max_batches is None else min(max_batches, len(loader))
    total = top1 = top5 = 0
    start = time.perf_counter()
    with tqdm(islice(loader, batches), total=batches, desc="OOD test", unit="batch",
              mininterval=1, dynamic_ncols=True, disable=not show_progress) as progress:
        for images, labels in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(images)
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite predictions; retry without --amp")
            # Predictions have IDs >= 0, so an unmapped label (-1) always counts as wrong.
            n1, n5 = accuracy_topk(logits, labels)
            top1 += int(n1)
            top5 += int(n5)
            total += labels.size(0)
            progress.set_postfix_str(f"top-1={100 * top1 / total:.2f}%", refresh=False)
    if not total:
        raise ValueError("No test samples evaluated")
    return {
        "evaluated_samples": total,
        "correct_top1": top1,
        "correct_top5": top5,
        "top1": 100.0 * top1 / total,
        "top5": 100.0 * top5 / total,
        "elapsed_seconds": time.perf_counter() - start,
    }


def save_results(output_dir, results):
    fields = ["model", "fold", "checkpoint", "checkpoint_epoch", "image_size", "params",
              "params_m", "flops", "gflops", "total_samples",
              "evaluated_samples", "top1", "top5", "smoke_test",
              "device", "precision", "elapsed_seconds"]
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
        "aggregation": "unweighted mean and population std across checkpoints, not an ensemble",
        "accuracy_unit": "percent",
        "evaluation_protocol": "all_samples",
        "top1_top5_population": "all OOD samples; unmapped labels (-1) count as incorrect",
        "flops_convention": FLOPS_CONVENTION,
        "smoke_test": any(row["smoke_test"] for row in results),
        "results": results,
    }
    for name in ("top1", "top5", "params_m", "gflops"):
        values = [row[name] for row in results if row[name] is not None]
        if values:
            summary[name + "_mean"] = statistics.mean(values)
            summary[name + "_std"] = statistics.pstdev(values)
    write_json(output_dir / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset_root", type=Path, default=BASE_DIR / "dataset_ood")
    parser.add_argument("--checkpoint", type=Path, nargs="+",
                        help="One or more best.pth files; otherwise discover the selected model/folds.")
    parser.add_argument("--checkpoint_root", type=Path, default=BASE_DIR / "outputs/ce_fivefold")
    parser.add_argument("--model", choices=["efficientnet_b0", "mobilenet_v3_large", "resnet18"],
                        default="efficientnet_b0", help="Used only for checkpoint discovery.")
    parser.add_argument("--folds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--cpu_threads", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--amp", action="store_true", help="Use FP16 autocast on CUDA (FP32 by default).")
    parser.add_argument("--max_batches", type=int, help="Smoke test only; saves to a separate default directory.")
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
    checkpoints = args.checkpoint or [args.checkpoint_root / f"{args.model}_fold{fold}_ce/best.pth"
                                      for fold in args.folds]
    if len({path.resolve() for path in checkpoints}) != len(checkpoints):
        parser.error("Duplicate checkpoints/folds")
    for path in checkpoints:
        if not path.is_file():
            raise FileNotFoundError(path)
    first = load_checkpoint(checkpoints[0])
    classes = first["classes"]
    report = prepare_dataset(args.dataset_root, classes, args.verify_images)
    output_dir = args.output_dir or (BASE_DIR / "outputs/ood_test" / args.model
                                    / ("smoke" if args.max_batches is not None else "full"))
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}; test samples: {report['total_samples']:,}", flush=True)
    if args.max_batches is not None:
        print("SMOKE TEST: limited batches; these are not full-dataset accuracies.", flush=True)
    results = []
    for index, path in enumerate(checkpoints):
        checkpoint = first if index == 0 else load_checkpoint(path)
        if checkpoint["classes"] != classes:
            raise ValueError(f"Checkpoints must share the same class mapping: {path}")
        config = checkpoint["args"]
        image_size = config["image_size"]
        model_name = checkpoint["model_name"]
        model = build_model(model_name, len(classes), pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        complexity = model_complexity(model, image_size)
        # Images are raw even when the training run used packed RGB shards.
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
        complete = metrics["evaluated_samples"] == report["total_samples"]
        row = {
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
            "complete_dataset": complete,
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
        write_json(output_dir / f"{model_name}_fold{checkpoint['fold']}.json", row)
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
