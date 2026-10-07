"""Evaluate METOM on all OOD images: Params, FLOPs, top-1 and top-5.

From classification/: python test_metom.py --device cuda --batch_size 128
Results: outputs/ood_test/metom/full/{results.csv,metom.json,summary.json}
"""
import argparse
import csv
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from prepare_ood_dataset import BASE_DIR, file_sha256, mapping_sha256, write_json
from test_ce import FLOPS_CONVENTION, evaluate


UNICODE_RE = re.compile(r"U\+([0-9A-Fa-f]{4,6})", re.IGNORECASE)
MODEL_FILES = ["config.json", "preprocessor_config.json", "configuration_metom.py",
               "modeling_metom.py", "model.safetensors"]


def canonical_unicode(label):
    """Compare literal characters and U+XXXX labels without merging distinct characters."""
    if not isinstance(label, str) or not label:
        raise ValueError(f"Invalid character label: {label!r}")
    if len(label) == 1:
        codepoint = ord(label)
    else:
        match = UNICODE_RE.fullmatch(label.strip())
        if not match:
            raise ValueError(f"Expected a single character or U+XXXX: {label!r}")
        codepoint = int(match[1], 16)
    if codepoint > 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
        raise ValueError(f"Invalid Unicode scalar: {label!r}")
    return f"U+{codepoint:04X}"


def model_classes(model):
    labels = getattr(model, "labels", None)
    if labels is None:
        labels = getattr(model.config, "labels", None)
    if not isinstance(labels, (list, tuple)) or len(labels) < 5:
        raise ValueError("METOM must expose at least five ordered character labels")
    classes = {canonical_unicode(label): index for index, label in enumerate(labels)}
    if len(classes) != len(labels):
        raise ValueError("Duplicate character labels in the METOM vocabulary")
    return classes


class MetomOODDataset(Dataset):
    """Read the original OOD labels; CE class_id values belong to a different model."""

    def __init__(self, labels_csv, dataset_root, classes):
        self.dataset_root = Path(dataset_root)
        self.samples = []
        seen = set()
        with Path(labels_csv).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or [])
            if "image_path" not in fields or not {"unicode", "char"} & fields:
                raise ValueError("Test CSV requires image_path and unicode or char columns")
            for line, row in enumerate(reader, start=2):
                relative = row["image_path"]
                path = Path(relative)
                if not relative or path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid relative image path at line {line}: {relative}")
                if relative in seen:
                    raise ValueError(f"Duplicate image path at line {line}: {relative}")
                seen.add(relative)
                unicode = canonical_unicode(row.get("unicode") or row.get("char"))
                if row.get("char") and canonical_unicode(row["char"]) != unicode:
                    raise ValueError(f"char/unicode mismatch at line {line}: {row}")
                # Every image stays in the denominator. Unmapped characters always count as wrong.
                self.samples.append((relative, classes.get(unicode, -1)))
        if not self.samples:
            raise ValueError(f"Empty OOD dataset: {labels_csv}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        relative, label = self.samples[index]
        with Image.open(self.dataset_root / relative) as image:
            image = image.convert("RGB")
        return image, label


class MetomCollator:
    """Use the official processor's resize, rescale and normalization for every batch."""

    def __init__(self, processor):
        self.processor = processor

    def __call__(self, samples):
        images, labels = zip(*samples)
        pixels = self.processor(images=list(images), return_tensors="pt")["pixel_values"]
        return pixels, torch.tensor(labels, dtype=torch.long)


def prepare_model_path(args):
    path = args.model_dir.expanduser().absolute()
    if all((path / name).is_file() for name in MODEL_FILES):
        print(f"Using local METOM model: {path}", flush=True)
        return path
    if args.local_files_only:
        raise FileNotFoundError(f"METOM model files missing in {path}; provide --model_dir or allow download")
    from huggingface_hub import snapshot_download

    print(f"Downloading {args.repo_id} ({args.revision}) to {path}", flush=True)
    snapshot_download(repo_id=args.repo_id, revision=args.revision, local_dir=str(path),
                      cache_dir=str(path.parent / ".hf_cache"), allow_patterns=MODEL_FILES)
    if not all((path / name).is_file() for name in MODEL_FILES):
        raise RuntimeError(f"Incomplete METOM download: {path}")
    return path


def load_model(args):
    # Keep dynamic model-code caches beside the local weights.
    os.environ.setdefault("HF_MODULES_CACHE", str(args.model_dir.expanduser().absolute().parent / ".hf_modules"))
    try:
        from transformers import AutoImageProcessor, AutoModel
    except ImportError as exc:
        hint = ("This setup was verified with huggingface-hub==1.33.0; install it with "
                "python -m pip install 'huggingface-hub==1.33.0'."
                if "huggingface-hub" in str(exc)
                else "Check dependencies with python -m pip check.")
        raise RuntimeError(f"Cannot import Transformers: {exc}. {hint}") from exc
    path = prepare_model_path(args)
    processor = AutoImageProcessor.from_pretrained(str(path), use_fast=False, local_files_only=True)
    model = AutoModel.from_pretrained(str(path), dtype=torch.float32,
                                      attn_implementation=args.attn_implementation,
                                      trust_remote_code=True, local_files_only=True)
    model.eval()
    return processor, model, path


@torch.inference_mode()
def model_complexity(model, pixels):
    from torch.utils.flop_counter import FlopCounterMode

    params = sum(parameter.numel() for parameter in model.parameters())
    # Eager attention exposes QK^T and attention*V matmuls. CPU fused SDPA kernels
    # are not all registered with FlopCounterMode and would undercount attention.
    previous_attention = model.config._attn_implementation
    try:
        model.config._attn_implementation = "eager"
        with FlopCounterMode(display=False) as counter:
            logits = model(pixel_values=pixels.cpu().float())
    finally:
        model.config._attn_implementation = previous_attention
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or logits.size(0) != 1:
        raise ValueError("Expected METOM forward to return [batch, classes] logits")
    if logits.size(1) != len(model_classes(model)):
        raise ValueError("METOM logits and label count disagree")
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite logits while profiling METOM")
    flops = int(counter.get_total_flops())
    if flops <= 0:
        raise RuntimeError("FLOPs profiler did not count any operations")
    return {
        "params": params,
        "params_m": params / 1e6,
        "flops": flops,
        "gflops": flops / 1e9,
        "macs": flops // 2,
        "flops_input_shape": list(pixels.shape),
        "flops_convention": FLOPS_CONVENTION + "; eager attention includes QK^T and attention*V matmuls",
        "flops_attn_implementation": "eager",
        "flops_by_operator": {str(op): int(count) for op, count in counter.flop_counts["Global"].items()},
    }


def save_results(output_dir, row):
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = ["model", "model_dir", "image_size", "num_classes", "params", "params_m",
              "flops", "gflops", "total_samples", "evaluated_samples", "top1", "top5",
              "smoke_test", "device", "precision", "elapsed_seconds"]
    csv_path = output_dir / "results.csv"
    temporary = csv_path.with_name(csv_path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerow(row)
        os.replace(temporary, csv_path)
    finally:
        temporary.unlink(missing_ok=True)
    write_json(output_dir / "metom.json", row)
    write_json(output_dir / "summary.json", {
        **row,
        "accuracy_unit": "percent",
        "top1_top5_population": "all OOD samples; characters absent from METOM labels count as incorrect",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset_root", "--root_dir", type=Path, default=BASE_DIR / "dataset_ood")
    parser.add_argument("--labels_csv", type=Path, help="Defaults to dataset_root/labels.csv; relative paths resolve there.")
    parser.add_argument("--model_dir", type=Path, default=BASE_DIR / "models/Metom")
    parser.add_argument("--repo_id", default="SakanaAI/Metom")
    parser.add_argument("--revision", default="main", help="Revision for downloading missing model files.")
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--output_dir", "--out_dir", type=Path)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--cpu_threads", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--attn_implementation", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--amp", action="store_true", help="Use FP16 autocast on CUDA; FP32 by default.")
    parser.add_argument("--max_batches", type=int, help="Smoke test only; uses a separate default output directory.")
    parser.add_argument("--no_progress", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.cpu_threads <= 0 or args.num_workers < 0:
        parser.error("batch_size/cpu_threads must be positive and num_workers nonnegative")
    if args.max_batches is not None and args.max_batches <= 0:
        parser.error("--max_batches must be positive")
    labels_csv = args.labels_csv or Path("labels.csv")
    if not labels_csv.is_absolute():
        labels_csv = args.dataset_root / labels_csv
    if not labels_csv.is_file():
        raise FileNotFoundError(labels_csv)
    torch.set_num_threads(args.cpu_threads)
    cuda_available = args.device != "cpu" and torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        parser.error("CUDA requested but unavailable")
    device = torch.device("cuda" if cuda_available else "cpu")
    if args.amp and device.type != "cuda":
        parser.error("--amp requires CUDA")
    processor, model, model_path = load_model(args)
    classes = model_classes(model)
    dataset = MetomOODDataset(labels_csv, args.dataset_root, classes)
    collator = MetomCollator(processor)
    # The processed tensor defines the profiling shape; METOM uses its own native input size.
    pixels, _ = collator([(Image.new("RGB", (64, 64), "white"), 0)])
    complexity = model_complexity(model, pixels)
    input_height, input_width = pixels.shape[-2:]
    image_size = input_height if input_height == input_width else [input_height, input_width]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        collate_fn=collator)
    model.to(device)
    print(f"Device: {device}; test samples: {len(dataset):,}; METOM classes: {len(classes):,}", flush=True)
    print(f"Params={complexity['params_m']:.6f} M; FLOPs={complexity['gflops']:.6f} G "
          f"at {input_height}x{input_width}", flush=True)
    if args.max_batches is not None:
        print("SMOKE TEST: limited batches; these are not full-dataset accuracies.", flush=True)
    metrics = evaluate(model, loader, device, args.amp, args.max_batches, not args.no_progress)
    row = {
        "model": "metom",
        "model_repo": args.repo_id,
        "model_dir": str(model_path),
        "model_config_sha256": file_sha256(model_path / "config.json"),
        "model_weights_sha256": file_sha256(model_path / "model.safetensors"),
        "dataset_root": str(args.dataset_root.absolute()),
        "labels_csv": str(labels_csv.absolute()),
        "labels_sha256": file_sha256(labels_csv),
        "classes_sha256": mapping_sha256(classes),
        "num_classes": len(classes),
        "image_size": image_size,
        "preprocessing": processor.to_dict(),
        "total_samples": len(dataset),
        "evaluation_protocol": "all_samples",
        "smoke_test": args.max_batches is not None,
        "complete_dataset": metrics["evaluated_samples"] == len(dataset),
        "device": str(device),
        "precision": "fp16_autocast" if args.amp else "fp32",
        "attn_implementation": args.attn_implementation,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "torch_version": str(torch.__version__),
        "tested_at_utc": datetime.now(timezone.utc).isoformat(),
        **complexity,
        **metrics,
    }
    output_dir = args.output_dir or (BASE_DIR / "outputs/ood_test/metom"
                                    / ("smoke" if args.max_batches is not None else "full"))
    save_results(output_dir, row)
    print(f"Top-1={row['top1']:.4f}%; Top-5={row['top5']:.4f}%; "
          f"evaluated={row['evaluated_samples']:,}", flush=True)
    print(f"Saved: {output_dir / 'results.csv'} and {output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
