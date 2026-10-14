import argparse
import csv
import hashlib
import json
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace


BASE_DIR = Path(__file__).resolve().parent
STAGES = ("preprocess", "inference", "postprocess", "latency", "predict_call")
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
METHODS = {"kd", "dist", "skd", "lskd", "dkd"}
METOM_FILES = ("config.json", "preprocessor_config.json", "configuration_metom.py",
               "modeling_metom.py", "model.safetensors")


def mean_std(values):
    """Sample SD across complete runs, rather than across individual images."""
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def collect_images(data, split="val", dataset_root=None, fold=0, max_images=None):
    """Read image_path CSVs or an image directory, without requiring labels."""
    source = Path(data).expanduser().resolve()
    if source.is_dir() and (source / "splits").is_dir():
        filename = "test.csv" if split == "test" else f"fold{fold}_{'valid' if split in {'val', 'valid'} else 'train'}.csv"
        source = source / "splits" / filename
    root = (Path(dataset_root).expanduser().resolve() if dataset_root else
            source.parent.parent if source.parent.name == "splits" else source.parent)
    if source.is_file() and source.suffix.lower() == ".csv":
        images = set()
        with source.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if "image_path" not in (reader.fieldnames or []):
                raise ValueError(f"CSV requires an image_path column: {source}")
            for line, row in enumerate(reader, start=2):
                value = row.get("image_path", "")
                if not value or not value.strip():
                    raise ValueError(f"Empty image_path at {source}:{line}")
                path = Path(value).expanduser()
                images.add(str((path if path.is_absolute() else root / path).resolve()))
    elif source.is_dir():
        images = {str(path.resolve()) for path in source.rglob("*")
                  if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES}
    elif source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES:
        images = {str(source)}
    else:
        raise FileNotFoundError(f"Expected a split CSV, dataset directory or image: {source}")
    images = sorted(images)
    if not images:
        raise ValueError(f"No images found: {source}")
    total_images = len(images)
    if max_images is not None:
        images = images[:max_images]
    for image in images:
        if not Path(image).is_file():
            raise FileNotFoundError(f"Image not found: {image}; check --dataset-root")
        if Path(image).suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image format: {image}")
    return images, total_images


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def model_directory_name(name):
    """Preserve model labels while keeping the output inside its parent directory."""
    directory = re.sub(r"[^\w.-]+", "_", name.strip()).strip("._")
    if not directory:
        raise ValueError(f"Model name cannot form an output directory: {name!r}")
    return directory


def append_summary(path, row):
    """Create the CSV header once and append one completed measurement."""
    import fcntl

    with Path(path).open("a+", newline="", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)
        fields = next(csv.reader(handle), None)
        if fields:
            unexpected = set(row) - set(fields)
            if unexpected:
                raise ValueError(f"Existing summary CSV lacks columns {sorted(unexpected)}: {path}")
        else:
            fields = list(row)
        handle.seek(0, 2)
        writer = csv.DictWriter(handle, fieldnames=fields)
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def load_classifier(job):
    """Load CE/KD students or a local METOM model, without downloading weights."""
    if job["model_type"] == "metom":
        from test_metom import load_model, model_classes

        processor, model, _ = load_model(SimpleNamespace(
            model_dir=Path(job["model"]), local_files_only=True,
            attn_implementation=job["attn_implementation"],
        ))
        classes = model_classes(model)

        def transform(image):
            return processor(images=[image], return_tensors="pt")["pixel_values"]

        return model, transform, {
            "method": "metom", "architecture": "metom", "fold": None,
            "checkpoint_epoch": None, "num_classes": len(classes), "square_pad": None,
            "classes_sha256": hashlib.sha256(json.dumps(classes, sort_keys=True).encode()).hexdigest(),
        }

    from test_ce import load_checkpoint
    from train_ce import build_model, build_transforms

    checkpoint = load_checkpoint(Path(job["model"]))
    config = checkpoint["args"]
    kd = checkpoint.get("kd")
    if kd is not None:
        if not isinstance(kd, dict) or kd.get("method") not in METHODS:
            raise ValueError(f"Invalid distillation metadata: {job['model']}")
        method = kd["method"]
        if config.get("method", method) != method:
            raise ValueError("Checkpoint args.method disagrees with kd.method")
    else:
        method = "ce"
    model = build_model(checkpoint["model_name"], checkpoint["num_classes"], pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    image_size = job["imgsz"] or config["image_size"]
    square_pad = not config.get("stretch", False)
    _, valid_transform = build_transforms(image_size, square_pad=square_pad, preprocessed=False)

    def transform(image):
        return valid_transform(image).unsqueeze(0)

    metadata = {
        "method": method, "architecture": checkpoint["model_name"],
        "fold": checkpoint["fold"], "checkpoint_epoch": checkpoint.get("epoch"),
        "num_classes": checkpoint["num_classes"], "square_pad": square_pad,
        "skd_mode": kd.get("skd_mode") if kd else None,
        "checkpoint_image_size": config["image_size"],
        "classes_sha256": hashlib.sha256(json.dumps(checkpoint["classes"], sort_keys=True).encode()).hexdigest(),
    }
    return model, transform, metadata


def benchmark_worker(job):
    # Lazy imports keep --help, --dry-run and the parent independent of PyTorch/CUDA.
    import torch
    import torchvision
    import PIL
    from PIL import Image

    cuda = job["device"] != "cpu"
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use a working CUDA environment, or --device cpu --precision fp32.")
        device = torch.device(f"cuda:{job['device']}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    torch.set_num_threads(job["threads"])
    torch.manual_seed(job["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dtype = torch.float16 if job["precision"] == "fp16" else torch.float32
    model, transform, model_metadata = load_classifier(job)
    model.to(device=device, dtype=dtype).eval()

    def read_image(path):
        with Image.open(path) as source:
            return source.convert("RGB")

    def synchronize():
        if cuda:
            torch.cuda.synchronize(device)

    def preprocess(image):
        return transform(image).to(device=device, dtype=dtype)

    def forward(pixels):
        return model(pixel_values=pixels) if job["model_type"] == "metom" else model(pixels)

    def postprocess(logits):
        # Return top-5 class IDs and probabilities on CPU, as a usable prediction.
        probabilities, indices = logits.float().softmax(dim=1).topk(min(5, model_metadata["num_classes"]), dim=1)
        return probabilities.cpu(), indices.cpu()

    runs, samples = [], []
    with torch.inference_mode():
        for run in range(1, job["runs"] + 1):
            for index in range(job["warmup"]):
                image = read_image(job["images"][index % len(job["images"])])
                pixels = preprocess(image)
                logits = forward(pixels)
                prediction = postprocess(logits)
            input_shape = list(pixels.shape)
            if len(input_shape) != 4 or input_shape[:2] != [1, 3] or input_shape[2] != input_shape[3]:
                raise RuntimeError(f"Expected square batch=1 RGB input, got {input_shape}")
            if job["imgsz"] and input_shape[2:] != [job["imgsz"], job["imgsz"]]:
                raise RuntimeError(f"Unexpected input shape: {input_shape}")
            if pixels.dtype != dtype or any(parameter.dtype != dtype for parameter in model.parameters()):
                raise RuntimeError("Model/input precision differs from the requested precision")
            if tuple(logits.shape) != (1, model_metadata["num_classes"]) or not torch.isfinite(logits).all().item():
                raise RuntimeError("Invalid/non-finite logits; verify the checkpoint or retry with --precision fp32")
            del pixels, logits, prediction
            synchronize()
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)

            current = []
            for image_path in job["images"]:
                # Decode RGB before starting either latency metric.
                image = read_image(image_path)
                synchronize()
                start = time.perf_counter()
                pixels = preprocess(image)
                synchronize()
                pre_end = time.perf_counter()
                logits = forward(pixels)
                synchronize()
                infer_end = time.perf_counter()
                prediction = postprocess(logits)
                synchronize()
                post_end = time.perf_counter()
                call_end = time.perf_counter()
                row = {"run": run, "image": image_path,
                       "preprocess_ms": (pre_end - start) * 1000,
                       "inference_ms": (infer_end - pre_end) * 1000,
                       "postprocess_ms": (post_end - infer_end) * 1000,
                       "latency_ms": (post_end - start) * 1000,
                       "predict_call_ms": (call_end - start) * 1000}
                current.append(row)
                # Do not accumulate GPU tensors across images or runs.
                del pixels, logits, prediction
            synchronize()
            metrics = {"run": run, "images": len(current)}
            for stage in STAGES:
                metrics[f"{stage}_ms"] = statistics.mean(row[f"{stage}_ms"] for row in current)
            metrics["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
            metrics["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20 if cuda else None
            runs.append(metrics)
            samples.extend(current)
            memory = f"{metrics['peak_allocated_mib']:.2f} MiB" if cuda else "N/A (CPU)"
            print(f"{job['name']} run {run}/{job['runs']}: latency={metrics['latency_ms']:.3f} ms/image, "
                  f"inference={metrics['inference_ms']:.3f} ms/image, peak allocated={memory}", flush=True)

    summary = {"name": job["name"], "method": model_metadata["method"],
               "model": model_metadata["architecture"], "fold": model_metadata["fold"],
               "skd_mode": model_metadata.get("skd_mode"), "checkpoint": job["model"],
               "images": len(job["images"]), "total_images": job["total_images"],
               "smoke_test": len(job["images"]) < job["total_images"],
               "runs": job["runs"], "batch": 1, "imgsz": input_shape[2],
               "square_pad": model_metadata["square_pad"], "num_classes": model_metadata["num_classes"],
               "precision": job["precision"], "backend": "PyTorch", "device": str(device)}
    for stage in STAGES:
        mean, std = mean_std([run[f"{stage}_ms"] for run in runs])
        summary[f"{stage}_mean_ms"] = mean
        summary[f"{stage}_std_ms"] = std
    for kind in ("allocated", "reserved"):
        key = f"peak_{kind}_mib"
        summary[key] = max(run[key] for run in runs) if cuda else None
    metadata = {key: value for key, value in job.items() if key != "images"}
    metadata.update(model_metadata)
    metadata.update(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(), torch=str(torch.__version__),
        torchvision=str(torchvision.__version__), pillow=PIL.__version__,
        cuda_runtime=torch.version.cuda, gpu_name=torch.cuda.get_device_name(device) if cuda else None,
        cudnn_version=torch.backends.cudnn.version(), input_shape=input_shape,
        image_list_sha256=hashlib.sha256("\n".join(job["images"]).encode()).hexdigest(),
        latency_definition="synchronized preprocess + inference + postprocess; excludes disk I/O and RGB decoding",
        preprocess_definition="validation transform/official processor, batch dimension, dtype cast and device transfer",
        postprocess_definition="FP32 softmax, top-5 class IDs/probabilities and transfer to CPU",
        predict_call_definition="complete synchronized classification pipeline on a decoded RGB image; no separate public prediction API",
        std_definition="sample standard deviation of per-run mean ms/image",
        precision_definition="FP16 weights/inputs without autocast" if dtype == torch.float16 else "FP32 weights/inputs",
        memory_definition="PyTorch allocator peak after warm-up, includes resident model; MiB = 2**20 bytes",
    )
    if job["model_type"] == "metom":
        import transformers
        metadata["transformers"] = transformers.__version__
    output = Path(job["output"])
    write_csv(output / "per_image.csv", samples)
    write_csv(output / "runs.csv", runs)
    (output / "result.json").write_text(
        json.dumps({"summary": summary, "runs": runs, "metadata": metadata}, indent=2), encoding="utf-8"
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", "--checkpoint", nargs="+", help="Local .pth/.pt checkpoints or METOM directories; optionally NAME=PATH")
    parser.add_argument("--data", default=str(BASE_DIR / "dataset_ood"), help="Split CSV, dataset with splits/, or image directory; defaults to dataset_ood")
    parser.add_argument("--split", choices=("val", "valid", "test", "train"), default="test")
    parser.add_argument("--fold", type=int, choices=range(5), default=0, help="Dataset split fold; every model uses this same split")
    parser.add_argument("--dataset-root", "--dataset_root", help="Root for relative image_path entries in CSVs")
    parser.add_argument("--device", default="auto", help="auto: first visible CUDA GPU, otherwise CPU; or one CUDA index / cpu")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--imgsz", type=int, help="Override student input size; defaults to each checkpoint's image_size")
    parser.add_argument("--batch", type=int, choices=(1,), default=1)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20, help="Warm-up predictions before EACH full run")
    parser.add_argument("--threads", type=int, default=1, help="Fixed PyTorch CPU thread count")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-images", type=int, help="Smoke test: use only the first N sorted images")
    parser.add_argument("--attn-implementation", choices=("eager", "sdpa"), default="sdpa", help="METOM attention backend")
    parser.add_argument("--output", default=str(BASE_DIR / "outputs" / "benchmark"),
                        help="Output root: model names as directories (latest details); append measurements to summary.csv")
    parser.add_argument("--dry-run", action="store_true", help="Check images/model paths without loading models or writing results")
    parser.add_argument("--worker-job", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_job:
        return args
    if not args.models:
        parser.error("--models is required")
    if not args.data:
        parser.error("--data must not be empty")
    args.device = args.device.removeprefix("cuda:")
    if args.device not in {"auto", "cpu"} and not args.device.isdigit():
        parser.error("--device must be auto, a single CUDA index, or cpu")
    if args.device == "cpu" and args.precision != "fp32":
        parser.error("CPU measurements require --precision fp32")
    for key in ("runs", "warmup", "threads", "imgsz", "max_images"):
        value = getattr(args, key)
        if value is not None and value < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    args._precision_explicit = any(token.split("=", 1)[0] == "--precision" for token in sys.argv[1:])
    return args


def resolve_runtime(args):
    """Resolve auto once for all jobs, without retaining a parent CUDA context."""
    requested_device, requested_precision = args.device, args.precision
    if args.device == "auto":
        probe = subprocess.run(
            [sys.executable, "-c", "import torch; print('0' if torch.cuda.is_available() else 'cpu')"],
            capture_output=True, text=True, check=True,
        )
        args.device = probe.stdout.strip()
        if args.device not in {"0", "cpu"}:
            raise RuntimeError(f"Unexpected automatic device detection result: {args.device!r}")
        if args.device == "cpu" and args.precision != "fp32":
            if args._precision_explicit:
                raise ValueError("No CUDA GPU available; explicit --precision fp16 requires CUDA. Use --precision fp32 for CPU.")
            args.precision = "fp32"
        print(f"Auto device: {'cuda:' + args.device if args.device != 'cpu' else 'cpu'}; precision={args.precision}", flush=True)
    return {"device": args.device, "precision": args.precision,
            "requested_device": requested_device, "requested_precision": requested_precision}


def main():
    args = parse_args()
    if args.worker_job:
        benchmark_worker(json.loads(Path(args.worker_job).read_text(encoding="utf-8")))
        return
    jobs, names, directories = [], set(), set()
    output = Path(args.output).expanduser().resolve()
    # Check every model path before traversing a potentially large image split.
    for entry in args.models:
        name, separator, checkpoint = entry.partition("=")
        if not separator:
            checkpoint = name
            path = Path(checkpoint)
            name = path.parent.name if path.stem in {"best", "last"} else path.stem
        if not name or name in names:
            raise ValueError(f"Model names must be non-empty and unique; use NAME=PATH: {name}")
        names.add(name)
        directory = model_directory_name(name)
        if directory in directories:
            raise ValueError(f"Model names map to the same output directory: {directory}")
        directories.add(directory)
        model = Path(checkpoint).expanduser().resolve()
        if model.is_dir():
            missing = [filename for filename in METOM_FILES if not (model / filename).is_file()]
            if missing:
                raise FileNotFoundError(f"Incomplete local METOM directory {model}: {missing}")
            if args.imgsz is not None:
                raise ValueError("--imgsz applies to student checkpoints; omit it to use METOM's official processor")
            model_type = "metom"
        elif model.is_file() and model.suffix.lower() in {".pth", ".pt"}:
            model_type = "student"
        else:
            raise ValueError(f"Expected an existing .pth/.pt student checkpoint or local METOM directory: {model}")
        job = {key: value for key, value in vars(args).items()
               if key not in {"models", "worker_job", "dry_run", "_precision_explicit"}}
        job.update(name=name, model=str(model), model_type=model_type,
                   output=str(output / directory))
        jobs.append(job)
    images, total_images = collect_images(args.data, args.split, args.dataset_root, args.fold, args.max_images)
    for job in jobs:
        job.update(images=images, total_images=total_images)
    if not args.dry_run:
        runtime = resolve_runtime(args)
        for job in jobs:
            job.update(runtime)
    print(f"Protocol: {len(jobs)} models, {len(images)}/{total_images} images/model/run, "
          f"{args.runs} runs, {args.warmup} warm-ups/run, batch=1, "
          f"imgsz={args.imgsz or 'checkpoint/processor'}, {args.precision}, device={args.device}", flush=True)
    if len(images) < total_images:
        print("SMOKE TEST: limited images; these are not full-dataset measurements.", flush=True)
    if args.dry_run:
        for job in jobs:
            print(f"{job['name']}: {job['model']} ({job['model_type']})")
        print(f"First image: {images[0]}\nOutput: {output}")
        return
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    # Process exit releases each model and CUDA allocator before the next model.
    for job in jobs:
        Path(job["output"]).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="classifier-benchmark-") as temporary:
            job_file = Path(temporary) / "job.json"
            job_file.write_text(json.dumps(job), encoding="utf-8")
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker-job", str(job_file)], check=True)
        result = json.loads((Path(job["output"]) / "result.json").read_text(encoding="utf-8"))
        summaries.append(result["summary"])
        append_summary(output / "summary.csv", result["summary"])
    for row in summaries:
        memory = f"{row['peak_allocated_mib']:.2f} MiB" if row["peak_allocated_mib"] is not None else "N/A"
        print(f"{row['name']} ({row['model']}/{row['method']}): "
              f"latency {row['latency_mean_ms']:.3f} +/- {row['latency_std_ms']:.3f} ms/image; "
              f"peak allocated {memory}")
    print(f"Saved: {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
