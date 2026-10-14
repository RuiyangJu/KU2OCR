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


STAGES = ("preprocess", "inference", "postprocess", "latency", "predict_call")
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def mean_std(values):
    """Sample SD across complete runs, rather than across individual images."""
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def collect_images(data_file, split, dataset_root=None):
    """Resolve a YAML split without downloading data or requiring labels.

    A relative YAML `path` is resolved against the YAML directory. In image
    lists, ./ paths are relative to the list, other relative paths to the root.
    --dataset-root also relocates absolute entries beneath the old YAML root.
    """
    import yaml

    data_file = Path(data_file).resolve()
    with data_file.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict) or not data.get(split):
        raise ValueError(f"{data_file} does not define a non-empty '{split}' split")
    declared_root = Path(data.get("path") or data_file.parent).expanduser()
    if not declared_root.is_absolute():
        declared_root = data_file.parent / declared_root
    root = Path(dataset_root).resolve() if dataset_root else declared_root

    def relocate(path):
        if dataset_root and path.is_absolute():
            try:
                return root / path.relative_to(declared_root)
            except ValueError:
                pass
        return path

    images = []
    sources = data[split] if isinstance(data[split], list) else [data[split]]
    for source in sources:
        path = Path(source).expanduser()
        path = relocate(path) if path.is_absolute() else root / path
        if path.is_dir():
            images.extend(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        elif path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                image = Path(line).expanduser()
                if image.is_absolute():
                    image = relocate(image)
                else:
                    image = (path.parent if line.startswith("./") else root) / image
                images.append(image)
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images.append(path)
        else:
            raise FileNotFoundError(f"Split source not found: {path}; check --dataset-root")
    # Keep one measurement per image, with identical ordering for every model.
    images = sorted({str(p.resolve()) for p in images})
    if not images:
        raise ValueError(f"No images found in {data_file}, split={split}")
    for image in images:
        if not Path(image).is_file():
            raise FileNotFoundError(f"Image not found: {image}; check --dataset-root")
        if Path(image).suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image format: {image}")
    return images


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def model_directory_name(name):
    """Preserve model labels while keeping output inside its parent directory."""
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


def square_predictor(base_predictor):
    """Keep the model's prediction logic while enforcing square YOLO inputs."""
    from ultralytics.data.augment import LetterBox

    class SquarePredictor(base_predictor):
        def pre_transform(self, images):
            # This vendored Ultralytics version ignores rect=False here and
            # otherwise uses minimum-rectangle padding for batch=1.
            letterbox = LetterBox(self.imgsz, auto=False, stride=self.model.stride)
            return [letterbox(image=image) for image in images]

    return SquarePredictor


def benchmark_worker(job):
    # Lazy imports keep --help and the parent process independent of CUDA.
    import cv2
    import torch
    import ultralytics
    from ultralytics import RTDETR, YOLO

    cuda = job["device"] != "cpu"
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use a working CUDA environment, or --device cpu --precision fp32.")
        device = torch.device(f"cuda:{job['device']}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    torch.set_num_threads(job["threads"])
    cv2.setNumThreads(job["threads"])
    torch.manual_seed(job["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model_type = RTDETR if "rtdetr" in (job["name"] + job["model"]).lower() else YOLO
    model = model_type(job["model"])
    if model.task != "detect":
        raise ValueError(f"Expected a detection checkpoint, got task={model.task}")
    options = dict(
        imgsz=job["imgsz"], batch=1, rect=False, device=job["device"],
        half=job["precision"] == "fp16", conf=job["conf"], iou=job["iou"],
        max_det=job["max_det"], augment=False, verbose=False,
        save=False, save_txt=False, save_conf=False, save_crop=False, show=False,
    )
    if model_type is YOLO:
        options["predictor"] = square_predictor(model._smart_load("predictor"))

    def read_image(path):
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Cannot decode image: {path}")
        return image

    def synchronize():
        if cuda:
            torch.cuda.synchronize(device)

    runs, samples = [], []
    for run in range(1, job["runs"] + 1):
        # Warm up the complete prediction path with real images before each run.
        for index in range(job["warmup"]):
            image = read_image(job["images"][index % len(job["images"])])
            model.predict(source=image, **options)
        backend = model.predictor.model
        if bool(backend.fp16) != options["half"]:
            raise RuntimeError("Backend precision differs from the requested precision")
        # Check actual input shape once outside the measured loop.
        probe = model.predictor.preprocess([image])
        if tuple(probe.shape) != (1, 3, job["imgsz"], job["imgsz"]):
            raise RuntimeError(f"Unexpected input tensor shape: {tuple(probe.shape)}")
        del probe
        model.predictor.results = []
        synchronize()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)

        current = []
        for image_path in job["images"]:
            # Disk access and decoding are explicitly outside both latency metrics.
            image = read_image(image_path)
            synchronize()
            start = time.perf_counter()
            results = model.predict(source=image, **options)
            synchronize()
            call_ms = (time.perf_counter() - start) * 1000
            if len(results) != 1:
                raise RuntimeError("Expected exactly one result for batch=1")
            speed = results[0].speed
            row = {"run": run, "image": image_path}
            for stage in STAGES[:3]:
                row[f"{stage}_ms"] = float(speed[stage])
            row["latency_ms"] = sum(row[f"{stage}_ms"] for stage in STAGES[:3])
            row["predict_call_ms"] = call_ms
            current.append(row)
            # Never accumulate GPU tensors/Results across the dataset.
            del results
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

    summary = {"method": job["name"], "model": job["model"], "images": len(job["images"]),
               "runs": job["runs"], "batch": 1, "imgsz": job["imgsz"], "precision": job["precision"],
               "backend": "PyTorch", "device": str(device)}
    for stage in STAGES:
        mean, std = mean_std([run[f"{stage}_ms"] for run in runs])
        summary[f"{stage}_mean_ms"] = mean
        summary[f"{stage}_std_ms"] = std
    # Report the largest peak across the repeated runs as the main memory metric.
    for kind in ("allocated", "reserved"):
        key = f"peak_{kind}_mib"
        summary[key] = max(run[key] for run in runs) if cuda else None
    metadata = {key: value for key, value in job.items() if key != "images"}
    metadata.update(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(), torch=torch.__version__,
        ultralytics=ultralytics.__version__, ultralytics_path=ultralytics.__file__,
        opencv=cv2.__version__, cuda_runtime=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(device) if cuda else None,
        cudnn_version=torch.backends.cudnn.version(),
        image_list_sha256=hashlib.sha256("\n".join(job["images"]).encode()).hexdigest(),
        latency_definition="preprocess + inference + postprocess; excludes disk I/O and decoding",
        predict_call_definition="synchronized predict call on a decoded image; includes Python API overhead",
        memory_definition="PyTorch allocator peak after warm-up, includes resident model; MiB = 2**20 bytes",
    )
    output = Path(job["output"])
    write_csv(output / "per_image.csv", samples)
    write_csv(output / "runs.csv", runs)
    (output / "result.json").write_text(
        json.dumps({"summary": summary, "runs": runs, "metadata": metadata}, indent=2), encoding="utf-8"
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", help="Local .pt checkpoints or NAME=PATH entries; NAME sets the output directory")
    parser.add_argument("--data", help="Detection dataset YAML; every model uses this same split")
    parser.add_argument("--split", choices=("val", "test", "train"), default="val")
    parser.add_argument("--dataset-root", help="Override dataset root, including old absolute paths in split lists")
    parser.add_argument("--device", default="0", help="One CUDA index (e.g. 0), or cpu")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, choices=(1,), default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=20, help="Warm-up predictions before EACH full run")
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--threads", type=int, default=1, help="Fixed PyTorch/OpenCV CPU thread count")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "runs" / "benchmark"),
                        help="Output root: model names as directories (latest details); append measurements to summary.csv")
    parser.add_argument("--dry-run", action="store_true", help="Resolve/check dataset and checkpoints without loading a model")
    parser.add_argument("--worker-job", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_job:
        return args
    if not args.models or not args.data:
        parser.error("--models and --data are required")
    args.device = args.device.removeprefix("cuda:")
    if args.device != "cpu" and not args.device.isdigit():
        parser.error("--device must be a single CUDA index or cpu")
    if args.device == "cpu" and args.precision != "fp32":
        parser.error("CPU measurements require --precision fp32")
    if min(args.runs, args.warmup, args.threads, args.max_det, args.imgsz) < 1:
        parser.error("runs, warmup, threads, max-det and imgsz must be positive")
    if args.imgsz % 32:
        parser.error("--imgsz must be a multiple of 32 to keep the exact requested shape")
    if not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1:
        parser.error("conf and iou must be between 0 and 1")
    return args


def main():
    args = parse_args()
    if args.worker_job:
        benchmark_worker(json.loads(Path(args.worker_job).read_text(encoding="utf-8")))
        return
    images = collect_images(args.data, args.split, args.dataset_root)
    jobs, names, directories = [], set(), set()
    output = Path(args.output).resolve()
    for entry in args.models:
        name, separator, checkpoint = entry.partition("=")
        if not separator:
            checkpoint = name
            path = Path(checkpoint)
            if path.stem in {"best", "last"}:
                run_directory = path.parent.parent if path.parent.name == "weights" else path.parent
                name = run_directory.name
            else:
                name = path.stem
        if not name or name in names:
            raise ValueError(f"Model names must be non-empty and unique: {name}")
        names.add(name)
        directory = model_directory_name(name)
        if directory in directories:
            raise ValueError(f"Model names map to the same output directory: {directory}")
        directories.add(directory)
        model = Path(checkpoint).resolve()
        if not model.is_file() or model.suffix.lower() != ".pt":
            raise ValueError(f"Expected an existing .pt checkpoint: {model}. GPU memory here measures the PyTorch allocator.")
        job = {key: value for key, value in vars(args).items()
               if key not in {"models", "worker_job", "dry_run"}}
        job.update(name=name, model=str(model), images=images, output=str(output / directory))
        jobs.append(job)
    print(f"Protocol: {len(jobs)} models, {len(images)} images/model/run, "
          f"{args.runs} runs, {args.warmup} warm-ups/run, batch=1, "
          f"{args.imgsz}x{args.imgsz}, {args.precision}, device={args.device}", flush=True)
    if args.dry_run:
        for job in jobs:
            print(f"{job['name']}: {job['model']}")
        print(f"First image: {images[0]}\nOutput: {output}")
        return
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    # Sequential subprocesses release all model tensors and allocator caches at exit.
    for job in jobs:
        Path(job["output"]).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="detector-benchmark-") as temporary:
            job_file = Path(temporary) / "job.json"
            job_file.write_text(json.dumps(job), encoding="utf-8")
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker-job", str(job_file)], check=True)
        result = json.loads((Path(job["output"]) / "result.json").read_text(encoding="utf-8"))
        summaries.append(result["summary"])
        append_summary(output / "summary.csv", result["summary"])
    for row in summaries:
        memory = f"{row['peak_allocated_mib']:.2f} MiB" if row["peak_allocated_mib"] is not None else "N/A"
        print(f"{row['method']}: latency {row['latency_mean_ms']:.3f} +/- {row['latency_std_ms']:.3f} ms/image; "
              f"peak allocated {memory}")
    print(f"Saved: {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
