import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import latency


SETTINGS = {
    "data": ("--data",), "split": ("--split",), "fold": ("--fold",),
    "dataset_root": ("--dataset-root", "--dataset_root"), "device": ("--device",),
    "precision": ("--precision",), "batch": ("--batch",), "runs": ("--runs",),
    "warmup": ("--warmup",), "threads": ("--threads",), "seed": ("--seed",),
    "max_images": ("--max-images",), "attn_implementation": ("--attn-implementation",),
}
ENVIRONMENT_KEYS = (
    "python", "torch", "torchvision", "pillow", "cuda_runtime", "gpu_name", "cudnn_version",
)


@contextmanager
def reference_argv(argv):
    """Use the reference CLI parser without editing or replacing its code."""
    previous = sys.argv
    try:
        sys.argv = [str(Path(__file__)), *argv]
        yield
    finally:
        sys.argv = previous


def option_present(argv, names):
    return any(token.split("=", 1)[0] in names for token in argv)


def reference_path(value, setting, parser):
    if value is None:
        return None
    path = Path(value).expanduser()
    # Historical results used paths relative to classification/.
    if not path.is_absolute() and not path.exists():
        path = latency.BASE_DIR / path
    if not path.exists():
        parser.error(f"Cannot locate reference {setting}: {value}; supply {SETTINGS[setting][0]} explicitly")
    return str(path.resolve())


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--model-dir", "--model_dir", type=Path)
    parser.add_argument("--reference", type=Path)
    extra, forwarded = parser.parse_known_args(argv)
    if option_present(forwarded, ("-h", "--help")):
        print("METOM latency following the shared latency.py worker; native METOM input is 128x128.\n"
              "Extra options: --model-dir / --model_dir PATH (default: models/Metom);\n"
              "--reference PATH inherits measurement settings from a latency.py result.json.\n"
              "Shared defaults: dataset_ood / test, device=auto, FP16 on CUDA, runs=1.\n"
              "Output uses model names as directories; summary.csv appends each measurement.\n"
              "Student reference input can remain 64x64. Omit --imgsz for METOM.\n", flush=True)
    if extra.model_dir and option_present(forwarded, ("--models", "--checkpoint")):
        parser.error("Use either --model-dir or --models/--checkpoint")
    if not option_present(forwarded, ("--models", "--checkpoint")):
        model_dir = extra.model_dir or latency.BASE_DIR / "models" / "Metom"
        forwarded += ["--models", f"METOM={model_dir}"]
    if not option_present(forwarded, ("--output",)):
        forwarded += ["--output", str(latency.BASE_DIR / "outputs" / "benchmark_metom")]

    reference = None
    explicit = {key for key, options in SETTINGS.items() if option_present(forwarded, options)}
    if extra.reference:
        contents = extra.reference.expanduser().resolve().read_bytes()
        reference = json.loads(contents)
        metadata, summary = reference["metadata"], reference["summary"]
        required = (*SETTINGS, *ENVIRONMENT_KEYS, "input_shape", "image_list_sha256", "total_images")
        missing = [key for key in required if key not in metadata]
        missing += [f"summary.{key}" for key in ("images", "total_images") if key not in summary]
        if missing:
            parser.error(f"Reference lacks fields needed to verify measurement settings: {missing}")
        if summary["total_images"] != metadata["total_images"]:
            parser.error("Reference summary and metadata disagree on dataset image count")
        for key, options in SETTINGS.items():
            value = metadata[key]
            if key == "fold":
                # Original metadata.fold is the MODEL fold, not necessarily the
                # dataset fold. Image hashes verify legacy dataset selection.
                if "dataset_fold" in metadata:
                    value = metadata["dataset_fold"]
                else:
                    data_index = next((i for i, token in enumerate(forwarded)
                                       if token.split("=", 1)[0] == "--data"), None)
                    if data_index is None:
                        source = Path(reference_path(metadata["data"], "data", parser))
                    else:
                        token = forwarded[data_index]
                        source = Path(token.split("=", 1)[1] if "=" in token else forwarded[data_index + 1]).expanduser()
                    if metadata["split"] != "test" and (source / "splits").is_dir() and key not in explicit:
                        parser.error("Reference does not record the dataset fold separately; supply --fold (image hash will verify it)")
                    continue
            if key not in explicit and value is not None:
                if key in {"data", "dataset_root"}:
                    value = reference_path(value, key, parser)
                forwarded += [options[0], str(value)]

    # ALL standard defaults and argument validation come from the reference.
    with reference_argv(forwarded):
        args = latency.parse_args()
    if args.worker_job:
        return args
    if args.imgsz is not None:
        parser.error("METOM keeps its official input; omit --imgsz (students keep their own native size)")
    if reference:
        metadata = reference["metadata"]
        for key in SETTINGS:
            if key in {"data", "dataset_root"}:
                continue  # Verify the resulting absolute image list below.
            if key == "fold" and "dataset_fold" not in metadata:
                continue  # Historical model fold is ambiguous; hash is binding.
            expected = metadata["dataset_fold"] if key == "fold" else metadata[key]
            if key == "device":
                expected = str(expected).removeprefix("cuda:")
            if getattr(args, key) != expected:
                parser.error(f"{SETTINGS[key][0]}={getattr(args, key)!r} conflicts with reference value {expected!r}")
        args.reference_result = str(extra.reference.expanduser().resolve())
        args.reference_result_sha256 = hashlib.sha256(contents).hexdigest()
        args.reference_image_list_sha256 = metadata["image_list_sha256"]
        args.reference_total_images = reference["summary"]["total_images"]
        args.reference_images = reference["summary"]["images"]
        args.reference_input_shape = metadata["input_shape"]
        args.reference_imgsz_override = metadata.get("imgsz")
        args.reference_environment = {key: metadata[key] for key in ENVIRONMENT_KEYS}
        if metadata.get("model_type") == "metom" and "transformers" in metadata:
            args.reference_environment["transformers"] = metadata["transformers"]
    return args


def benchmark_worker(job):
    if hashlib.sha256(Path(latency.__file__).read_bytes()).hexdigest() != job["protocol_source_sha256"]:
        raise ValueError("latency.py changed after the benchmark was launched")
    if "reference_environment" in job:
        import torch
        import torchvision
        import PIL
        import transformers

        device = torch.device("cpu" if job["device"] == "cpu" else f"cuda:{job['device']}")
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("Reference requires CUDA, but CUDA is unavailable")
            torch.cuda.set_device(device)
        environment = {
            "python": platform.python_version(), "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__), "pillow": PIL.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cudnn_version": torch.backends.cudnn.version(), "transformers": transformers.__version__,
        }
        for key, expected in job["reference_environment"].items():
            if environment[key] != expected:
                raise ValueError(f"Reference environment mismatch for {key}: {expected!r} != {environment[key]!r}")

    # Timing, synchronization, per-run warm-up, top-5, precision and statistics
    # are exactly those of the unchanged reference worker.
    summary = latency.benchmark_worker(job)
    result_path = Path(job["output"]) / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    metadata = result["metadata"]
    metadata.update(
        dataset_fold=job["fold"],
        protocol_source=str(Path(latency.__file__).resolve()),
        input_size_policy="native official METOM processor; student reference shape is recorded separately",
        comparison_scope="task-level latency at each method's native input size and required preprocessing",
        preprocessing=json.loads((Path(job["model"]) / "preprocessor_config.json").read_text(encoding="utf-8")),
    )
    if "reference_input_shape" in job:
        metadata["input_shape_matches_reference"] = metadata["input_shape"] == job["reference_input_shape"]
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    args = parse_args(argv)
    if args.worker_job:
        benchmark_worker(json.loads(Path(args.worker_job).read_text(encoding="utf-8")))
        return
    output = Path(args.output).expanduser().resolve()
    protocol_hash = hashlib.sha256(Path(latency.__file__).read_bytes()).hexdigest()
    jobs, names, directories = [], set(), set()
    for entry in args.models:
        name, separator, model_dir = entry.partition("=")
        if not separator:
            model_dir, name = name, Path(name).name
        if not name or name in names:
            raise ValueError(f"Model names must be non-empty and unique: {name}")
        names.add(name)
        directory = latency.model_directory_name(name)
        if directory in directories:
            raise ValueError(f"Model names map to the same output directory: {directory}")
        directories.add(directory)
        model = Path(model_dir).expanduser().resolve()
        missing = [filename for filename in latency.METOM_FILES if not (model / filename).is_file()]
        if missing:
            raise FileNotFoundError(f"Incomplete local METOM directory {model}: {missing}")
        job = {key: value for key, value in vars(args).items()
               if key not in {"models", "worker_job", "dry_run", "_precision_explicit"}}
        job.update(name=name, model=str(model), model_type="metom", protocol_source_sha256=protocol_hash,
                   output=str(output / directory), data=str(Path(args.data).expanduser().resolve()))
        if args.dataset_root:
            job["dataset_root"] = str(Path(args.dataset_root).expanduser().resolve())
        jobs.append(job)
    images, total_images = latency.collect_images(args.data, args.split, args.dataset_root, args.fold, args.max_images)
    image_hash = hashlib.sha256("\n".join(images).encode()).hexdigest()
    if getattr(args, "reference_image_list_sha256", image_hash) != image_hash:
        raise ValueError("Reference image list/order differs; use the identical split, dataset root and --max-images")
    if getattr(args, "reference_total_images", total_images) != total_images:
        raise ValueError("Reference dataset image count differs")
    if getattr(args, "reference_images", len(images)) != len(images):
        raise ValueError("Reference measured image count differs")
    for job in jobs:
        job.update(images=images, total_images=total_images)
    if not args.dry_run:
        runtime = latency.resolve_runtime(args)
        for job in jobs:
            job.update(runtime)
    print(f"Protocol from shared latency.py: {len(jobs)} models, {len(images)}/{total_images} images/run, "
          f"{args.runs} runs, {args.warmup} warm-ups/run, batch=1, {args.precision}, device={args.device}", flush=True)
    if hasattr(args, "reference_input_shape"):
        print(f"Task-level comparison: reference input {args.reference_input_shape}; METOM uses its official native processor", flush=True)
    if len(images) < total_images:
        print("SMOKE TEST: limited images; these are not full-dataset measurements.", flush=True)
    if args.dry_run:
        for job in jobs:
            print(f"{job['name']}: {job['model']} (metom)")
        print(f"First image: {images[0]}\nOutput: {output}")
        return
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for job in jobs:
        Path(job["output"]).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="metom-benchmark-") as temporary:
            job_file = Path(temporary) / "job.json"
            job_file.write_text(json.dumps(job), encoding="utf-8")
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker-job", str(job_file)], check=True)
        result = json.loads((Path(job["output"]) / "result.json").read_text(encoding="utf-8"))
        summaries.append(result["summary"])
        latency.append_summary(output / "summary.csv", result["summary"])
    for row in summaries:
        print(f"{row['name']}: latency {row['latency_mean_ms']:.3f} +/- {row['latency_std_ms']:.3f} ms/image; "
              f"input={row['imgsz']}x{row['imgsz']}", flush=True)
    print(f"Saved: {output / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
