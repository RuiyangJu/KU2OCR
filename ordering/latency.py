"""Benchmark reading-order latency with the protocol in detection/latency.py.

Examples (run from the repository root):
    python ordering/latency.py --device cpu --max-pages 10 --runs 2 --warmup 2
    python ordering/latency.py --methods ju lamb ours --device 0
    python ordering/latency.py --methods ju lamb ours --lamb-methods simple adaptive --device cpu
    python ordering/latency.py --input ordering/dataset/folds/fold1/val.txt \
        --checkpoint ordering/lamb/runs/deep_ar/fold1/best.pt --device 0

`lamb` expands to simple, adaptive and deep_ar unless --lamb-methods is set.
Batch size is one page. Every method receives identical candidate IDs/boxes in
the same order, without GT reading order or character labels. The output is an
instance-ID permutation; text rendering, evaluation and result-file writes are
outside timing. Annotation loading and image decoding are also excluded.
Deep-AR includes image resizing, tensor preparation/device transfer, greedy
decoding and nearest-neighbor reinsertion. Rule methods run on the CPU even
when --device selects a GPU. Their inference_ms measures the sorting algorithm.
Standard deviations are sample SDs of the mean latency of each complete run.
Results use method-name directories. Each completed measurement appends one
row to summary.csv; the detailed files hold the latest measurement per method.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "ordering"

ROOT = Path(__file__).resolve().parent
STAGES = ("preprocess", "inference", "postprocess", "latency", "predict_call")
METHODS = ("ju", "lamb_simple", "lamb_adaptive", "lamb_deep_ar", "ours")


def mean_std(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def append_summary(path, row):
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


def expand_methods(methods, lamb_methods):
    expanded = []
    for method in methods:
        names = [f"lamb_{name}" for name in lamb_methods] if method == "lamb" else [method]
        for name in names:
            if name not in expanded:
                expanded.append(name)
    return expanded


def collect_pages(source, dataset_root=None, max_pages=None):
    from .lamb.utils.data import _dimensions, load_pages

    pages, seen = [], set()
    rows = load_pages(source, dataset_root=dataset_root)
    if max_pages is not None:
        rows = islice(rows, max_pages)
    for row in rows:
        page_id, book_id = row.get("page_id"), row.get("book_id")
        if isinstance(page_id, bool) or not isinstance(page_id, (str, int)) or not str(page_id).strip():
            raise ValueError("Every page needs a nonempty string/integer page_id")
        if book_id is not None and (isinstance(book_id, bool) or not isinstance(book_id, (str, int))):
            raise ValueError("book_id must be a string/integer or null")
        key = ("" if book_id is None else str(book_id), str(page_id))
        if key in seen:
            raise ValueError(f"Duplicate book_id/page_id: {key}")
        seen.add(key)
        width, height = _dimensions(row)
        pages.append({
            "book_id": book_id, "page_id": page_id,
            "image_width": width, "image_height": height,
            "image_path": row.get("image_path"),
            "characters": [{"character_id": item["character_id"], "bbox": item["bbox"]}
                           for item in row["characters"]],
        })
    if not pages:
        raise ValueError(f"No pages found in {source}")
    return pages


def geometry_rows(page):
    rows = []
    for item in page["characters"]:
        x, y, right, bottom = item["bbox"]
        w, h = right - x, bottom - y
        rows.append(dict(id=item["character_id"], x=x, y=y, w=w, h=h,
                         cx=x + w / 2, cy=y + h / 2))
    return rows


def make_adapter(job, torch, device):
    method = job["method"]
    if method in ("ju", "ours"):
        if method == "ju":
            from .ju.adacc import order_rows
            options = dict(column_factor=job["column_factor"])
        else:
            from .ours.ours import order_rows
            options = {name: job[name] for name in (
                "column_factor", "height_factor", "mad_factor", "validate_blocks",
                "inline_layout", "table_layout")}
        return (lambda page, image: geometry_rows(page),
                lambda rows: order_rows(rows, **options),
                lambda ordered, rows: [row["id"] for row in ordered], {})

    from .lamb.utils.data import decode_page
    if method in ("lamb_simple", "lamb_adaptive"):
        from .lamb.methods._rules_core import RuleConfig, adaptive_rules, normalize, simple_rules
        cfg = RuleConfig(fixed_distance=job["fixed_distance"], reference_size=job["reference_size"],
                         literal_adaptive_condition=job["adaptive_interpretation"] == "literal",
                         warichu_overlap=job["warichu_overlap"])
        rule = simple_rules if method == "lamb_simple" else adaptive_rules
        return (lambda page, image: normalize(decode_page(page), page["image_width"],
                                             page["image_height"], cfg.reference_size),
                lambda chars: rule(chars, cfg), lambda ordered, chars: list(ordered), {})

    import numpy as np
    from PIL import Image
    from .lamb.models.deep_ar import DeepAR, reinsert_nearest
    from .lamb.utils.data import collate_pages

    checkpoint = torch.load(job["checkpoint"], map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    model = DeepAR(cfg["dim"], cfg["hidden"], cfg["heads"])
    model.load_state_dict(checkpoint["model"])
    dtype = torch.float16 if job["precision"] == "fp16" else torch.float32
    model.to(device=device, dtype=dtype).eval()
    image_size = cfg["image_size"]
    del checkpoint

    def preprocess(page, image):
        chars = decode_page(page)
        resized = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
        tensor = torch.from_numpy(np.asarray(resized, dtype=np.float32).copy()).permute(2, 0, 1) / 255.0
        resized.close()
        pixel_xy = torch.tensor([(char.cx, char.cy) for char in chars], dtype=torch.float32).reshape(-1, 2)
        sample = {"image": tensor, "xy": pixel_xy / torch.tensor(
            [page["image_width"], page["image_height"]], dtype=torch.float32),
            "pixel_xy": pixel_xy, "target": torch.full((len(chars),), -1, dtype=torch.long),
            "ids": [char.id for char in chars], "row": page}
        batch = collate_pages([sample])
        batch["images"] = batch["images"].to(device=device, dtype=dtype)
        batch["xy"] = batch["xy"].to(device=device, dtype=dtype)
        batch["mask"] = batch["mask"].to(device=device)
        return batch

    def inference(batch):
        return model.greedy(batch["images"], batch["xy"], batch["mask"])[0]

    def postprocess(sequence, batch):
        sample = batch["samples"][0]
        indices = reinsert_nearest(sequence, sample["pixel_xy"], len(sample["ids"]))
        return [sample["ids"][index] for index in indices]

    return preprocess, inference, postprocess, {"checkpoint_config": cfg, "image_size": image_size}


def benchmark_worker(job):
    import torch

    neural = job["method"] == "lamb_deep_ar"
    cuda = neural and job["device"] != "cpu"
    device = torch.device(f"cuda:{job['device']}" if cuda else "cpu")
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu --precision fp32, or a working CUDA environment.")
        torch.cuda.set_device(device)
    torch.set_num_threads(job["threads"])
    torch.set_num_interop_threads(job["threads"])
    torch.manual_seed(job["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pages = [json.loads(line) for line in Path(job["pages_file"]).read_text(encoding="utf-8").splitlines()]
    preprocess, inference, postprocess, model_metadata = make_adapter(job, torch, device)

    def synchronize():
        if cuda:
            torch.cuda.synchronize(device)

    def predict(page):
        image = None
        if neural:
            from PIL import Image
            with Image.open(page["image_path"]) as original:
                if original.size != (page["image_width"], page["image_height"]):
                    raise ValueError(f"Image dimensions disagree with metadata: {page['page_id']}")
                image = original.convert("RGB")
        try:
            synchronize()
            call_start = time.perf_counter()
            start = call_start
            prepared = preprocess(page, image)
            synchronize()
            after_preprocess = time.perf_counter()
            ordered = inference(prepared)
            synchronize()
            after_inference = time.perf_counter()
            prediction = postprocess(ordered, prepared)
            synchronize()
            end = time.perf_counter()
            metrics = dict(preprocess_ms=(after_preprocess - start) * 1000,
                           inference_ms=(after_inference - after_preprocess) * 1000,
                           postprocess_ms=(end - after_inference) * 1000,
                           predict_call_ms=(end - call_start) * 1000)
            metrics["latency_ms"] = sum(metrics[f"{stage}_ms"] for stage in STAGES[:3])
            expected = {item["character_id"] for item in page["characters"]}
            if len(prediction) != len(expected) or set(prediction) != expected:
                raise RuntimeError(f"{job['method']} returned an invalid permutation for {page['page_id']}")
            return metrics
        finally:
            if image is not None:
                image.close()

    runs, samples = [], []
    with torch.no_grad():
        for run in range(1, job["runs"] + 1):
            for index in range(job["warmup"]):
                predict(pages[index % len(pages)])
            synchronize()
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            current = []
            for page in pages:
                current.append({"run": run, "book_id": page["book_id"], "page_id": page["page_id"],
                                "instances": len(page["characters"]), **predict(page)})
            metrics = {"run": run, "pages": len(current)}
            for stage in STAGES:
                metrics[f"{stage}_ms"] = statistics.mean(row[f"{stage}_ms"] for row in current)
            metrics["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
            metrics["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20 if cuda else None
            runs.append(metrics)
            samples.extend(current)
            print(f"{job['method']} run {run}/{job['runs']}: latency={metrics['latency_ms']:.3f} ms/page, "
                  f"inference={metrics['inference_ms']:.3f} ms/page", flush=True)

    summary = {"method": job["method"], "checkpoint": job["checkpoint"] if neural else None,
               "pages": len(pages), "runs": job["runs"], "batch": 1,
               "precision": job["precision"] if neural else "python_float64",
               "backend": "PyTorch" if neural else "Python", "device": str(device)}
    for stage in STAGES:
        mean, std = mean_std([run[f"{stage}_ms"] for run in runs])
        summary[f"{stage}_mean_ms"], summary[f"{stage}_std_ms"] = mean, std
    for kind in ("allocated", "reserved"):
        key = f"peak_{kind}_mib"
        summary[key] = max(run[key] for run in runs) if cuda else None
    metadata = {key: value for key, value in job.items() if key != "pages_file"}
    metadata.update(model_metadata, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    python=platform.python_version(), cpu=platform.processor(),
                    torch=torch.__version__, cuda_runtime=torch.version.cuda,
                    gpu_name=torch.cuda.get_device_name(device) if cuda else None,
                    latency_definition="preprocess + inference + postprocess in ms/page; excludes file I/O, "
                    "image decoding/RGB conversion, model loading, text rendering and evaluation",
                    predict_call_definition="same staged prediction path, synchronized at stage boundaries",
                    std_definition="sample SD of complete-run mean latencies, not individual-page SD",
                    memory_definition="PyTorch GPU allocator peak after warm-up, includes resident model; "
                    "MiB = 2**20 bytes; CPU memory is not measured")
    output = Path(job["output"])
    write_csv(output / "per_page.csv", samples)
    write_csv(output / "runs.csv", runs)
    (output / "result.json").write_text(json.dumps(
        {"summary": summary, "runs": runs, "metadata": metadata}, indent=2), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", choices=("lamb", *METHODS), default=["ju", "lamb", "ours"])
    parser.add_argument("--lamb-methods", nargs="+", choices=("simple", "adaptive", "deep_ar"),
                        default=["simple", "adaptive", "deep_ar"], help="Variants used by the lamb alias")
    parser.add_argument("--input", "--data", default=str(ROOT / "dataset/folds/fold0/val.txt"),
                        help="Dataset directory, manifest CSV, fold TXT, annotation JSON or legacy JSONL")
    parser.add_argument("--dataset-root", help="Override root for canonical annotation and image paths")
    parser.add_argument("--checkpoint", default=str(ROOT / "lamb/runs/deep_ar/fold0/best.pt"),
                        help="Deep-AR checkpoint; choose the checkpoint matching the input fold")
    parser.add_argument("--device", default="0", help="Deep-AR CUDA index (e.g. 0 or cuda:0), or cpu; rules use CPU")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp32", help="Deep-AR precision")
    parser.add_argument("--batch", "--batch-size", type=int, choices=(1,), default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=20, help="Warm-up pages before EACH complete run")
    parser.add_argument("--threads", type=int, default=1, help="Fixed CPU thread count")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-pages", type=int, help="Use the first N input pages for a quick benchmark")
    parser.add_argument("--column-factor", type=float, default=0.8, help="ju/ours column threshold multiplier")
    parser.add_argument("--height-factor", type=float, default=1.5, help="ours block-height multiplier")
    parser.add_argument("--mad-factor", type=float, default=3.0, help="ours gap MAD multiplier")
    parser.add_argument("--no-block-validation", dest="validate_blocks", action="store_false")
    parser.add_argument("--no-inline-layout", dest="inline_layout", action="store_false")
    parser.add_argument("--no-table-layout", dest="table_layout", action="store_false")
    parser.add_argument("--fixed-distance", type=float, default=42.0, help="Lamb simple-rule distance")
    parser.add_argument("--reference-size", type=int, default=640, help="Matches lamb/run.py's rule default")
    parser.add_argument("--adaptive-interpretation", choices=("literal", "same-column"), default="same-column")
    parser.add_argument("--warichu-overlap", type=float, default=0.55)
    parser.add_argument("--output", default=str(ROOT / "results/latency"),
                        help="Output root: method names as directories (latest details); append measurements to summary.csv")
    parser.add_argument("--dry-run", action="store_true", help="Check input/checkpoint/image paths without inference")
    parser.add_argument("--worker-job", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_job:
        return args
    args.methods = expand_methods(args.methods, args.lamb_methods)
    args.device = args.device.removeprefix("cuda:")
    if args.device == "cuda":
        args.device = "0"
    if args.device != "cpu" and not args.device.isdigit():
        parser.error("--device must be one CUDA index or cpu")
    if "lamb_deep_ar" in args.methods and args.device == "cpu" and args.precision != "fp32":
        parser.error("CPU Deep-AR measurements require --precision fp32")
    if min(args.runs, args.warmup, args.threads, args.reference_size) < 1:
        parser.error("runs, warmup, threads and reference-size must be positive")
    if args.max_pages is not None and args.max_pages < 1:
        parser.error("--max-pages must be positive")
    for name in ("column_factor", "height_factor", "mad_factor", "fixed_distance"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if not math.isfinite(args.warichu_overlap) or not 0 <= args.warichu_overlap <= 1:
        parser.error("--warichu-overlap must be between 0 and 1")
    return args


def main():
    args = parse_args()
    if args.worker_job:
        benchmark_worker(json.loads(Path(args.worker_job).read_text(encoding="utf-8")))
        return
    pages = collect_pages(args.input, args.dataset_root, args.max_pages)
    if "lamb_deep_ar" in args.methods:
        checkpoint = Path(args.checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Deep-AR checkpoint not found: {checkpoint}; set --checkpoint or "
                                    "--lamb-methods simple adaptive for rule-only measurements")
        args.checkpoint = str(checkpoint)
        for page in pages:
            if not page["image_path"] or not Path(page["image_path"]).is_file():
                raise FileNotFoundError(f"Image not found for {page['page_id']}: {page['image_path']}")
    output = Path(args.output).expanduser().resolve()
    print(f"Protocol: {len(args.methods)} methods, {len(pages)} pages/method/run, {args.runs} runs, "
          f"{args.warmup} warm-ups/run, batch=1, threads={args.threads}, "
          f"Deep-AR device={args.device}, precision={args.precision}", flush=True)
    print(f"Methods: {', '.join(args.methods)}\nInput: {Path(args.input).resolve()}\nOutput: {output}", flush=True)
    if args.dry_run:
        if "lamb_deep_ar" in args.methods:
            print(f"Checkpoint: {args.checkpoint}")
        return
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    with tempfile.TemporaryDirectory(prefix="ordering-benchmark-") as temporary:
        pages_file = Path(temporary) / "pages.jsonl"
        pages_text = "".join(json.dumps(page, sort_keys=True) + "\n" for page in pages)
        pages_file.write_text(pages_text, encoding="utf-8")
        digest = hashlib.sha256(pages_text.encode()).hexdigest()
        del pages_text, pages
        env = os.environ.copy()
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[name] = str(args.threads)
        for method in args.methods:
            method_output = output / method
            method_output.mkdir(parents=True, exist_ok=True)
            job = {key: value for key, value in vars(args).items()
                   if key not in {"methods", "lamb_methods", "worker_job", "dry_run"}}
            job.update(method=method, pages_file=str(pages_file), page_list_sha256=digest,
                       output=str(method_output), input=str(Path(args.input).resolve()))
            job_file = Path(temporary) / "job.json"
            job_file.write_text(json.dumps(job), encoding="utf-8")
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker-job", str(job_file)],
                           check=True, env=env)
            summary = json.loads((method_output / "result.json").read_text(encoding="utf-8"))["summary"]
            summaries.append(summary)
            append_summary(output / "summary.csv", summary)
    for row in summaries:
        print(f"{row['method']}: latency {row['latency_mean_ms']:.3f} +/- {row['latency_std_ms']:.3f} ms/page "
              f"({row['device']}, {row['precision']})")
    print(f"Saved: {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
