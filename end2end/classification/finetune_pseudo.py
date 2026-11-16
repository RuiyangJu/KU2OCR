import argparse
from collections import Counter, OrderedDict
import csv
import fcntl
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import ConcatDataset, DataLoader, Sampler
from torchvision import transforms
from torchvision.models import resnet18
from tqdm import tqdm

from prepare_data import canonical_unicode, load_classes, write_json
from inference import SquarePad

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
LR_SCHEDULE_EPOCHS = 100  # Same fixed cosine horizon as train_base.py.
sys.path.insert(0, str(PROJECT / "classification"))
from packed_dataset import PackedKuzushijiDataset, file_sha256, load_manifest
from train_ce import seed_worker


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    def option(name, **kwargs):
        flags = ["--" + name.replace("_", "-")]
        if "_" in name:
            flags.append("--" + name)
        parser.add_argument(*flags, **kwargs)
    option("predictions", type=Path, default=PROJECT / "regionscore/predictions/ndl_finetuned_watershed")
    option("checkpoint", type=Path, default=HERE / "resnet18_kd_final_97epochs")
    option("images_root", type=Path, help="Default: images in predictions/run.json")
    option("output_dir", type=Path, help="Default: HERE/pseudo_finetune_replay{percent}")
    option("replay_ratio", type=float, default=0.25, help="Replay / total samples per epoch; 0.25 means 25%%")
    option("dataset_root", type=Path, default=PROJECT / "classification/dataset_codh")
    option("ood_root", type=Path, default=PROJECT / "classification/dataset_hi")
    option("packed_root", type=Path, help="Default: dataset_root/packed_{image_size}")
    option("ood_packed_root", type=Path, default=HERE / "packed_ood_64")
    option("unknown_unicode", choices=("extend", "skip", "error"), default="extend")
    option("min_score", type=float, default=0.0)
    option("epochs", type=int, choices=(100,), default=100, help="Fixed fine-tuning duration: 100 epochs")
    option("batch_size", type=int, default=256)
    option("num_workers", type=int, default=16)
    option("prefetch_factor", type=int, default=1)
    option("cpu_threads", type=int, default=8)
    option("lr", type=float, default=1e-4, help="Initial LR of a new fine-tuning optimizer; does not resume the epoch-97 LR")
    option("weight_decay", type=float, default=1e-4)
    option("seed", type=int, default=42)
    option("device", choices=("cuda", "cpu", "auto"), default="cuda")
    option("no_amp", action="store_true")
    option("no_augment", action="store_true")
    option("pseudo_backend", choices=("packed", "images"), default="packed")
    option("cache_dir", type=Path, default=Path("/dev/shm/ku2_ocr_finetune_cache"))
    option("cache_shard_size", type=int, default=32768)
    option("cache_only", action="store_true")
    option("dry_run", action="store_true", help="Audit all JSON and image paths; do not pack images or train")
    option("verify_images", action="store_true", help="Also open every selected page and check its dimensions")
    option("max_pages", type=int, help="Audit/train only the first N sorted JSON files, for smoke tests")
    option("max_train_batches", type=int, help="Limit each epoch and export smoke_model.pth")
    option("no_progress", action="store_true")
    args = parser.parse_args(argv)
    for name in ("epochs", "batch_size", "prefetch_factor", "cpu_threads", "cache_shard_size"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")
    for name in ("max_pages", "max_train_batches"):
        if getattr(args, name) is not None and getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if not math.isfinite(args.replay_ratio) or not 0 <= args.replay_ratio < 1:
        parser.error("--replay-ratio must be in [0, 1), e.g. 0.25")
    if not math.isfinite(args.min_score) or not 0 <= args.min_score <= 1:
        parser.error("--min-score must be in [0, 1]")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and nonnegative")
    if args.cache_only and args.pseudo_backend != "packed":
        parser.error("--cache-only requires --pseudo-backend packed")
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    if args.checkpoint.is_dir():
        args.checkpoint = args.checkpoint / "last.pth"
    if not (args.predictions / "pages").is_dir():
        runs = sorted(p for p in args.predictions.iterdir() if p.is_dir() and (p / "pages").is_dir())
        if len(runs) != 1:
            parser.error(f"Choose one prediction run with --predictions; found {[str(p) for p in runs]}")
        args.predictions = runs[0]
    if args.images_root is None:
        run = json.loads((args.predictions / "run.json").read_text())
        args.images_root = Path(run["images"]).expanduser().resolve()
    args.output_dir = args.output_dir or HERE / f"pseudo_finetune_replay{args.replay_ratio * 100:g}"
    # No generated artifacts may be placed in input directories, including caches.
    protected = [args.predictions, args.images_root, args.dataset_root, args.ood_root, args.checkpoint.parent]
    for destination in (args.output_dir, args.cache_dir):
        if any(destination == source or source in destination.parents or destination in source.parents
               for source in protected):
            parser.error(f"Output/cache must be separate from input directories: {destination}")
    if args.output_dir == args.cache_dir or args.output_dir in args.cache_dir.parents or args.cache_dir in args.output_dir.parents:
        parser.error("Output and cache directories must be separate")
    return args


def mapping_hash(classes):
    return hashlib.sha256(json.dumps(classes, sort_keys=True).encode()).hexdigest()


def load_source(path):
    source = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict"):
        source.pop(key, None)
    classes = source["classes"]
    if (source.get("model_name") != "resnet18" or source.get("num_classes") != len(classes)
            or not classes or any(type(v) is not int for v in classes.values())
            or sorted(classes.values()) != list(range(len(classes)))
            or any(canonical_unicode(k) != k for k in classes)):
        raise ValueError("Checkpoint must contain a ResNet18 with a consecutive canonical Unicode mapping")
    if source.get("classes_sha256", mapping_hash(classes)) != mapping_hash(classes):
        raise ValueError("Checkpoint Unicode mapping checksum mismatch")
    if "preprocessing" not in source:
        # train_base.py's last.pth stores preprocessing in args; final_model.pth
        # contains the explicit inference preprocessing object.
        old = source["args"]
        source["preprocessing"] = dict(color_mode="RGB", image_size=old["image_size"],
            square_pad=not old["stretch"], padding_fill=255, resize_interpolation="bilinear",
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    prep = source["preprocessing"]
    if (prep["color_mode"] != "RGB" or prep["resize_interpolation"] != "bilinear"
            or prep["padding_fill"] != 255 or type(prep["square_pad"]) is not bool
            or type(prep["image_size"]) is not int or prep["image_size"] < 1):
        raise ValueError("Unsupported checkpoint preprocessing")
    return source


def relative_image(root, name):
    path = Path(name)
    if not name or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a relative image path: {name!r}")
    return root / path


def trusted_line(line):
    # Same contract as regionscore/pseudo_quality.py::trusted_line; no inference
    # modules/RegionNet/Metom imports are required by this classifier script.
    return (line.get("status") == "accepted" and line.get("alignment_status") == "gt_order"
            and line.get("training_eligible", True) and line.get("quality") != "low_confidence"
            and not line.get("quality_warnings") and not line.get("ignored_punctuation_count", 0)
            and not line.get("inferred_count", 0) and bool(line.get("boxes")))


def scan_predictions(args, base_classes):
    pages, samples, unknown = [], [], Counter()
    counts, skipped = Counter(), Counter()
    digest = hashlib.sha256()
    image_digest = hashlib.sha256()
    paths = sorted((args.predictions / "pages").glob("*.json"))
    if args.max_pages:
        paths = paths[:args.max_pages]
    for path in tqdm(paths, desc="Audit pseudo JSON", mininterval=2, disable=args.no_progress):
        content = path.read_bytes()
        digest.update(path.name.encode() + b"\0" + content + b"\0")
        page = json.loads(content)
        counts["pages_scanned"] += 1
        # Classification samples depend on aligned character crops only.
        # Page status, training eligibility and count/missing ratios are ignored.
        if page.get("bbox_format") != "xywh" or page.get("coordinate_system") != "image_pixels":
            raise ValueError(f"Expected page-pixel xywh boxes: {path}")
        width, height = page["width"], page["height"]
        if type(width) is not int or type(height) is not int or min(width, height) <= 0:
            raise ValueError(f"Invalid page dimensions: {path}")
        start = len(samples)
        for line in page["lines"]:
            if not trusted_line(line):
                skipped["untrusted_lines"] += 1
                continue
            boxes = line["boxes"]
            if len(boxes) != line.get("character_count"):
                raise ValueError(f"Accepted line character count mismatch: {path}:{line['id']}")
            bounds = line["line_bbox"]
            if (len(bounds) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bounds)
                    or not (0 <= bounds[0] < bounds[2] <= width and 0 <= bounds[1] < bounds[3] <= height)):
                raise ValueError(f"Invalid source line bounds: {path}:{line['id']}")
            used_line = False
            for index, box in enumerate(boxes):
                if (box.get("source", "observed") != "observed" or box.get("quality_warnings")):
                    skipped["untrusted_boxes"] += 1
                    continue
                if box.get("index") != index or str(box.get("line_id")) != str(line["id"]):
                    raise ValueError(f"Character order/source line mismatch: {path}:{line['id']}")
                label = canonical_unicode(box["unicode"])
                if canonical_unicode(box["label_text"]) != label:
                    raise ValueError(f"Unicode and aligned label disagree: {path}:{line['id']}:{index}")
                score = box["score"]
                if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(f"Invalid box score: {path}:{line['id']}:{index}")
                if score < args.min_score:
                    skipped["low_score_boxes"] += 1
                    continue
                bbox = box["bbox"]
                if len(bbox) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in bbox):
                    raise ValueError(f"Invalid bbox: {path}:{line['id']}:{index}")
                x, y, w, h = bbox
                if (w <= 0 or h <= 0 or x < bounds[0] - 1e-5 or y < bounds[1] - 1e-5
                        or x + w > bounds[2] + 1e-5 or y + h > bounds[3] + 1e-5):
                    raise ValueError(f"Character bbox outside source text line: {path}:{line['id']}:{index}")
                crop = (max(math.ceil(bounds[0]), math.floor(x)), max(math.ceil(bounds[1]), math.floor(y)),
                        min(math.floor(bounds[2]), math.ceil(x + w)), min(math.floor(bounds[3]), math.ceil(y + h)))
                if crop[2] <= crop[0] or crop[3] <= crop[1]:
                    raise ValueError(f"Empty crop: {path}:{line['id']}:{index}")
                if label not in base_classes:
                    unknown[label] += 1
                    if args.unknown_unicode == "error":
                        raise ValueError(f"Unicode outside checkpoint: {label}; use --unknown-unicode extend or skip")
                    if args.unknown_unicode == "skip":
                        skipped["unknown_unicode_boxes"] += 1
                        continue
                samples.append((len(pages), *crop, label))
                counts[label] += 1
                used_line = True
            counts["selected_lines"] += int(used_line)
        if len(samples) != start:
            image = relative_image(args.images_root, page["image"])
            if not image.is_file():
                raise FileNotFoundError(f"Missing source page; set --images-root: {image}")
            stat = image.stat()
            image_digest.update(json.dumps([page["image"], stat.st_size, stat.st_mtime_ns]).encode() + b"\0")
            if args.verify_images:
                with Image.open(image) as im:
                    if im.size != (width, height):
                        raise ValueError(f"Page image dimensions disagree with JSON: {image}")
                    im.verify()
            pages.append(dict(image=page["image"], width=width, height=height,
                              source_json=path.name, book_id=page.get("book_id"), page_id=page.get("page_id")))
    if not samples:
        raise ValueError("No usable pseudo characters after filtering")
    classes = dict(base_classes)
    if args.unknown_unicode == "extend":
        for label in sorted(unknown, key=lambda s: int(s[2:], 16)):
            classes[label] = len(classes)
    index = np.asarray([(*row[:5], classes[row[5]]) for row in samples], dtype=np.int32)
    report = dict(pages_scanned=counts["pages_scanned"], page_count_filter_enabled=False,
                  selected_pages=len(pages), selected_lines=counts["selected_lines"], pseudo_samples=len(index),
                  original_num_classes=len(base_classes), num_classes=len(classes), added_classes=len(classes)-len(base_classes),
                  unknown_unicode_counts=dict(sorted(unknown.items())), skipped=dict(skipped),
                  unknown_unicode_policy=args.unknown_unicode,
                  label_source="NDL GT order aligned to observed pseudo boxes; detection class_id ignored",
                  class_counts={label: counts[label] for label in classes if counts[label]},
                  predictions_sha256=digest.hexdigest(), image_metadata_sha256=image_digest.hexdigest(),
                  classes_sha256=mapping_hash(classes),
                  validation_enabled=False, smoke_test=bool(args.max_pages or args.max_train_batches))
    return pages, index, classes, report


class PageCrops:
    """Decode a page once for adjacent crops; maintain a small per-worker LRU."""
    def __init__(self, root, pages, index, transform=None):
        self.root, self.pages, self.index, self.transform = root, pages, index, transform
        self._images, self._pid = OrderedDict(), os.getpid()

    def __len__(self):
        return len(self.index)

    def __getitem__(self, position):
        page_id, left, top, right, bottom, label = map(int, self.index[position])
        if os.getpid() != self._pid:
            self._images, self._pid = OrderedDict(), os.getpid()
        if page_id not in self._images:
            page = self.pages[page_id]
            with Image.open(relative_image(self.root, page["image"])) as image:
                if image.size != (page["width"], page["height"]):
                    raise ValueError(f"Image/JSON dimensions disagree: {page['image']}")
                self._images[page_id] = image.convert("RGB")
            if len(self._images) > 2:
                self._images.popitem(last=False)
        image = self._images[page_id]
        self._images.move_to_end(page_id)
        crop = image.crop((left, top, right, bottom))
        return (self.transform(crop) if self.transform else crop), label

    def __getstate__(self):
        return {**self.__dict__, "_images": OrderedDict()}


def spatial_transform(prep):
    return transforms.Compose([*([SquarePad(prep["padding_fill"])] if prep["square_pad"] else []),
        transforms.Resize((prep["image_size"], prep["image_size"]), interpolation=transforms.InterpolationMode.BILINEAR)])


def training_transform(prep, augment=True, packed=False):
    return transforms.Compose([
        *([] if packed else [spatial_transform(prep)]),
        *([transforms.RandomAffine(degrees=5, translate=(.05, .05), scale=(.95, 1.05), fill=255)] if augment else []),
        transforms.ToTensor(), transforms.Normalize(prep["mean"], prep["std"])])


class PseudoPacked:
    def __init__(self, root, index, manifest, transform):
        self.root, self.index, self.manifest, self.transform = root, index, manifest, transform
        self._shards, self._pid = {}, os.getpid()

    def __len__(self):
        return len(self.index)

    def __getitem__(self, position):
        if self._pid != os.getpid():
            self._shards, self._pid = {}, os.getpid()
        shard, offset = divmod(position, self.manifest["shard_size"])
        if shard not in self._shards:
            array = np.load(self.root / self.manifest["shards"][shard]["file"], mmap_mode="r", allow_pickle=False)
            size = self.manifest["contract"]["preprocessing"]["image_size"]
            count = min(self.manifest["shard_size"], len(self.index) - shard * self.manifest["shard_size"])
            if array.dtype != np.uint8 or array.shape != (count, size, size, 3):
                raise ValueError(f"Invalid pseudo RGB shard: {shard}")
            self._shards[shard] = array
        image = Image.fromarray(self._shards[shard][offset])
        return self.transform(image), int(self.index[position, 5])

    def __getstate__(self):
        return {**self.__dict__, "_shards": {}}


def prepare_pseudo_cache(args, pages, index, prep, report):
    contract = dict(predictions_sha256=report["predictions_sha256"],
                    image_metadata_sha256=report["image_metadata_sha256"], images_root=str(args.images_root),
                    index_sha256=hashlib.sha256(index.tobytes()).hexdigest(), preprocessing=prep,
                    shard_size=args.cache_shard_size, format_version=1)
    cache_id = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:24]
    root = args.cache_dir / cache_id
    root.mkdir(parents=True, exist_ok=True)
    with (root / "build.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest_path = root / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest["contract"] != contract:
                raise ValueError(f"Pseudo cache contract changed: {root}")
            for shard in manifest["shards"]:
                if not (root / shard["file"]).is_file() or (root / shard["file"]).stat().st_size != shard["bytes"]:
                    raise ValueError(f"Missing/truncated pseudo shard: {root / shard['file']}")
            return root, manifest
        # Build sequentially by page, avoiding one page decode per character.
        import shutil
        size = prep["image_size"]
        required = len(index) * size * size * 3 + 64 * 1024 ** 2
        if args.num_workers:
            required += math.ceil(1.5 * (args.num_workers * args.prefetch_factor + 2)
                                  * args.batch_size * 3 * size * size * 4)
        if shutil.disk_usage(root).free < required:
            raise OSError(f"Pseudo cache needs {required / 1024**3:.2f} GiB including loader reserve; "
                          "choose a larger --cache-dir or --pseudo-backend images")
        dataset = PageCrops(args.images_root, pages, index, spatial_transform(prep))
        shards = []
        for start in tqdm(range(0, len(index), args.cache_shard_size), desc="Pack pseudo RGB", disable=args.no_progress):
            count = min(args.cache_shard_size, len(index) - start)
            destination = root / f"images_{len(shards):05d}.npy"
            temporary = destination.with_suffix(".npy.part")
            array = None
            try:
                array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(count, size, size, 3))
                for offset in range(count):
                    image, _ = dataset[start + offset]
                    array[offset] = np.asarray(image)
                array.flush()
                del array
                array = None
                os.replace(temporary, destination)
            finally:
                del array
                temporary.unlink(missing_ok=True)
            shards.append(dict(file=destination.name, bytes=destination.stat().st_size, sha256=file_sha256(destination)))
        manifest = dict(contract=contract, num_samples=len(index), shard_size=args.cache_shard_size, shards=shards)
        write_json(manifest_path, manifest)
    return root, manifest


class RemapPacked:
    def __init__(self, dataset, lookup):
        self.dataset, self.lookup = dataset, lookup

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, position):
        image, label = self.dataset[position]
        return image, int(self.lookup[label])


def prepare_replay(args, base_classes, prep):
    """Reuse only student caches from packed_training.py, without teacher caches."""
    if not args.replay_ratio:
        return [], {}
    size, square = prep["image_size"], prep["square_pad"]
    codh_root = args.packed_root or args.dataset_root / (f"packed_{size}" + ("" if square else "_stretch"))
    codh_classes = load_classes(args.dataset_root / "classes.json")
    if set(codh_classes) - set(base_classes):
        raise ValueError("CODH contains Unicode absent from the original checkpoint")
    hi_root = args.ood_packed_root
    if not (hi_root / "manifest.json").is_file():
        from packed_training import build_ood_cache
        if args.dry_run:
            raise FileNotFoundError(f"Missing HI cache: {hi_root}; run without --dry-run to build it")
        build_ood_cache(args.ood_root, HERE / "ood_train_all.csv", base_classes, hi_root,
                        size, square, "bilinear", workers=args.cpu_threads,
                        shard_size=args.cache_shard_size, show_progress=not args.no_progress)
    datasets, metadata = [], {}
    for name, root, dataset_root in (("CODH", codh_root, args.dataset_root), ("HI", hi_root, args.ood_root)):
        manifest = load_manifest(root, dataset_root, size, square, "bilinear")
        if name == "HI":
            if (manifest.get("classes_sha256") != mapping_hash(base_classes)
                    or manifest.get("training_csv_sha256") != file_sha256(HERE / "ood_train_all.csv")):
                raise ValueError("HI packed global mapping/CSV disagrees with the source checkpoint")
            lookup = np.arange(len(base_classes), dtype=np.int64)
        else:
            lookup = np.asarray([base_classes[label] for label in sorted(codh_classes, key=codh_classes.__getitem__)])
        dataset = PackedKuzushijiDataset(root, manifest, 0, "train", training_transform(prep, not args.no_augment, packed=True))
        # train_base.py used all CODH train+valid, and all HI. Packed indices
        # address the original metadata order, not id_train_all.csv row order.
        dataset.indices = np.arange(manifest["num_samples"], dtype=np.int64)
        if dataset.labels.shape != (manifest["num_samples"],) or dataset.labels.min() < 0 or dataset.labels.max() >= len(lookup):
            raise ValueError(f"Packed labels out of range: {root}")
        datasets.append(RemapPacked(dataset, lookup))
        metadata[name] = dict(packed_root=str(root), samples=len(dataset), build_id=manifest["build_id"])
    return datasets, metadata


class ReplaySampler(Sampler):
    """One full pseudo pass plus an exact, reproducible replay count per epoch."""
    def __init__(self, pseudo_size, replay_sizes, ratio, seed):
        self.pseudo_size, self.replay_sizes, self.seed, self.epoch = pseudo_size, replay_sizes, seed, 0
        total_replay = int(math.floor(pseudo_size * ratio / (1 - ratio) + .5))
        self.counts = []
        remaining = total_replay
        for size in replay_sizes[:-1]:
            count = int(math.floor(total_replay * size / sum(replay_sizes) + .5))
            self.counts.append(count)
            remaining -= count
        if replay_sizes:
            self.counts.append(remaining)
        elif total_replay:
            raise ValueError("Replay requested but no replay datasets are available")

    def __len__(self):
        return self.pseudo_size + sum(self.counts)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        indices = [np.arange(self.pseudo_size, dtype=np.int64)]
        offset = self.pseudo_size
        for size, count in zip(self.replay_sizes, self.counts):
            indices.append(rng.choice(size, count, replace=count > size) + offset)
            offset += size
        indices = np.concatenate(indices)
        rng.shuffle(indices)
        return iter(indices.tolist())


def make_model(source, classes):
    model = resnet18(weights=None)
    old_count = len(source["classes"])
    model.fc = torch.nn.Linear(model.fc.in_features, old_count)
    model.load_state_dict(source["model_state_dict"], strict=True)
    if len(classes) > old_count:
        head = torch.nn.Linear(model.fc.in_features, len(classes))
        with torch.no_grad():
            head.weight[:old_count].copy_(model.fc.weight)
            head.bias[:old_count].copy_(model.fc.bias)
        model.fc = head
    return model


def atomic_torch_save(value, destination):
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def train(args, source, classes, dataset, sampler, report):
    cuda = args.device != "cpu" and torch.cuda.is_available()
    if args.device == "cuda" and not cuda:
        raise RuntimeError("CUDA unavailable; use the original training environment or --device cpu")
    device = torch.device("cuda" if cuda else "cpu")
    if args.num_workers:
        import shutil
        reserve = math.ceil(1.5 * (args.num_workers * args.prefetch_factor + 2)
                            * args.batch_size * 3 * source["preprocessing"]["image_size"] ** 2 * 4) + 1024 ** 3
        if shutil.disk_usage("/dev/shm").free < reserve:
            raise OSError("Insufficient /dev/shm for DataLoader; reduce --num-workers/--batch-size or use --num-workers 0")
    model = make_model(source, classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                                  betas=(0.9, 0.999), eps=1e-8)
    # The cosine horizon matches the fixed 100-epoch training duration.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=LR_SCHEDULE_EPOCHS, eta_min=0.0)
    amp = cuda and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    options = dict(batch_size=args.batch_size, num_workers=args.num_workers, sampler=sampler,
                   worker_init_fn=seed_worker, persistent_workers=args.num_workers > 0, pin_memory=cuda,
                   generator=torch.Generator().manual_seed(args.seed))
    if args.num_workers:
        options["prefetch_factor"] = args.prefetch_factor
    loader = DataLoader(dataset, **options)
    metadata = dict(format_version=1, model_name="resnet18", method="pseudo_finetune_ce", fold=None,
                    num_classes=len(classes), classes=classes, index_to_unicode=sorted(classes, key=classes.__getitem__),
                    classes_sha256=mapping_hash(classes), preprocessing=source["preprocessing"],
                    source_checkpoint=str(args.checkpoint), source_epoch=source.get("epoch"),
                    source_method=source.get("method"), source_checkpoint_sha256=report["source_checkpoint_sha256"],
                    args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    validation_enabled=False, smoke_test=report["smoke_test"], data_report=report,
                    training_samples=len(sampler), loss_formula="CE(pseudo + replay)",
                    early_stopping_enabled=False,
                    model_selection=dict(metric="train_top1", mode="max", tie_break="first"),
                    lr_schedule_epochs=LR_SCHEDULE_EPOCHS,
                    optimizer_config=dict(name="AdamW", initial_lr=args.lr, weight_decay=args.weight_decay,
                                          betas=[0.9, 0.999], eps=1e-8, reset_from_source=True),
                    scheduler_config=dict(name="CosineAnnealingLR", T_max=LR_SCHEDULE_EPOCHS,
                                          eta_min=0.0, step_unit="epoch", reset_from_source=True),
                    amp_config=dict(enabled=amp, dtype="float16" if amp else "float32"))
    write_json(args.output_dir / "config.json", metadata)
    print(f"AdamW: lr={args.lr:g}, weight_decay={args.weight_decay:g}; "
          f"cosine T_max={LR_SCHEDULE_EPOCHS}, eta_min=0; batch_size={args.batch_size}", flush=True)
    print(f"Training for {args.epochs} epochs; select the first epoch with the highest unrounded train Top1.", flush=True)
    best_top1, best_epoch = -math.inf, None
    best_path = args.output_dir / ("smoke_best.pth" if report["smoke_test"] else "best.pth")
    for epoch in range(1, args.epochs + 1):
        sampler.epoch = epoch - 1
        model.train()
        totals = torch.zeros(4, device=device, dtype=torch.float64)
        seen, started = 0, time.monotonic()
        batches = islice(loader, args.max_train_batches) if args.max_train_batches else loader
        total_batches = min(len(loader), args.max_train_batches or len(loader))
        current_lr = optimizer.param_groups[0]["lr"]
        for images, labels in tqdm(batches, total=total_batches, desc=f"Epoch {epoch}/{args.epochs}", disable=args.no_progress):
            images, labels = images.to(device, non_blocking=cuda), labels.to(device, non_blocking=cuda)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(images)
                loss = torch.nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            top = logits.detach().topk(min(5, len(classes)), dim=1).indices
            n = len(labels)
            totals += torch.stack((loss.detach().double() * n,
                                   top[:, 0].eq(labels).sum().double(),
                                   top.eq(labels[:, None]).any(1).sum().double(),
                                   (labels >= len(source["classes"])).sum().double()))
            seen += n
        values = totals.cpu().tolist()
        metrics = dict(epoch=epoch, lr=current_lr, train_loss=values[0]/seen,
                       train_top1=100*values[1]/seen, train_top5=100*values[2]/seen,
                       samples_seen=seen, new_class_samples_seen=int(values[3]), seconds=time.monotonic()-started)
        # Compare full precision; an exact tie keeps the earlier checkpoint.
        improved = metrics["train_top1"] > best_top1
        if improved:
            best_top1, best_epoch = metrics["train_top1"], epoch
        metrics.update(best_epoch=best_epoch, best_top1=best_top1)
        with (args.output_dir / "log.csv").open("w" if epoch == 1 else "a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metrics))
            if epoch == 1:
                writer.writeheader()
            writer.writerow(metrics)
        scheduler.step()
        checkpoint = {**metadata, "epoch": epoch, "model_state_dict": model.state_dict(),
                      "train_metrics": metrics, "best_epoch": best_epoch, "best_top1": best_top1}
        atomic_torch_save({**checkpoint, "optimizer_state_dict": optimizer.state_dict(),
                           "scheduler_state_dict": scheduler.state_dict(),
                           "scaler_state_dict": scaler.state_dict()}, args.output_dir / "last.pth")
        if improved:
            atomic_torch_save(checkpoint, best_path)
        print(f"Epoch {epoch}: CE={metrics['train_loss']:.4f}, Top1={metrics['train_top1']:.5f}%, samples={seen:,}, "
              f"best Top1={best_top1:.5f}% at epoch {best_epoch}", flush=True)
    final_path = args.output_dir / ("smoke_model.pth" if report["smoke_test"] else "final_model.pth")
    best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    atomic_torch_save({**best_checkpoint, "epochs_completed": epoch, "stop_reason": "max_epochs"}, final_path)
    write_json(args.output_dir / "training_summary.json", dict(epochs_completed=epoch, max_epochs=args.epochs,
               lr_schedule_epochs=LR_SCHEDULE_EPOCHS,
               final_model=str(final_path), best_model=str(best_path), best_epoch=best_epoch, best_top1=best_top1,
               stop_reason="max_epochs", early_stopping_enabled=False, model_selection=metadata["model_selection"],
               validation_enabled=False, smoke_test=report["smoke_test"], train_metrics=metrics,
               best_train_metrics=best_checkpoint["train_metrics"]))
    print(f"Best epoch: {best_epoch}, train Top1={best_top1:.5f}%; exported: {final_path}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.cpu_threads)
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    if args.device != "cpu" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Keep concurrent audit/training processes from changing a run's metadata.
    with (args.output_dir / "run.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((args.output_dir / name).exists() for name in ("log.csv", "last.pth", "best.pth", "smoke_best.pth", "final_model.pth", "smoke_model.pth", "config.json")):
            raise FileExistsError(f"Run already exists; choose another --output-dir: {args.output_dir}")
        source = load_source(args.checkpoint)
        pages, index, classes, report = scan_predictions(args, source["classes"])
        replay, replay_report = prepare_replay(args, source["classes"], source["preprocessing"])
        sampler = ReplaySampler(len(index), [len(d) for d in replay], args.replay_ratio, args.seed)
        report.update(checkpoint=str(args.checkpoint), source_epoch=source.get("epoch"),
                      source_checkpoint_sha256=file_sha256(args.checkpoint), images_root=str(args.images_root),
                      predictions=str(args.predictions), preprocessing=source["preprocessing"], replay=replay_report,
                      replay_ratio_requested=args.replay_ratio, replay_samples_per_epoch=sum(sampler.counts),
                      replay_samples_by_dataset=dict(zip(replay_report, sampler.counts)),
                      total_samples_per_epoch=len(sampler), replay_ratio_actual=sum(sampler.counts)/len(sampler),
                      replay_sampling="per-epoch resampling; CODH:HI proportional to full pool sizes")
        write_json(args.output_dir / "data_report.json", report)
        write_json(args.output_dir / "classes.json", classes)
        write_json(args.output_dir / "pseudo_pages.json", pages)
        temporary = args.output_dir / "pseudo_index.npy.tmp"
        with temporary.open("wb") as stream:
            np.save(stream, index, allow_pickle=False)
        os.replace(temporary, args.output_dir / "pseudo_index.npy")
        print(f"Pseudo: {len(index):,} characters / {len(pages):,} pages; classes: {len(source['classes']):,} -> {len(classes):,}", flush=True)
        print(f"Replay: {sum(sampler.counts):,} / {len(sampler):,} samples per epoch ({report['replay_ratio_actual']:.2%}); {report['replay_samples_by_dataset']}", flush=True)
        if args.dry_run:
            print(f"Audit completed without packing/training: {args.output_dir / 'data_report.json'}", flush=True)
            return
        prep = source["preprocessing"]
        if args.pseudo_backend == "packed":
            root, manifest = prepare_pseudo_cache(args, pages, index, prep, report)
            report["pseudo_cache"] = str(root)
            write_json(args.output_dir / "data_report.json", report)
            pseudo = PseudoPacked(root, index, manifest, training_transform(prep, not args.no_augment, packed=True))
        else:
            pseudo = PageCrops(args.images_root, pages, index, training_transform(prep, not args.no_augment))
        if args.cache_only:
            print(f"Pseudo cache ready: {root}", flush=True)
            return
        train(args, source, classes, ConcatDataset([pseudo, *replay]), sampler, report)


if __name__ == "__main__":
    main()
