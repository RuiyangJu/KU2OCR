"""Fixed-size RGB shards, shared local staging, and a map-style training dataset."""
import fcntl
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from tqdm import tqdm

FORMAT_VERSION = 1


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def preprocess_image(path, image_size, square_pad=True, resample="bilinear"):
    # Default preserves train_ce.py's original cache contract; METOM uses bicubic.
    interpolation = {"bilinear": Image.Resampling.BILINEAR,
                     "bicubic": Image.Resampling.BICUBIC}[resample]
    with Image.open(path) as source:
        image = source.convert("RGB")
    if square_pad:
        width, height = image.size
        side = max(width, height)
        left, top = (side - width) // 2, (side - height) // 2
        image = ImageOps.expand(image, (left, top, side - width - left,
                                       side - height - top), fill=(255, 255, 255))
    image = image.resize((image_size, image_size), interpolation)
    return np.asarray(image, dtype=np.uint8)


def checked_relative_path(value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a dataset-relative path: {value}")
    return path


def load_manifest(packed_root, dataset_root, image_size, square_pad, resample="bilinear"):
    packed_root, dataset_root = Path(packed_root), Path(dataset_root)
    with (packed_root / "manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if (manifest["format_version"] != FORMAT_VERSION
            or manifest["image_size"] != image_size
            or manifest["square_pad"] != square_pad
            or manifest.get("resample", "bilinear") != resample):
        raise ValueError("Packed cache preprocessing disagrees with this run; rebuild for this image_size/padding")
    # Full CSV hashes protect exact sample membership, labels, order and book splits.
    for relative_path, digest in manifest["source_sha256"].items():
        path = dataset_root / checked_relative_path(relative_path)
        if file_sha256(path) != digest:
            raise ValueError(f"Packed cache is stale: {relative_path} changed")
    for relative_path, info in manifest["files"].items():
        path = packed_root / checked_relative_path(relative_path)
        if not path.is_file() or path.stat().st_size != info["bytes"]:
            raise ValueError(f"Packed file missing or truncated: {path}")
    return manifest


def cache_id(manifest):
    # File hashes distinguish datasets whose CSVs match but whose pixels differ.
    contract = {"build_id": manifest["build_id"], "files": manifest["files"]}
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:24]


def stage_local_cache(packed_root, manifest, cache_dir, show_progress=True,
                      reserve_bytes=None):
    """Copy a few large files once per host, validating bytes while copying."""
    explicit_reserve = reserve_bytes is not None
    reserve_bytes = 512 * 1024 ** 2 if reserve_bytes is None else reserve_bytes
    packed_root = Path(packed_root)
    destination = Path(cache_dir).expanduser() / cache_id(manifest)
    destination.mkdir(parents=True, exist_ok=True)
    # Staging onto the same NFS mount would leave the original bottleneck intact.
    mountinfo = Path("/proc/self/mountinfo")
    if mountinfo.is_file():
        resolved, selected = destination.resolve(), (0, "")
        for line in mountinfo.read_text().splitlines():
            left, right = line.split(" - ", 1)
            mount = Path(left.split()[4].replace("\\040", " ").replace("\\134", "\\"))
            if mount == resolved or mount in resolved.parents:
                if len(str(mount)) > selected[0]:
                    selected = (len(str(mount)), right.split()[0])
        if selected[1] in {"nfs", "nfs4", "cifs", "smb3", "ceph", "lustre"}:
            raise ValueError(f"--cache_dir is on {selected[1]}; choose a local disk or /dev/shm, "
                             "or explicitly use --no_local_cache")
    ready_path = destination / "ready.json"
    with (destination / "stage.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Existing caches also compete with DataLoader IPC for /dev/shm.
        free_bytes = shutil.disk_usage(destination).free
        if explicit_reserve and free_bytes < reserve_bytes:
            raise OSError(f"Local cache must leave {reserve_bytes / 1024**3:.2f} GiB free, "
                          f"but only {free_bytes / 1024**3:.2f} GiB remains: {destination}")
        if ready_path.is_file():
            ready = json.loads(ready_path.read_text())
            if ready == manifest["files"] and all(
                    (destination / name).is_file()
                    and (destination / name).stat().st_size == info["bytes"]
                    for name, info in ready.items()):
                return destination
        needed = sum(info["bytes"] for name, info in manifest["files"].items()
                     if not (destination / name).is_file())
        free_bytes = shutil.disk_usage(destination).free
        if free_bytes < needed + reserve_bytes:
            raise OSError(f"Local cache needs {needed / 1024**3:.2f} GiB plus "
                          f"{reserve_bytes / 1024**3:.2f} GiB free, "
                          f"but only {free_bytes / 1024**3:.2f} GiB is available: {destination}. "
                          "Choose --cache_dir on a larger local disk or /dev/shm with enough free RAM.")
        total = sum(info["bytes"] for info in manifest["files"].values())
        with tqdm(total=total, desc="Stage local RGB cache", unit="B", unit_scale=True,
                  mininterval=1.0, disable=not show_progress) as progress:
            for name, info in manifest["files"].items():
                target = destination / checked_relative_path(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                if (target.is_file() and target.stat().st_size == info["bytes"]
                        and file_sha256(target) == info["sha256"]):
                    progress.update(info["bytes"])
                    continue
                temporary = target.with_name(target.name + f".{os.getpid()}.part")
                if shutil.disk_usage(destination).free < info["bytes"] + reserve_bytes:
                    raise OSError(f"Not enough free space to stage {name}: {destination}")
                digest = hashlib.sha256()
                try:
                    with (packed_root / name).open("rb") as source, temporary.open("wb") as output:
                        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                            output.write(chunk)
                            digest.update(chunk)
                            progress.update(len(chunk))
                        output.flush()
                        os.fsync(output.fileno())
                    if temporary.stat().st_size != info["bytes"] or digest.hexdigest() != info["sha256"]:
                        raise ValueError(f"Packed cache checksum mismatch: {name}")
                    os.replace(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
        atomic_json(ready_path, manifest["files"])
    return destination


class PackedKuzushijiDataset(Dataset):
    """Preserve exact CSV row order using indices into read-only RGB shards."""
    def __init__(self, packed_root, manifest, fold, split, transform=None):
        self.packed_root = Path(packed_root)
        self.manifest = manifest
        self.transform = transform
        self.indices = np.load(self.packed_root / f"fold{fold}_{split}.npy", allow_pickle=False)
        self.labels = np.load(self.packed_root / "labels.npy", mmap_mode="r", allow_pickle=False)
        self.book_indices = np.load(self.packed_root / "book_indices.npy", mmap_mode="r", allow_pickle=False)
        if not len(self.indices) or np.any(self.indices < 0) or np.any(self.indices >= manifest["num_samples"]):
            raise ValueError("Invalid or empty packed split indices")
        self.class_counts = class_counts(self.labels[self.indices])
        self.books = {manifest["books"][int(value)] for value in np.unique(self.book_indices[self.indices])}
        self._shards = {}
        self._pid = os.getpid()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        # Workers reopen shards lazily; mappings are never pickled or written.
        if self._pid != os.getpid():
            self._shards = {}
            self._pid = os.getpid()
        global_index = int(self.indices[index])
        shard_index, row_index = divmod(global_index, self.manifest["shard_size"])
        if shard_index not in self._shards:
            shard = self.manifest["shards"][shard_index]
            array = np.load(self.packed_root / shard["file"], mmap_mode="r", allow_pickle=False)
            if array.dtype != np.uint8 or list(array.shape) != shard["shape"]:
                raise ValueError(f"Invalid RGB shard: {shard['file']}")
            self._shards[shard_index] = array
        image = Image.fromarray(self._shards[shard_index][row_index])
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[global_index])

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_shards"] = {}
        # np.memmap pickle may materialize the whole array; reopen it in the worker.
        state["labels"] = None
        state["book_indices"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.labels = np.load(self.packed_root / "labels.npy", mmap_mode="r", allow_pickle=False)
        self.book_indices = np.load(self.packed_root / "book_indices.npy", mmap_mode="r", allow_pickle=False)
        self._pid = os.getpid()


def class_counts(values):
    labels, counts = np.unique(values, return_counts=True)
    return {int(label): int(count) for label, count in zip(labels, counts)}
