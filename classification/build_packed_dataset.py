"""Build resumable uint8 RGB shards without changing character images or CSVs."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from packed_dataset import (FORMAT_VERSION, atomic_json, checked_relative_path,
                            file_sha256, preprocess_image)


def build(dataset_root, output_dir=None, image_size=64, square_pad=True,
          workers=16, shard_size=65536, show_progress=True, resample="bilinear"):
    root = Path(dataset_root).resolve()
    variant = "" if square_pad else "_stretch"
    if resample not in {"bilinear", "bicubic"}:
        raise ValueError("resample must be bilinear or bicubic")
    if resample != "bilinear":
        variant += f"_{resample}"
    output = Path(output_dir or root / f"packed_{image_size}{variant}").resolve()
    if image_size <= 0 or workers <= 0 or shard_size <= 0:
        raise ValueError("image_size, workers and shard_size must be positive")
    # Only new derived caches are writable. Never target original images/splits.
    if output == root or root in output.parents and output.parts[len(root.parts)] in {"characters", "splits"}:
        raise ValueError("Packed output must be a new directory, outside characters/ and splits/")
    if output.is_dir() and not (output / "build_state.json").is_file() and not (output / "manifest.json").is_file():
        if any(path.name != "build.lock" for path in output.iterdir()):
            raise ValueError("Packed output is a nonempty unrelated directory; choose a new --output_dir")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "build.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source_paths = ["metadata.csv", "classes.json", "book_splits.json"] + [
            f"splits/fold{fold}_{split}.csv" for fold in range(5) for split in ["train", "valid"]]
        source_hashes = {name: file_sha256(root / name) for name in source_paths}
        contract = {"format_version": FORMAT_VERSION, "image_size": image_size,
                    "square_pad": square_pad, "shard_size": shard_size,
                    "preprocessing": "RGB-white-pad-PIL-bilinear-uint8",
                    "source_sha256": source_hashes}
        # Leave the old bilinear build ID unchanged so existing CE caches are reusable.
        if resample != "bilinear":
            contract.update(resample=resample,
                            preprocessing=f"RGB-{'white-pad' if square_pad else 'stretch'}-PIL-{resample}-uint8")
        build_id = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:24]
        final_path, state_path = output / "manifest.json", output / "build_state.json"
        if final_path.is_file():
            previous = json.loads(final_path.read_text())
            if previous["build_id"] != build_id:
                raise ValueError("Existing packed cache has different sources/settings; use a new --output_dir")
            for name, info in previous["files"].items():
                if (output / name).stat().st_size != info["bytes"]:
                    raise ValueError(f"Existing packed file is truncated: {name}")
            print(f"Packed cache already complete: {output}", flush=True)
            return previous
        state = json.loads(state_path.read_text()) if state_path.is_file() else {"build_id": build_id, "shards": []}
        if state["build_id"] != build_id:
            raise ValueError("Incomplete packed cache has different sources/settings; choose a new directory")
        atomic_json(state_path, state)
        classes = json.loads((root / "classes.json").read_text())
        if sorted(classes.values()) != list(range(len(classes))):
            raise ValueError("classes.json IDs must be contiguous")
        samples, lookup, books = [], {}, set()
        with (root / "metadata.csv").open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                name, label, book = row["image_path"], int(row["class_id"]), row["book_id"]
                checked_relative_path(name)
                if name in lookup or classes.get(row["unicode"]) != label or not book:
                    raise ValueError(f"Invalid/duplicate metadata: {name}")
                lookup[name] = len(samples)
                samples.append((name, label, book))
                books.add(book)
        if not samples:
            raise ValueError("metadata.csv is empty")
        books = sorted(books)
        book_lookup = {book: index for index, book in enumerate(books)}
        labels = np.array([sample[1] for sample in samples], dtype=np.int32)
        book_indices = np.array([book_lookup[sample[2]] for sample in samples], dtype=np.int16)
        arrays = {"labels.npy": labels, "book_indices.npy": book_indices}
        book_splits = json.loads((root / "book_splits.json").read_text())
        for fold in range(5):
            seen = np.zeros(len(samples), dtype=np.bool_)
            for split in ["train", "valid"]:
                indices, split_books = [], set()
                with (root / f"splits/fold{fold}_{split}.csv").open(encoding="utf-8-sig", newline="") as handle:
                    for row in csv.DictReader(handle):
                        index = lookup[row["image_path"]]
                        sample = samples[index]
                        if seen[index] or (int(row["class_id"]), row["book_id"]) != sample[1:] or classes.get(row["unicode"]) != sample[1]:
                            raise ValueError(f"Split duplicate/label/book mismatch: fold{fold}_{split}")
                        seen[index] = True
                        indices.append(index)
                        split_books.add(sample[2])
                if split_books != set(book_splits[f"fold{fold}"][split]):
                    raise ValueError(f"Book split mismatch: fold{fold}_{split}")
                arrays[f"fold{fold}_{split}.npy"] = np.array(indices, dtype=np.int32)
            if not seen.all():
                raise ValueError(f"fold{fold} does not cover every metadata row exactly once")
        del lookup
        files = {}
        for name, array in arrays.items():
            temporary = output / (name + ".part")
            with temporary.open("wb") as handle:
                np.save(handle, array, allow_pickle=False)
            os.replace(temporary, output / name)
            files[name] = {"bytes": (output / name).stat().st_size, "sha256": file_sha256(output / name)}
        print(f"Packing {len(samples):,} images, {len(books)} books, {image_size}x{image_size}; "
              f"RGB payload {len(samples) * image_size**2 * 3 / 1024**3:.2f} GiB", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as executor, tqdm(
                total=len(samples), desc="Pack character images", unit="image",
                mininterval=1.0, disable=not show_progress) as progress:
            for start in range(0, len(samples), shard_size):
                shard_number = start // shard_size
                count = min(shard_size, len(samples) - start)
                name = f"images_{shard_number:05d}.npy"
                shape = [count, image_size, image_size, 3]
                if shard_number < len(state["shards"]):
                    info = state["shards"][shard_number]
                    if (info["file"] != name or info["shape"] != shape
                            or file_sha256(output / name) != info["sha256"]):
                        raise ValueError(f"Completed shard failed verification: {name}")
                    files[name] = {"bytes": info["bytes"], "sha256": info["sha256"]}
                    progress.update(count)
                    continue
                temporary = output / (name + ".part")
                array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=tuple(shape))
                digest = hashlib.sha256()
                with temporary.open("rb") as handle:
                    digest.update(handle.read(array.offset))
                try:
                    for offset in range(0, count, 256):
                        paths = [root / sample[0] for sample in samples[start + offset:start + min(count, offset + 256)]]
                        pixels = np.stack(list(executor.map(
                            lambda path: preprocess_image(path, image_size, square_pad, resample), paths)))
                        array[offset:offset + len(pixels)] = pixels
                        digest.update(pixels.tobytes())
                        progress.update(len(pixels))
                    array.flush()
                finally:
                    del array
                with temporary.open("rb") as handle:
                    os.fsync(handle.fileno())
                os.replace(temporary, output / name)
                info = {"file": name, "shape": shape, "bytes": (output / name).stat().st_size,
                        "sha256": digest.hexdigest()}
                files[name] = {"bytes": info["bytes"], "sha256": info["sha256"]}
                state["shards"].append(info)
                atomic_json(state_path, state)
        # Metadata must not change while a long pack job runs.
        if any(file_sha256(root / name) != digest for name, digest in source_hashes.items()):
            raise ValueError("Source CSV/JSON changed during packing; no completed manifest was published")
        manifest = {**contract, "build_id": build_id, "num_samples": len(samples),
                    "num_classes": len(classes), "books": books, "shards": state["shards"], "files": files}
        atomic_json(final_path, manifest)
        print(f"Packed cache complete: {output}", flush=True)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--output_dir")
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--shard_size", type=int, default=65536)
    parser.add_argument("--stretch", action="store_true")
    parser.add_argument("--resample", choices=["bilinear", "bicubic"], default="bilinear")
    parser.add_argument("--no_progress", action="store_true")
    args = parser.parse_args()
    build(args.dataset_root, args.output_dir, args.image_size, not args.stretch,
          args.workers, args.shard_size, not args.no_progress, args.resample)


if __name__ == "__main__":
    main()
