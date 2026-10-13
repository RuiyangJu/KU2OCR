"""Order vertical text by median-x columns, then top to bottom.

This is a geometry-only clustering baseline, not the paper's Adaptive-Rules
algorithm. It supports legacy classification JSON lists and canonical ordering
annotations. IDs are output metadata; GT reading_order is never used to sort.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory


def _text_label(value) -> str:
    # Legacy classifiers store top-k predictions; other producers store a string.
    if isinstance(value, list):
        if not value:
            raise ValueError("char predictions must not be empty")
        value = value[0]
    if not isinstance(value, str) or not value:
        raise ValueError("Character label must be a nonempty string")
    if any(0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise ValueError("Character label contains a Unicode surrogate")
    if value.upper().startswith("U+"):
        if not re.fullmatch(r"U\+[0-9A-Fa-f]{4,6}", value, re.IGNORECASE):
            raise ValueError(f"Invalid Unicode label: {value!r}")
        codepoint = int(value[2:], 16)
        if codepoint > 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
            raise ValueError(f"Invalid Unicode code point: {value!r}")
        return chr(codepoint)
    return value


def _rows(data, page_id):
    canonical = isinstance(data, dict) and "instances" in data
    if canonical:
        if data.get("bbox_format", "xywh") != "xywh":
            raise ValueError('Canonical bbox_format must be "xywh"')
        if data.get("coordinate_space", "original_pixels") != "original_pixels":
            raise ValueError("Canonical boxes must use original pixel coordinates")
        items = data["instances"]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("Expected a classification JSON list or an instances annotation")
    if not isinstance(items, list):
        raise ValueError("instances must be a list")
    rows, seen = [], set()
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Item {index} must be an object")
        box = item.get("bbox")
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       for v in box)):
            raise ValueError(f"Item {index}: bbox must contain four numbers (x,y,w,h)")
        try:
            x, y, w, h = map(float, box)
        except (ValueError, OverflowError) as error:
            raise ValueError(f"Item {index}: bbox numbers are outside the finite coordinate range") from error
        cx, cy = x + w / 2, y + h / 2
        if not all(math.isfinite(v) for v in (x, y, w, h, cx, cy)) or w <= 0 or h <= 0:
            raise ValueError(f"Item {index}: bbox must be finite with positive w and h")
        char = _text_label(item.get("unicode") if canonical else item.get("char"))
        identifier = item.get("instance_id", item.get("character_id"))
        if identifier is None and not canonical:
            # These identify predictions only; they do not imply a match to GT IDs.
            identifier = f"{page_id}:prediction:{index}"
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"Item {index}: missing or invalid instance ID")
        if identifier in seen:
            raise ValueError(f"Duplicate instance ID: {identifier}")
        seen.add(identifier)
        rows.append(dict(id=identifier, char=char, x=x, y=y, w=w, h=h, cx=cx, cy=cy))
    return rows


def _geometry_key(row):
    # Ties must not depend on a GT-derived ID, character label or input order.
    # Exact duplicate geometry cannot be disambiguated by geometry alone.
    return (row["cy"], -row["cx"], row["y"], row["x"], row["w"], row["h"])


def _check_factor(column_factor):
    try:
        valid = (not isinstance(column_factor, bool) and isinstance(column_factor, (int, float))
                 and math.isfinite(column_factor) and column_factor > 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("column_factor must be finite and positive")


def _median_center(items):
    centers = sorted(item["cx"] for item in items)
    middle = len(centers) // 2
    if len(centers) % 2:
        return centers[middle]
    lower, upper = centers[middle - 1:middle + 1]
    # Same-sign centers have a finite difference; opposite signs have a
    # finite sum. Avoid the overflowing (lower + upper) / 2 midpoint.
    if lower >= 0 or upper <= 0:
        return lower + (upper - lower) / 2
    return (lower + upper) / 2


def order_rows(rows, column_factor=0.8):
    _check_factor(column_factor)
    if not rows:
        return []
    largest_width = max(row["w"] for row in rows)
    avg_w = largest_width * (math.fsum(row["w"] / largest_width for row in rows) / len(rows))
    column_thresh = avg_w * column_factor
    if not math.isfinite(column_thresh):
        raise ValueError("Column threshold is not finite")
    columns = []
    for row in sorted(rows, key=lambda r: (-r["cx"], _geometry_key(r))):
        matched = min(columns, key=lambda c: abs(row["cx"] - c["median_cx"]), default=None)
        if matched is not None and abs(row["cx"] - matched["median_cx"]) <= column_thresh:
            matched["items"].append(row)
            matched["median_cx"] = _median_center(matched["items"])
        else:
            columns.append({"median_cx": row["cx"], "items": [row]})
    columns.sort(key=lambda c: c["median_cx"], reverse=True)
    return [row for column in columns for row in sorted(column["items"], key=_geometry_key)]


def json_to_order(json_path: Path, column_factor=0.8) -> dict:
    path = Path(json_path)
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            data = json.load(stream)
        page_id = data.get("page_id", path.stem) if isinstance(data, dict) else path.stem
        if not isinstance(page_id, str) or not page_id:
            raise ValueError("page_id must be a nonempty string")
        ordered = order_rows(_rows(data, page_id), column_factor)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{path}: {error}") from error
    result = {"page_id": page_id, "method": "median_columns",
              "predicted_order": [row["id"] for row in ordered],
              "text": "".join(row["char"] for row in ordered)}
    if isinstance(data, dict) and "book_id" in data:
        result["book_id"] = data["book_id"]
    return result


def json_to_text(json_path: Path, column_factor=0.8) -> str:
    """Backward-compatible text wrapper; use json_to_order to retain identity."""
    return json_to_order(json_path, column_factor)["text"]


def _find_dataset_root(source):
    return next((parent for parent in (source, *source.parents)
                 if (parent / "annotations").is_dir() and (parent / "manifest.csv").is_file()), None)


def _input_paths(source, dataset_root=None):
    source = Path(source).resolve()
    if source.is_dir():
        directory = source / "annotations" if (source / "annotations").is_dir() else source
        paths = sorted(directory.glob("*.json"))
    elif source.suffix.lower() == ".json":
        paths = [source]
    elif source.suffix.lower() in (".txt", ".csv"):
        if dataset_root is not None:
            root = Path(dataset_root).resolve()
        else:
            root = _find_dataset_root(source) or source.parent
        with source.open(encoding="utf-8-sig", newline="") as stream:
            if source.suffix.lower() == ".txt":
                entries = [line.strip() for line in stream if line.strip()]
            else:
                reader = csv.DictReader(stream)
                if "annotation_path" not in (reader.fieldnames or []):
                    raise ValueError("Manifest requires annotation_path")
                entries = [row["annotation_path"] for row in reader]
                if any(not entry for entry in entries):
                    raise ValueError("Empty annotation_path in manifest")
        paths = [(root / entry).resolve() for entry in entries]
    else:
        raise ValueError(f"Unsupported input: {source}")
    paths = [path.resolve() for path in paths]
    if not paths:
        raise ValueError(f"No annotation JSON files found in: {source}")
    if len(set(paths)) != len(paths):
        raise ValueError("Input contains duplicate annotation paths")
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError("Input contains duplicate output filenames")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def main(args):
    source = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    paths = _input_paths(source, getattr(args, "dataset_root", None))
    factor = getattr(args, "column_factor", 0.8)
    _check_factor(factor)
    order_output = Path(getattr(args, "order_output", None) or output_dir / "reading_order.jsonl").resolve()
    text_paths = [output_dir / f"{path.stem}.txt" for path in paths]
    protected = {source, *paths}
    # Resolve symlinks and check inode identity to cover existing hard links.
    protected_inodes = {(path.stat().st_dev, path.stat().st_ino) for path in protected}
    canonical_root = _find_dataset_root(source)
    if canonical_root is None and getattr(args, "dataset_root", None):
        canonical_root = _find_dataset_root(Path(args.dataset_root).resolve())
    for output in (order_output, *text_paths):
        resolved = output.resolve()
        same_inode = output.exists() and (output.stat().st_dev, output.stat().st_ino) in protected_inodes
        dataset_file = canonical_root is not None and output.exists() and canonical_root in resolved.parents
        if resolved in protected or same_inode or dataset_file:
            raise ValueError("Output must not overwrite input files or dataset metadata")
    if order_output in {path.resolve() for path in text_paths}:
        raise ValueError("Order output must differ from text output files")
    outputs = (order_output, *text_paths)
    directories = (output_dir, order_output.parent)
    for output in outputs:
        if output.is_dir() or any(output == directory or output in directory.parents
                                  for directory in directories):
            raise ValueError("Output file paths must not conflict with output directories")
    output_dir.mkdir(parents=True, exist_ok=True)
    order_output.parent.mkdir(parents=True, exist_ok=True)
    # Validate and write temporary files first. Bad later pages must not truncate
    # an existing JSONL or leave a mixture of old and new per-page text outputs.
    with TemporaryDirectory(prefix=".adacc-text-", dir=output_dir) as text_temp, \
            TemporaryDirectory(prefix=".adacc-order-", dir=order_output.parent) as order_temp:
        staged_order = Path(order_temp) / "reading_order.jsonl"
        seen_pages, counts = set(), []
        with staged_order.open("w", encoding="utf-8") as stream:
            for json_path, txt_path in zip(paths, text_paths):
                result = json_to_order(json_path, factor)
                if result["page_id"] in seen_pages:
                    raise ValueError(f"Duplicate page_id: {result['page_id']}")
                seen_pages.add(result["page_id"])
                (Path(text_temp) / txt_path.name).write_text(result["text"], encoding="utf-8")
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                counts.append(len(result["predicted_order"]))
        for txt_path, count in zip(text_paths, counts):
            (Path(text_temp) / txt_path.name).replace(txt_path)
            print(f"Saved: {txt_path} | Instances: {count}")
        staged_order.replace(order_output)
    print(f"Saved instance orders: {order_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", "--input-dir", "--input", required=True,
                        help="Classification/annotation directory, dataset root, JSON, manifest CSV or fold TXT")
    parser.add_argument("--output_dir", "--output-dir", required=True,
                        help="Directory to save ordered text files")
    parser.add_argument("--dataset-root", help="Root for paths in manifest/fold files (normally inferred)")
    parser.add_argument("--column-factor", type=float, default=0.8,
                        help="Mean-width multiplier for median-column clustering (default: 0.8)")
    parser.add_argument("--order-output", help="Instance-order JSONL (default: output_dir/reading_order.jsonl)")
    main(parser.parse_args())
