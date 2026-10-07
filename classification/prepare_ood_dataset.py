"""Prepare one OOD test CSV with the checkpoint's class IDs; keep every sample."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


BASE_DIR = Path(__file__).absolute().parent


def load_classes(path):
    with Path(path).open(encoding="utf-8") as handle:
        classes = json.load(handle)
    if (not isinstance(classes, dict) or not classes
            or any(type(value) is not int for value in classes.values())
            or sorted(classes.values()) != list(range(len(classes)))):
        raise ValueError("Class mapping must contain consecutive integer IDs starting at zero")
    return classes


def mapping_sha256(classes):
    return hashlib.sha256(json.dumps(classes, sort_keys=True).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_dataset(dataset_root, classes, verify_images=False):
    root = Path(dataset_root)
    source = root / "labels.csv"
    report_path = root / "ood_report.json"
    source_hash = file_sha256(source)
    class_hash = mapping_sha256(classes)
    destinations = [root / "metadata.csv", root / "splits/test.csv"]
    outputs = [*destinations, root / "classes.json"]
    if report_path.is_file() and all(path.is_file() for path in outputs):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if (report.get("format_version") == 2
                and report.get("labels_sha256") == source_hash
                and report.get("classes_sha256") == class_hash
                and load_classes(root / "classes.json") == classes
                and (not verify_images or report.get("all_image_paths_verified"))
                and report.get("output_sha256") == {
                    str(path.relative_to(root)): file_sha256(path) for path in destinations}):
            return report

    (root / "splits").mkdir(exist_ok=True)
    temporary = [p.with_name(p.name + f".{os.getpid()}.tmp") for p in destinations]
    class_counts = Counter()
    seen = set()
    handles = []
    try:
        with source.open(encoding="utf-8-sig", newline="") as source_handle:
            reader = csv.DictReader(source_handle)
            if not {"image_path", "unicode"}.issubset(reader.fieldnames or []):
                raise ValueError("labels.csv requires image_path and unicode columns")
            fields = list(reader.fieldnames)
            if "class_id" not in fields:
                fields.append("class_id")
            for path in temporary:
                handles.append(path.open("w", encoding="utf-8", newline=""))
            writers = [csv.DictWriter(handle, fieldnames=fields) for handle in handles]
            for writer in writers:
                writer.writeheader()
            for line, row in enumerate(reader, start=2):
                relative = row["image_path"]
                path = Path(relative)
                if not relative or path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Invalid relative image path at line {line}: {relative}")
                if relative in seen:
                    raise ValueError(f"Duplicate image path at line {line}: {relative}")
                seen.add(relative)
                label = row["unicode"]
                if not label:
                    raise ValueError(f"Missing unicode at line {line}")
                if verify_images and not (root / path).is_file():
                    raise FileNotFoundError(root / path)
                row["class_id"] = classes.get(label, -1)
                class_counts[label] += 1
                for writer in writers:
                    writer.writerow(row)
        if not class_counts:
            raise ValueError("Empty OOD dataset")
        for handle in handles:
            handle.close()
        for temp, destination in zip(temporary, destinations):
            os.replace(temp, destination)
        write_json(root / "classes.json", classes)
        report = {
            "format_version": 2,
            "labels_sha256": source_hash,
            "classes_sha256": class_hash,
            "num_model_classes": len(classes),
            "total_samples": sum(class_counts.values()),
            "total_classes": len(class_counts),
            "unmapped_class_id": -1,
            "evaluation_protocol": "all_samples",
            "all_image_paths_verified": verify_images,
            "output_sha256": {str(path.relative_to(root)): file_sha256(path)
                              for path in destinations},
        }
        write_json(report_path, report)
        return report
    finally:
        for handle in handles:
            handle.close()
        for temp in temporary:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset_root", type=Path, default=BASE_DIR / "dataset_ood")
    parser.add_argument("--classes_json", type=Path, default=BASE_DIR / "dataset/classes.json")
    parser.add_argument("--verify_images", action="store_true",
                        help="Check every image path exists; can be slow on network storage.")
    args = parser.parse_args()
    report = prepare_dataset(args.dataset_root, load_classes(args.classes_json), args.verify_images)
    print(f"Prepared {report['total_samples']:,} samples in one test CSV")
    print(f"Test CSV: {args.dataset_root / 'splits/test.csv'}")


if __name__ == "__main__":
    main()
