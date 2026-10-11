"""只读原始分类数据，将 ID train/valid 和 OOD 标签合并为最终训练输入。"""

import csv
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path


def canonical_unicode(label):
    """只规范编码写法，不做 NFKC/NFC，避免合并不同字符。支持补充平面。"""
    if not isinstance(label, str) or not label:
        raise ValueError(f"无效 Unicode：{label!r}")
    if len(label) == 1:
        codepoint = ord(label)
    else:
        match = re.fullmatch(r"U\+([0-9A-Fa-f]{4,6})", label.strip(), re.IGNORECASE)
        if not match:
            raise ValueError(f"无效 Unicode：{label!r}")
        codepoint = int(match[1], 16)
    if codepoint > 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
        raise ValueError(f"无效 Unicode 标量：{label!r}")
    return f"U+{codepoint:04X}"


def load_classes(path):
    classes = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(classes, dict) or not classes
            or any(type(value) is not int for value in classes.values())
            or sorted(classes.values()) != list(range(len(classes)))):
        raise ValueError(f"类别编号必须从 0 开始连续且唯一：{path}")
    for label in classes:
        if canonical_unicode(label) != label:
            raise ValueError(f"原映射的键必须采用规范 U+XXXX 写法：{label!r}")
    return classes


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"image_path", "unicode"}.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV 缺少 image_path/unicode：{path}")
        for line, row in enumerate(reader, 2):
            image = row["image_path"]
            relative = Path(image)
            if not image or relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"图片必须采用数据集内的相对路径：{path}:{line}: {image!r}")
            row["image_path"] = relative.as_posix()
            row["unicode"] = canonical_unicode(row["unicode"])
            if row.get("char") and canonical_unicode(row["char"]) != row["unicode"]:
                raise ValueError(f"char 与 unicode 不一致：{path}:{line}")
            yield row


def prepare_data(dataset_root, ood_root, output_dir, verify_images=False):
    root, ood, output = (Path(path).resolve() for path in (dataset_root, ood_root, output_dir))
    for source in (root, ood):
        if output == source or source in output.parents:
            raise ValueError("输出目录不能位于原始 dataset/dataset_ood 内。")
    classes = load_classes(root / "classes.json")
    old_classes = classes.copy()
    ood_mapping = ood / "classes.json"
    if ood_mapping.exists():
        ood_classes = load_classes(ood_mapping)
        # OOD 可以使用另一套编号；交叉检查后仍统一按 Unicode 重映射。
    else:
        ood_classes = old_classes

    metadata = {}
    id_counts, ood_counts = Counter(), Counter()
    metadata_csv = root / "metadata.csv"
    for row in rows(metadata_csv):
        path, label = row["image_path"], row["unicode"]
        class_id = int(row["class_id"])
        if old_classes.get(label) != class_id or path in metadata:
            raise ValueError(f"ID metadata 中的映射错误或图片重复：{path}")
        metadata[path] = (class_id, row.get("book_id", ""))
        id_counts[label] += 1
    if not metadata:
        raise ValueError("ID 数据为空。")

    # 必须读原始 labels.csv：OOD 的旧 metadata/test.csv 含 -1，不能用于 CE。
    labels_csv = ood / "labels.csv"
    seen_ood = set()
    for row in rows(labels_csv):
        path, label = row["image_path"], row["unicode"]
        if path in seen_ood:
            raise ValueError(f"OOD 图片重复：{path}")
        if row.get("class_id") not in (None, ""):
            if int(row["class_id"]) != ood_classes.get(label, -1):
                raise ValueError(f"OOD 原编号与其 classes.json 不一致：{path}")
        seen_ood.add(path)
        ood_counts[label] += 1
    if not seen_ood:
        raise ValueError("OOD 数据为空。")
    del seen_ood

    new_labels = sorted(set(ood_counts) - set(old_classes), key=lambda label: int(label[2:], 16))
    for label in new_labels:
        classes[label] = len(classes)

    output.mkdir(parents=True, exist_ok=True)
    destinations = [output / "id_train_all.csv", output / "ood_train_all.csv"]
    temporary = [path.with_name(path.name + f".{os.getpid()}.tmp") for path in destinations]
    fields = ["image_path", "unicode", "class_id", "book_id"]
    split_counts = {}
    try:
        with temporary[0].open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for split in ("train", "valid"):
                count = 0
                split_csv = root / f"splits/fold0_{split}.csv"
                for row in rows(split_csv):
                    path, label = row["image_path"], row["unicode"]
                    expected = metadata.pop(path, None)
                    value = (int(row["class_id"]), row.get("book_id", ""))
                    if expected != value or old_classes.get(label) != value[0]:
                        raise ValueError(f"ID 划分遗漏/重复，或标签与 metadata 不一致：{split_csv}: {path}")
                    if verify_images and not (root / path).is_file():
                        raise FileNotFoundError(root / path)
                    writer.writerow({key: row.get(key, "") for key in fields})
                    count += 1
                split_counts[split] = count
        if metadata:
            raise ValueError(f"train+valid 未覆盖 metadata 的 {len(metadata)} 张图片。")
        with temporary[1].open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows(labels_csv):
                path, label = row["image_path"], row["unicode"]
                if verify_images and not (ood / path).is_file():
                    raise FileNotFoundError(ood / path)
                writer.writerow({"image_path": path, "unicode": label,
                                 "class_id": classes[label], "book_id": row.get("book_id", "")})
        for temp, destination in zip(temporary, destinations):
            os.replace(temp, destination)
    finally:
        for temp in temporary:
            temp.unlink(missing_ok=True)

    class_hash = hashlib.sha256(json.dumps(classes, sort_keys=True).encode()).hexdigest()
    report = {
        "dataset_root": str(root), "ood_root": str(ood),
        "id_train_samples": split_counts["train"], "id_valid_samples": split_counts["valid"],
        "id_samples": sum(id_counts.values()), "ood_samples": sum(ood_counts.values()),
        "total_samples": sum(id_counts.values()) + sum(ood_counts.values()),
        "original_num_classes": len(old_classes), "ood_num_classes": len(ood_counts),
        "new_ood_classes": len(new_labels), "new_ood_samples": sum(ood_counts[k] for k in new_labels),
        "num_classes": len(classes), "original_class_ids_preserved": True,
        "classes_sha256": class_hash, "all_image_paths_verified": verify_images,
        "source_sha256": {str(path): sha256(path) for path in (
            root / "classes.json", metadata_csv, root / "splits/fold0_train.csv",
            root / "splits/fold0_valid.csv", labels_csv)},
        "validation": "disabled; original train, valid and all OOD samples are training data",
    }
    write_json(output / "classes.json", classes)
    write_json(output / "index_to_unicode.json", sorted(classes, key=classes.__getitem__))
    write_json(output / "class_counts.json", {
        label: {"class_id": classes[label], "id_samples": id_counts[label], "ood_samples": ood_counts[label]}
        for label in classes})
    write_json(output / "new_unicode_classes.json", {
        label: {"class_id": classes[label], "samples": ood_counts[label]} for label in new_labels})
    write_json(output / "data_report.json", report)
    print(f"ID train={split_counts['train']:,}，valid={split_counts['valid']:,}；OOD={report['ood_samples']:,}", flush=True)
    print(f"全量训练={report['total_samples']:,}；类别 {len(old_classes):,} + {len(new_labels):,} = {len(classes):,}", flush=True)
    return classes, report
