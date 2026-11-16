from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent.parent


@dataclass
class Vocabulary:
    name: str
    characters: set[str]
    sources: list[Path]
    details: dict


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("PyYAML is required. Install it with: python -m pip install pyyaml") from exc
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return data


def special_token_contents(value) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return set().union(*(special_token_contents(item) for item in value))
    if isinstance(value, dict):
        if "content" in value:
            return {value["content"]}
        return set().union(*(special_token_contents(item) for item in value.values()))
    return set()


def load_ndl_cli(source: Path) -> Vocabulary:
    source = source.expanduser().resolve()
    sources = []
    config_path = source / "config.yml" if source.is_dir() else source
    if config_path.suffix.lower() in {".yaml", ".yml"} and config_path.is_file():
        config = read_yaml(config_path)
        tokenizer = Path(config["text_kotenseki_recognition"]["saved_tokenize_model"])
        source = tokenizer if tokenizer.is_absolute() else config_path.parent / tokenizer
        sources.append(config_path)
    tokenizer_path = source / "tokenizer.json" if source.is_dir() else source
    tokenizer_path = tokenizer_path.resolve()
    data = read_json(tokenizer_path)
    sources.append(tokenizer_path)

    # These local models use single-character WordPiece tokens concatenated
    # without a continuation prefix. Refuse other tokenizer formats instead of
    # silently treating BPE/subword pieces as directly supported characters.
    model = data["model"]
    decoder = data.get("decoder", {})
    if (model.get("type") != "WordPiece" or decoder.get("type") != "WordPiece"
            or decoder.get("prefix") != ""):
        raise ValueError(f"Expected a character WordPiece tokenizer with empty decoder prefix: {tokenizer_path}")
    tokens = dict(model["vocab"])
    special = set()
    for item in data.get("added_tokens", []):
        tokens[item["content"]] = item["id"]
        if item.get("special"):
            special.add(item["content"])
    if model.get("unk_token"):
        special.add(model["unk_token"])
    special_path = tokenizer_path.parent / "special_tokens_map.json"
    if special_path.is_file():
        special.update(special_token_contents(read_json(special_path)))
        sources.append(special_path)

    characters = set()
    excluded = []
    for token in tokens:
        if token in special or re.fullmatch(r"<unused\d+>", token):
            excluded.append(token)
        elif len(token) == 1:
            characters.add(token)
        else:
            raise ValueError(f"Unexpected non-character token {token!r} in {tokenizer_path}")
    return Vocabulary("NDL", characters, sources, {
        "tokenizer_entry_count_including_added_tokens": len(tokens),
        "excluded_tokens": sorted(excluded),
    })


def load_ndl_lite(source: Path) -> Vocabulary:
    source = source.expanduser().resolve()
    path = source / "src/config/NDLmoji.yaml" if source.is_dir() else source
    charset = read_yaml(path)["model"]["charset_train"]
    if not isinstance(charset, (str, list)):
        raise ValueError(f"charset_train must be a string or list of characters: {path}")
    if any(not isinstance(char, str) or len(char) != 1 for char in charset):
        raise ValueError(f"charset_train contains a non-character entry: {path}")
    counts = Counter(charset)
    return Vocabulary("NDL-Lite", set(counts), [path], {
        "character_mapping_entry_count": len(charset),
        "duplicate_characters": {char: count for char, count in counts.items() if count > 1},
    })


def load_classifiers(source: Path) -> list[Vocabulary]:
    source = source.expanduser().resolve()
    if not source.exists():
        raise ValueError(f"Classification model path does not exist: {source}")
    paths = sorted(source.rglob("config.json")) if source.is_dir() else [source]
    results = []
    for path in paths:
        config = read_json(path)
        labels = config.get("labels")
        if labels is None:
            continue
        if not isinstance(labels, list) or not labels:
            raise ValueError(f"Expected a nonempty labels list: {path}")
        if any(not isinstance(label, str) or len(label) != 1 for label in labels):
            raise ValueError(f"Expected single-character classifier labels: {path}")
        counts = Counter(labels)
        model_name = str(path.parent.relative_to(source)) if source.is_dir() else path.parent.name
        if model_name == ".":
            model_name = source.name
        results.append(Vocabulary(f"RG-KCR/{model_name}", set(counts), [path], {
            "classifier_label_entry_count": len(labels),
            "duplicate_characters": {char: count for char, count in counts.items() if count > 1},
        }))
    if not results:
        raise ValueError(f"No config.json containing classifier labels found under: {source}")
    return results


def load_ours(source: Path) -> Vocabulary:
    source = source.expanduser().resolve()
    path = source / "classes.json" if source.is_dir() else source
    data = read_json(path)
    classes = data.get("classes", data) if isinstance(data, dict) else data
    if (not isinstance(classes, dict) or not classes
            or any(type(index) is not int for index in classes.values())
            or sorted(classes.values()) != list(range(len(classes)))):
        raise ValueError(f"Expected a nonempty Unicode mapping with contiguous class indices: {path}")
    labels = sorted(classes, key=classes.__getitem__)
    characters = set()
    for label in labels:
        if not isinstance(label, str) or not re.fullmatch(r"U\+[0-9A-F]{4,6}", label):
            raise ValueError(f"Expected a canonical Unicode class label, got {label!r}: {path}")
        number = int(label[2:], 16)
        if number > 0x10FFFF or 0xD800 <= number <= 0xDFFF:
            raise ValueError(f"Invalid Unicode scalar class {label!r}: {path}")
        characters.add(chr(number))
    if len(characters) != len(labels):
        raise ValueError(f"Multiple class labels map to the same Unicode character: {path}")
    digest = hashlib.sha256(json.dumps(classes, sort_keys=True).encode()).hexdigest()
    if "classes" in data:
        if data.get("num_classes", len(classes)) != len(classes):
            raise ValueError(f"num_classes disagrees with the class mapping: {path}")
        if data.get("classes_sha256", digest) != digest:
            raise ValueError(f"Class mapping checksum is inconsistent: {path}")
        if data.get("index_to_unicode", labels) != labels:
            raise ValueError(f"Forward and reverse class mappings are inconsistent: {path}")
    sources = [path]
    reverse_path = path.parent / "index_to_unicode.json"
    if path.name == "classes.json" and reverse_path.is_file():
        if read_json(reverse_path) != labels:
            raise ValueError(f"Forward and reverse class mappings are inconsistent: {reverse_path}")
        sources.append(reverse_path)
    return Vocabulary("KU2OCR", characters, sources, {
        "classifier_label_entry_count": len(classes),
        "label_format": "U+XXXX Unicode scalar values",
        "classes_sha256": digest,
    })


def read_gt(directory: Path, recursive: bool, exclude_whitespace: bool) -> tuple[list[Path], Counter]:
    if not directory.is_dir():
        raise ValueError(f"GT directory does not exist: {directory}")
    files = sorted(directory.rglob("*.txt") if recursive else directory.glob("*.txt"))
    if not files:
        raise ValueError(f"No GT .txt files found in: {directory}")
    counts = Counter()
    for path in files:
        # Match evaluate.py: UTF-8, universal newline handling, then strip().
        text = path.read_text(encoding="utf-8").strip()
        counts.update(char for char in text if not exclude_whitespace or not char.isspace())
    if not counts:
        raise ValueError("GT contains no characters after preprocessing; coverage is undefined.")
    return files, counts


def coverage(counts: Counter, supported: set[str]) -> dict:
    gt_classes = set(counts)
    matched = gt_classes & supported
    gt_instances = sum(counts.values())
    if not gt_classes or not gt_instances:
        raise ValueError("Coverage is undefined for empty GT.")
    supported_instances = sum(counts[char] for char in matched)
    return {
        "Model_Supported_Class_Count": len(supported),
        "GT_Class_Count": len(gt_classes),
        "Supported_GT_Class_Count": len(matched),
        "Unsupported_GT_Class_Count": len(gt_classes - supported),
        "Class_Coverage_Percent": len(matched) / len(gt_classes) * 100,
        "GT_Character_Count": gt_instances,
        "Supported_GT_Character_Count": supported_instances,
        "Unsupported_GT_Character_Count": gt_instances - supported_instances,
        "Character_Coverage_Percent": supported_instances / gt_instances * 100,
    }


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(args: argparse.Namespace) -> None:
    gt_dir = args.gt_dir.expanduser().resolve()
    gt_files, counts = read_gt(gt_dir, args.recursive, args.exclude_whitespace)
    models = [load_ndl_lite(args.ndl_lite), load_ndl_cli(args.ndl_cli)]
    models.extend(load_classifiers(args.classification_models))
    models.append(load_ours(args.ours))
    summary = []
    unsupported = []
    inventories = []
    for model in models:
        supported = {char for char in model.characters if not args.exclude_whitespace or not char.isspace()}
        stats = coverage(counts, supported)
        summary.append({"Model": model.name, "GT_File_Count": len(gt_files), **stats})
        for char in sorted(set(counts) - supported, key=lambda char: (-counts[char], ord(char))):
            unsupported.append({
                "Model": model.name, "Character": char,
                "Codepoint": f"U+{ord(char):04X}", "GT_Count": counts[char],
            })
        inventories.append({
            "model": model.name,
            "source_paths": [str(path) for path in model.sources],
            "source_details": model.details,
            "distinct_source_character_count": len(model.characters),
            "evaluated_supported_character_count": len(supported),
            "supported_characters": sorted(supported),
        })
        print(f"{model.name}: supported classes={len(supported):,}, "
              f"Class Coverage={stats['Class_Coverage_Percent']:.4f}% "
              f"({stats['Supported_GT_Class_Count']:,}/{stats['GT_Class_Count']:,}), "
              f"Character Coverage={stats['Character_Coverage_Percent']:.4f}% "
              f"({stats['Supported_GT_Character_Count']:,}/{stats['GT_Character_Count']:,})")

    output = args.output_dir.expanduser().resolve()
    # Keep generated artifacts out of GT, including recursive GT scans.
    if output == gt_dir or gt_dir in output.parents:
        raise ValueError("Output directory must be outside the GT directory.")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "coverage_summary.csv", list(summary[0]), summary)
    write_csv(output / "unsupported_characters.csv", ["Model", "Character", "Codepoint", "GT_Count"], unsupported)
    report = {
        "gt_directory": str(gt_dir),
        "gt_files": [str(path.relative_to(gt_dir)) for path in gt_files],
        "preprocessing": {
            "encoding": "utf-8", "strip_each_file": True,
            "exclude_whitespace": args.exclude_whitespace,
            "unicode_normalization": None, "count_unit": "Unicode code point",
        },
        "summary": summary,
        "models": inventories,
    }
    (output / "coverage_details.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"GT files: {len(gt_files):,}; results saved to: {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt-dir", "--gt_dir", type=Path, default=SCRIPT_DIR / "dataset/gt",
                        help="GT directory; reads *.txt (default: dataset/gt beside this script).")
    parser.add_argument("--ndl-cli", type=Path, default=DATA_DIR / "ndlkotenocr_cli",
                        help="NDL repository root, config.yml, tokenizer directory, or tokenizer.json.")
    parser.add_argument("--ndl-lite", type=Path, default=DATA_DIR / "ndlkotenocr-lite",
                        help="Lite repository root or recognition charset YAML (uses charset_train).")
    parser.add_argument("--classification-models", type=Path,
                        default=DATA_DIR / "RG-KCR_ver3/classification/models",
                        help="Models directory, model directory, or config.json; searches labels dynamically.")
    parser.add_argument("--ours", type=Path, default=SCRIPT_DIR / "classification",
                        help="KU2OCR classification directory, classes.json, or model config.json with classes.")
    parser.add_argument("--output-dir", "--output_dir", type=Path, default=SCRIPT_DIR / "coverage_results")
    parser.add_argument("--recursive", action="store_true", help="Include GT .txt files in subdirectories.")
    parser.add_argument("--exclude-whitespace", action="store_true",
                        help="Exclude all whitespace from GT and support sets; default only strips file boundaries.")
    return parser


if __name__ == "__main__":
    parser = build_parser()
    try:
        main(parser.parse_args())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Error: {exc}\n")

