from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote


CHAR_F1_MIN_GT_CHARS = 1


@dataclass
class CharacterStats:
    matches: int
    gt_length: int
    pred_length: int

    @property
    def precision(self) -> float:
        return rate(self.matches, self.pred_length)

    @property
    def recall(self) -> float:
        return rate(self.matches, self.gt_length)

    @property
    def f1(self) -> float:
        return rate(2 * self.matches, self.gt_length + self.pred_length)


def character_stats(reference: str, hypothesis: str) -> CharacterStats:
    """Intersect multisets: each character contributes min(GT count, pred count)."""
    matches = sum((Counter(reference) & Counter(hypothesis)).values())
    return CharacterStats(matches, len(reference), len(hypothesis))


def character_summary(rows: list[dict], prefix: str = "") -> dict[str, float | None]:
    """Macro averages and micro counts over the same nonempty GTs."""
    eligible = [row for row in rows if row["Char_F1_Eligible"]]
    field_prefix = f"{prefix.strip()}_" if prefix else ""
    summary = {
        f"{prefix}Macro Character {metric}": (
            sum(row[f"{field_prefix}Char_{metric}"] for row in eligible)
            / len(eligible)
            if eligible else None
        )
        for metric in ("Precision", "Recall", "F1")
    }
    pred_length_field = f"{field_prefix}Length" if prefix else "Pred_Length"
    # Sum per-image overlaps, so characters cannot match across images.
    pooled = CharacterStats(
        matches=sum(row[f"{field_prefix}Char_Matches"] for row in eligible),
        gt_length=sum(row["GT_Length"] for row in eligible),
        pred_length=sum(row[pred_length_field] for row in eligible),
    )
    summary.update({
        f"{prefix}Micro Character {metric}": value if eligible else None
        for metric, value in (
            ("Precision", pooled.precision),
            ("Recall", pooled.recall),
            ("F1", pooled.f1),
        )
    })
    return summary


def format_metric(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


@dataclass
class EditStats:
    substitutions: int
    deletions: int
    insertions: int
    hits: int

    @property
    def edit_distance(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def mer_denominator(self) -> int:
        return self.hits + self.edit_distance


def edit_stats(reference: str, hypothesis: str) -> EditStats:
    m, n = len(reference), len(hypothesis)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = i
    for j in range(1, n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            substitution_cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + substitution_cost,
            )

    substitutions = 0
    deletions = 0
    insertions = 0
    hits = 0
    i, j = m, n

    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and reference[i - 1] == hypothesis[j - 1]
            and dp[i][j] == dp[i - 1][j - 1]
        ):
            hits += 1
            i -= 1
            j -= 1
        elif (
            i > 0
            and j > 0
            and dp[i][j] == dp[i - 1][j - 1] + 1
        ):
            substitutions += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1

    return EditStats(
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        hits=hits,
    )


def rate(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def normalize_text(text: str) -> str:
    """Match reading a UTF-8 txt file with universal newlines, then strip()."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def text_files(directory: Path, *, encoded_names: bool = False) -> dict[str, str]:
    if not directory.is_dir():
        raise NotADirectoryError(f"Text directory not found: {directory}")
    texts = {}
    for path in sorted(directory.glob("*.txt")):
        if not path.is_file():
            continue
        page_id = unquote(path.stem) if encoded_names else path.stem
        if page_id in texts:
            raise ValueError(f"Duplicate page ID {page_id!r} in {directory}")
        texts[page_id] = read_text(path)
    if not texts:
        raise ValueError(f"No txt files found in {directory}")
    return texts


def prediction_texts(source: Path) -> dict[str, str]:
    """Prefer saved ordered text; raw predictions use predict.py's order_page."""
    if source.is_dir():
        for filename in ("reading_order.jsonl", "predictions.jsonl"):
            if (source / filename).is_file():
                return prediction_texts(source / filename)
        return text_files(source / "text" if (source / "text").is_dir() else source,
                          encoded_names=True)
    if not source.is_file():
        raise FileNotFoundError(f"Prediction input not found: {source}")
    if source.suffix.lower() not in {".jsonl", ".ndjson"}:
        raise ValueError(f"Expected predict.py output directory or JSONL file: {source}")
    summary_path = source.parent / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
        if not isinstance(summary, dict):
            raise ValueError(f"Expected a summary object: {summary_path}")
        if summary.get("stage") == "detect":
            raise ValueError("Detection-only output has no OCR text; use --stage all/classify")
    texts = {}
    order_page = None
    with source.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                page = json.loads(line)
                if not isinstance(page, dict):
                    raise ValueError("Expected a page object")
                page_id = page.get("page_id", page.get("image_id"))
                if not isinstance(page_id, str) or not page_id:
                    raise ValueError("Missing nonempty page_id/image_id")
                if page_id in texts:
                    raise ValueError(f"Duplicate page ID: {page_id!r}")
                if "text" in page or "predicted_text" in page:
                    text = page.get("text", page.get("predicted_text"))
                    if not isinstance(text, str):
                        raise ValueError("Ordered text must be a string")
                    if "predicted_text" in page and page["predicted_text"] != text:
                        raise ValueError("text and predicted_text disagree")
                    if page.get("reading_order_applied") is False:
                        raise ValueError("Text is explicitly marked as unordered")
                else:
                    if source.name == "reading_order.jsonl":
                        raise ValueError("Ordered page is missing text/predicted_text")
                    if order_page is None:
                        # Direct script execution and import-by-path both work.
                        root = str(Path(__file__).resolve().parent.parent)
                        if root not in sys.path:
                            sys.path.insert(0, root)
                        from end2end.ordering.ours import order_page
                    text = order_page(page)["text"]
                texts[page_id] = normalize_text(text)
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"{source}:{number}: {error}") from error
    if not texts:
        raise ValueError(f"No prediction pages found in {source}")
    return texts


def relative_reduction(baseline: float, value: float) -> float:
    return (baseline - value) / baseline if baseline > 0 else 0.0


def summary_csv_path(out_csv: Path) -> Path:
    return out_csv.with_name(f"{out_csv.stem}_summary{out_csv.suffix}")


def main(args: argparse.Namespace) -> None:
    gt_dir = Path(args.gt_dir)
    pred_dir = Path(args.pred_dir)
    baseline_dir = Path(args.baseline_dir) if args.baseline_dir else None
    out_csv_path = Path(args.out_csv)

    gt_texts = text_files(gt_dir)
    pred_texts = prediction_texts(pred_dir)
    missing = sorted(set(gt_texts) - set(pred_texts))
    extra = sorted(set(pred_texts) - set(gt_texts))
    common_files = sorted(set(gt_texts) & set(pred_texts))
    print(f"GT pages: {len(gt_texts)}; prediction pages: {len(pred_texts)}; matched: {len(common_files)}")
    print(f"Missing predictions: {len(missing)}; predictions without GT: {len(extra)}")
    if (missing or extra) and not getattr(args, "allow_partial", False):
        raise ValueError(
            f"Page sets differ: missing {len(missing)}, extra {len(extra)}. "
            f"Examples missing={missing[:5]}, extra={extra[:5]}. "
            "Use --allow-partial to explicitly evaluate only matched pages."
        )
    if not common_files:
        raise ValueError("No matching page IDs between GT and predictions")

    baseline_texts = {}
    if baseline_dir is not None:
        baseline_texts = prediction_texts(baseline_dir)
        missing_baselines = sorted(set(common_files) - set(baseline_texts))
        if missing_baselines:
            raise ValueError(f"Missing {len(missing_baselines)} baseline pages; examples: {missing_baselines[:5]}")
        print(f"Baseline pages: {len(baseline_texts)}")

    rows = []
    total_gt_chars = 0
    total_edit_distance = 0
    total_mer_denominator = 0
    total_baseline_edit_distance = 0
    total_baseline_mer_denominator = 0
    preference_points = 0.0

    for fname in common_files:
        gt_text = gt_texts[fname]
        pred_text = pred_texts[fname]
        stats = edit_stats(gt_text, pred_text)

        gt_length = len(gt_text)
        pred_length = len(pred_text)
        char_stats = character_stats(gt_text, pred_text)
        char_f1_eligible = gt_length >= CHAR_F1_MIN_GT_CHARS
        cer = rate(stats.edit_distance, gt_length)
        cmer = rate(stats.edit_distance, stats.mer_denominator)

        total_gt_chars += gt_length
        total_edit_distance += stats.edit_distance
        total_mer_denominator += stats.mer_denominator

        row = {
            "File": f"{fname}.txt",
            "GT_Length": gt_length,
            "Pred_Length": pred_length,
            "Edit_Distance": stats.edit_distance,
            "Substitutions": stats.substitutions,
            "Deletions": stats.deletions,
            "Insertions": stats.insertions,
            "Hits": stats.hits,
            "CER": cer,
            "cMER": cmer,
            "Char_F1_Eligible": char_f1_eligible,
            "Char_Matches": char_stats.matches,
            "Char_Precision": char_stats.precision if char_f1_eligible else None,
            "Char_Recall": char_stats.recall if char_f1_eligible else None,
            "Char_F1": char_stats.f1 if char_f1_eligible else None,
        }

        if baseline_dir is not None:
            baseline_text = baseline_texts[fname]
            baseline_stats = edit_stats(gt_text, baseline_text)
            baseline_char_stats = character_stats(gt_text, baseline_text)
            baseline_cer = rate(baseline_stats.edit_distance, gt_length)
            baseline_cmer = rate(
                baseline_stats.edit_distance,
                baseline_stats.mer_denominator,
            )
            cer_reduction = relative_reduction(baseline_cer, cer)

            if cmer < baseline_cmer:
                preference = 1.0
            elif cmer == baseline_cmer:
                preference = 0.0
            else:
                preference = -1.0

            total_baseline_edit_distance += baseline_stats.edit_distance
            total_baseline_mer_denominator += baseline_stats.mer_denominator
            preference_points += preference

            row.update(
                {
                    "Baseline_Length": len(baseline_text),
                    "Baseline_Edit_Distance": baseline_stats.edit_distance,
                    "Baseline_CER": baseline_cer,
                    "Baseline_cMER": baseline_cmer,
                    "Baseline_Char_Matches": baseline_char_stats.matches,
                    "Baseline_Char_Precision": baseline_char_stats.precision if char_f1_eligible else None,
                    "Baseline_Char_Recall": baseline_char_stats.recall if char_f1_eligible else None,
                    "Baseline_Char_F1": baseline_char_stats.f1 if char_f1_eligible else None,
                    "CER_Reduction": cer_reduction,
                    "Preference": preference,
                }
            )

        rows.append(row)
        print(
            f"{fname} | CER: {format_metric(cer)} | cMER: {cmer:.4f}"
            f" | Character F1: {format_metric(row['Char_F1'])}"
        )

    macro_cer = sum(row["CER"] for row in rows) / len(rows)
    macro_cmer = sum(row["cMER"] for row in rows) / len(rows)
    micro_cer = rate(total_edit_distance, total_gt_chars)
    micro_cmer = rate(total_edit_distance, total_mer_denominator)
    char_f1_eligible_files = sum(row["Char_F1_Eligible"] for row in rows)
    char_summary = character_summary(rows)

    summary_rows = [
        {"Metric": "GT Files", "Value": len(gt_texts)},
        {"Metric": "Prediction Files", "Value": len(pred_texts)},
        {"Metric": "Missing Prediction Files", "Value": len(missing)},
        {"Metric": "Prediction Files Without GT", "Value": len(extra)},
        {"Metric": "Partial Evaluation Allowed", "Value": getattr(args, "allow_partial", False)},
        {"Metric": "Total Files", "Value": len(common_files)},
        {"Metric": "Empty GT Files", "Value": sum(row["GT_Length"] == 0 for row in rows)},
        {"Metric": "Total GT Characters", "Value": total_gt_chars},
        {"Metric": "Total Edit Distance", "Value": total_edit_distance},
        {"Metric": "Macro CER", "Value": macro_cer},
        {"Metric": "Micro CER", "Value": micro_cer},
        {"Metric": "Macro cMER", "Value": macro_cmer},
        {"Metric": "Micro cMER", "Value": micro_cmer},
        {"Metric": "Character F1 Minimum GT Length", "Value": CHAR_F1_MIN_GT_CHARS},
        {"Metric": "Character F1 Eligible Files", "Value": char_f1_eligible_files},
        {"Metric": "Character F1 Excluded Files", "Value": len(rows) - char_f1_eligible_files},
    ]
    summary_rows.extend({"Metric": metric, "Value": value} for metric, value in char_summary.items())

    print(f"Total Files: {len(common_files)}")
    print(f"Total GT Characters: {total_gt_chars}")
    print(f"Total Edit Distance: {total_edit_distance}")
    print(f"Macro CER: {format_metric(macro_cer)}")
    print(f"Micro CER: {format_metric(micro_cer)}")
    print(f"Macro cMER: {macro_cmer:.4f}")
    print(f"Micro cMER: {micro_cmer:.4f}")
    print(f"Character F1 Eligible Files (GT >= {CHAR_F1_MIN_GT_CHARS}): {char_f1_eligible_files}")
    print(f"Character F1 Excluded Files: {len(rows) - char_f1_eligible_files}")
    for metric, value in char_summary.items():
        print(f"{metric}: {format_metric(value)}")

    if baseline_dir is not None:
        baseline_macro_cer = sum(row["Baseline_CER"] for row in rows) / len(rows)
        baseline_macro_cmer = sum(row["Baseline_cMER"] for row in rows) / len(rows)
        baseline_micro_cer = rate(total_baseline_edit_distance, total_gt_chars)
        baseline_micro_cmer = rate(
            total_baseline_edit_distance,
            total_baseline_mer_denominator,
        )
        micro_cer_reduction = relative_reduction(baseline_micro_cer, micro_cer)
        macro_cer_reduction = relative_reduction(baseline_macro_cer, macro_cer)
        micro_cmer_reduction = relative_reduction(baseline_micro_cmer, micro_cmer)
        preference_score = preference_points / len(rows)
        summary_rows.extend(
            [
                {"Metric": "Baseline Macro CER", "Value": baseline_macro_cer},
                {"Metric": "Baseline Micro CER", "Value": baseline_micro_cer},
                {"Metric": "Baseline Macro cMER", "Value": baseline_macro_cmer},
                {"Metric": "Baseline Micro cMER", "Value": baseline_micro_cmer},
                {"Metric": "Micro CER Reduction", "Value": micro_cer_reduction},
                {"Metric": "Macro CER Reduction", "Value": macro_cer_reduction},
                {"Metric": "Micro cMER Reduction", "Value": micro_cmer_reduction},
                {"Metric": "Preference Score", "Value": preference_score},
            ]
        )
        baseline_char_summary = character_summary(rows, prefix="Baseline ")
        summary_rows.extend(
            {"Metric": metric, "Value": value}
            for metric, value in baseline_char_summary.items()
        )
        print(f"Baseline Macro CER: {format_metric(baseline_macro_cer)}")
        print(f"Baseline Micro CER: {format_metric(baseline_micro_cer)}")
        print(f"Baseline Macro cMER: {baseline_macro_cmer:.4f}")
        print(f"Baseline Micro cMER: {baseline_micro_cmer:.4f}")
        for metric, value in baseline_char_summary.items():
            print(f"{metric}: {format_metric(value)}")
        print(f"Macro CER Reduction: {format_metric(macro_cer_reduction)}")
        print(f"Micro CER Reduction: {format_metric(micro_cer_reduction)}")
        print(f"Micro cMER Reduction: {format_metric(micro_cmer_reduction)}")
        print(f"Preference Score: {preference_score:.4f}")

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    out_summary_csv_path = summary_csv_path(out_csv_path)
    with out_summary_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["Metric", "Value"])
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nSaved CSV: {out_csv_path}")
    print(f"Saved summary CSV: {out_summary_csv_path}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--gt-dir", "--gt_dir", dest="gt_dir", type=Path,
                        default=Path(__file__).resolve().parent / "dataset/gt",
                        help="Ground-truth txt directory (default: dataset/gt beside this script)")
    parser.add_argument("--input", "--pred-dir", "--pred_dir", dest="pred_dir", type=Path, required=True,
                        help="predict.py output directory, reading_order.jsonl, predictions.jsonl, or text/")
    parser.add_argument("--out-csv", "--out_csv", dest="out_csv", type=Path, required=True,
                        help="Per-page CSV; also writes <stem>_summary<suffix>")
    parser.add_argument("--baseline-dir", "--baseline_dir", dest="baseline_dir", type=Path,
                        help="Optional baseline input, supporting the same formats as --input")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Evaluate the intersection of GT/prediction page IDs and report coverage")
    return parser.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
