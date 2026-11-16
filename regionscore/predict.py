import argparse
import csv
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from data import FILL, normalize, read_rgb, tile_starts
from geometry import (CHARACTER_SPLIT_VERSION, COUNT_PEAK_DEFAULTS,
                      PUNCTUATION_SYMBOLS, TRANSCRIPTION_POLICY_VERSION,
                      bounded_xywh, character_boxes, page_boxes,
                      is_transcription_punctuation, transcription_characters, transcription_units, unicode_label,
                      unique_lines, yolo_row)
from model import RegionNet
from pseudo_quality import (QUALITY_VERSION, trusted_line, supervision_mask,
                            validate_quality_settings)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_bool(value):
    if isinstance(value, bool):
        return value
    if value in ("true", "True", 1):
        return True
    if value in ("false", "False", 0):
        return False
    raise ValueError("invalid_orientation_flag")


class Predictor:
    def __init__(self, model, device, settings):
        self.model, self.device, self.settings = model.eval(), device, settings

    @torch.inference_mode()
    def heatmap(self, image, vertical):
        cfg = self.settings
        height, width = image.shape[:2]
        scale = cfg["line_short_side"] / (width if vertical else height)
        rw, rh = max(1, round(width * scale)), max(1, round(height * scale))
        if rw * rh > cfg["max_scaled_pixels"]:
            raise ValueError("scaled_line_too_large")
        resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
        size, overlap = cfg["tile_size"], cfg["tile_overlap"]
        th, tw = min(size, rh), min(size, rw)
        ph, pw = ((th + 31) // 32) * 32, ((tw + 31) // 32) * 32
        positions = [(x, y) for y in tile_starts(rh, size, overlap)
                     for x in tile_starts(rw, size, overlap)]
        total = np.zeros((rh, rw), dtype=np.float32)
        weight_sum = np.zeros_like(total)
        # Positive edge weights also cover the exterior boundaries of the full line.
        wy = np.maximum(0.05, np.hanning(th + 2)[1:-1]).astype(np.float32)
        wx = np.maximum(0.05, np.hanning(tw + 2)[1:-1]).astype(np.float32)
        weight = wy[:, None] * wx[None, :]
        for start in range(0, len(positions), cfg["tile_batch_size"]):
            group = positions[start:start + cfg["tile_batch_size"]]
            tensors = []
            for x, y in group:
                padded = np.full((ph, pw, 3), FILL, dtype=np.uint8)
                padded[:th, :tw] = resized[y:y + th, x:x + tw]
                tensors.append(normalize(padded))
            batch = torch.stack(tensors).to(self.device)
            output = self.model(batch)
            # Undo stride-two coordinates before cropping away padding.
            output = F.interpolate(output.float(), size=(ph, pw), mode="bilinear",
                                   align_corners=False)[:, 0].cpu().numpy()
            for (x, y), heat in zip(group, output):
                total[y:y + th, x:x + tw] += heat[:th, :tw] * weight
                weight_sum[y:y + th, x:x + tw] += weight
        heat = total / np.maximum(weight_sum, 1e-12)
        # Undo the line's actual rounded resize; all later geometry is in crop pixels.
        return np.clip(cv2.resize(heat, (width, height), interpolation=cv2.INTER_LINEAR), 0, 1)


def validate_settings(cfg):
    validate_quality_settings(cfg)
    if cfg.get("box_decoder", "peaks") not in ("peaks", "watershed"):
        raise ValueError("box_decoder must be peaks or watershed")
    if cfg.get("box_decoder") == "watershed":
        from box_watershed import _settings as validate_watershed_settings
        validate_watershed_settings(cfg)
    for key in ("line_short_side", "tile_size", "tile_batch_size", "max_scaled_pixels",
                "minimum_line_short_side", "maximum_characters"):
        if cfg[key] < 1:
            raise ValueError(f"{key} must be positive")
    if not 0 <= cfg["tile_overlap"] < cfg["tile_size"]:
        raise ValueError("Require 0 <= tile_overlap < tile_size")
    if not 0 <= cfg["overlap_fraction"] <= 0.5:
        raise ValueError("overlap_fraction must be in [0, 0.5]")
    for key in ("peak_threshold", "minimum_mean_peak"):
        if not 0 <= cfg[key] <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    if not 0 <= cfg["relative_peak_threshold"] < 1:
        raise ValueError("relative_peak_threshold must be in [0, 1)")
    if not 0 < cfg["minimum_peak_distance_ratio"] <= cfg["peak_merge_distance_ratio"] < 1:
        raise ValueError("Require 0 < minimum_peak_distance_ratio <= peak_merge_distance_ratio < 1")
    for key in ("peak_merge_valley_ratio", "minimum_heatmap_peak", "minimum_heatmap_contrast"):
        if not 0 < cfg[key] <= 1:
            raise ValueError(f"{key} must be in (0, 1]")
    if not 0 < cfg["minimum_gap_ratio"] < cfg["maximum_gap_ratio"]:
        raise ValueError("Invalid peak spacing ratios")
    if cfg["spacing_weight"] < 0:
        raise ValueError("spacing_weight must be nonnegative")
    if not 0 <= cfg["maximum_page_missing_ratio"] <= 1:
        raise ValueError("maximum_page_missing_ratio must be in [0, 1]")
    if type(cfg["gap_completion"]) is not bool:
        raise ValueError("gap_completion must be boolean")
    if type(cfg["heatmap_extent_refinement"]) is not bool:
        raise ValueError("heatmap_extent_refinement must be boolean")
    for key, maximum in (("extent_refine_weight", 0.5), ("extent_refine_max_edge_shift", 0.2)):
        if not np.isfinite(cfg[key]) or not 0 <= cfg[key] <= maximum:
            raise ValueError(f"{key} must be in [0, {maximum}]")
    if not np.isfinite(cfg["extent_refine_relative_level"]) or not 0 < cfg["extent_refine_relative_level"] < 0.5:
        raise ValueError("extent_refine_relative_level must be in (0, 0.5)")
    if not np.isfinite(cfg["extent_refine_min_prominence"]) or not 0 < cfg["extent_refine_min_prominence"] <= 1:
        raise ValueError("extent_refine_min_prominence must be in (0, 1]")
    if cfg["bbox_refinement"] not in ("off", "ink", "ink_heatmap"):
        raise ValueError("bbox_refinement must be off, ink, or ink_heatmap")
    if not np.isfinite(cfg["bbox_refine_padding_ratio"]) or not 0 <= cfg["bbox_refine_padding_ratio"] <= .2:
        raise ValueError("bbox_refine_padding_ratio must be in [0, 0.2]")
    if type(cfg["bbox_refine_min_ink_pixels"]) is not int or cfg["bbox_refine_min_ink_pixels"] < 1:
        raise ValueError("bbox_refine_min_ink_pixels must be a positive integer")
    for key in ("completion_min_ink_support", "completion_min_retained_peak_ratio"):
        if not 0 < cfg[key] <= 1:
            raise ValueError(f"{key} must be in (0, 1]")
    for key in ("completion_min_alignment_margin", "completion_spacing_weight"):
        if not np.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")


def export_line(root, name, image, crop_path, result):
    images, labels = root / "images", root / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    destination = images / f"{name}.jpg"
    if crop_path.is_file():
        shutil.copyfile(crop_path, destination)
    elif not cv2.imwrite(str(destination), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Cannot write {destination}")
    height, width = image.shape[:2]
    rows = [yolo_row(box["bbox"], width, height) for box in result["boxes"]]
    (labels / f"{name}.txt").write_text("\n".join(rows) + "\n")
    export_valid_mask(root / "valid_masks" / f"{name}.png", width, height,
                      [box["bbox"] for box in result["boxes"]], image=image,
                      vertical=result.get('is_vertical', height >= width),
                      trusted_complete=result.get('trusted_complete', False),
                      margin_ratio=result.get('supervision_background_margin_ratio', .1),
                      contrast_threshold=result.get('supervision_background_contrast_threshold', 3.))


def export_valid_mask(path, width, height, boxes, *, image=None, vertical=True,
                      trusted_complete=False, margin_ratio=.1, contrast_threshold=3.):
    """Include verified line background, while unknown regions remain ignored."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for bbox in boxes:
        x, y, w, h = bounded_xywh(bbox, [0, 0, width, height])
        x1, y1 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
        x2, y2 = min(width, int(np.ceil(x+w))), min(height, int(np.ceil(y+h)))
        mask[y1:y2, x1:x2] = 255
    if image is not None:
        if image.shape[:2] != (height, width):
            raise ValueError('supervision_image_shape_mismatch')
        mask = supervision_mask(image, boxes, vertical=vertical,
                                trusted_complete=trusted_complete, margin_ratio=margin_ratio,
                                contrast_threshold=contrast_threshold)
    _write_valid_mask(path, mask)
    return mask


def _write_valid_mask(path, mask):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".png.tmp")
    Image.fromarray(mask).save(temporary, format="PNG")
    os.replace(temporary, path)


def page_count_summary(page, source, maximum_missing_ratio):
    """Count missing characters per unique annotated text line, without cancellation."""
    entries = {entry["source_index"]: entry for entry in page["lines"]}
    total, missing, detected, raw_detected, inferred, unresolved = 0, 0, 0, 0, 0, []
    raw_missing, raw_excess, accepted, rejected_lines = 0, 0, 0, 0
    for item in unique_lines(source["lines"]):
        line = item["source"]
        try:
            if not as_bool(line.get("is_textline", False)) or item["reason"] == "duplicate_box":
                continue
            if item["reason"]:
                raise ValueError(item["reason"])
            entry = entries[item["source_index"]]
            if entry.get("reason") == "ambiguous_transcription":
                raise ValueError("ambiguous_transcription")
            units = transcription_units(line.get("text"), "")
        except ValueError as error:
            if str(error) != "no_trainable_characters":
                unresolved.append(item["id"])
            continue
        except KeyError:
            unresolved.append(item["id"])
            continue
        count, found = len(units), len(entry.get("boxes", []))
        if found > count:
            raise ValueError("detected_count_exceeds_gt")
        total += count
        detected += found
        missing += count - found
        raw = entry.get("raw_detected_count", found)
        if type(raw) is not int or raw < 0:
            raise ValueError("invalid_raw_detected_count")
        deficit, excess = max(0, count-raw), max(0, raw-count)
        if (entry.get('raw_missing_count', deficit) != deficit
                or entry.get('raw_excess_count', excess) != excess):
            raise ValueError('inconsistent_raw_counts')
        raw_detected += raw
        raw_missing += deficit
        raw_excess += excess
        if trusted_line(entry):
            accepted += found
        else:
            rejected_lines += 1
        inferred += sum(box.get("source") == "inferred" for box in entry.get("boxes", []))
    ratio = missing / total if total else None
    raw_ratio = raw_missing / total if total else None
    ambiguous_layout = [entry["id"] for entry in page["lines"]
                        if entry.get("reason") == "ambiguous_multitrack_layout"
                        or 'ambiguous_multitrack_layout' in entry.get('quality_warnings', [])]
    reason = ("unresolved_gt_count" if unresolved else "ambiguous_textline_layout" if ambiguous_layout
              else "no_gt_characters" if not total
              else "no_character_boxes" if not detected
              else "page_over_detection" if raw_excess
              else "untrusted_text_lines" if accepted != total
              else "page_missing_ratio_exceeded" if raw_ratio > maximum_missing_ratio else None)
    return {"total_gt_count": total, "detected_count": detected, "missing_count": missing,
            "missing_ratio": ratio, "maximum_missing_ratio": maximum_missing_ratio,
            "raw_detected_count": raw_detected, "raw_missing_count": raw_missing,
            "raw_excess_count": raw_excess, "accepted_count": accepted,
            "rejected_gt_count": total-accepted, "quality_rejected_lines": rejected_lines,
            "raw_missing_ratio": raw_ratio,
            "inferred_count": inferred,
            "observed_count": detected-inferred,
            "ambiguous_layout_lines": ambiguous_layout,
            "unresolved_gt_lines": unresolved, "training_eligible": reason is None,
            "exclusion_reason": reason}


def training_page_allowed(page):
    return (page.get("page_status") == "processed"
            and page.get("count_summary", {}).get("training_eligible", False))


def exact_count_line_allowed(line):
    """Require independent observed detections to match the transcription count."""
    expected = line.get("character_count")
    if not trusted_line(line):
        return False
    if line.get("box_decoder") == "watershed":
        return (type(expected) is int and expected > 0
                and line.get("status") == "accepted"
                and line.get("watershed_detected_count") == expected
                and line.get("candidate_count") == expected
                and len(line.get("boxes", [])) == expected
                and line.get("raw_detected_count") == expected
                and line.get("inferred_count", 0) == 0
                and all(box.get("source", "observed") == "observed" for box in line["boxes"]))
    return (type(expected) is int and expected > 0
            and line.get("status") == "accepted"
            and line.get("candidate_count") == expected
            and line.get("raw_candidate_count", 0) - line.get("merged_peak_count", 0) == expected
            and len(line.get("boxes", [])) == expected
            and line.get("raw_detected_count", len(line.get("boxes", []))) == expected
            and line.get("inferred_count", 0) == 0
            and all(box.get("source", "observed") == "observed" for box in line["boxes"]))


def export_page_lines(root, page, source, images, crops, exact_count=False):
    """Export by page policy, or independently retain only exact-count lines."""
    validate_page_result(page, source)
    count = 0
    for line in page["lines"]:
        name = f"{Path(page['source_label']).stem}__bbox_{quote(str(line['id']), safe='')}"
        allowed = (page.get("page_status") == "processed" and exact_count_line_allowed(line)
                   if exact_count else training_page_allowed(page) and trusted_line(line))
        if not allowed:
            for directory, suffix in (("images", ".jpg"), ("labels", ".txt"), ("valid_masks", ".png")):
                (root / directory / f"{name}{suffix}").unlink(missing_ok=True)
            continue
        crop_path = crops / f"{name}.jpg"
        if crop_path.is_file():
            image = read_rgb(crop_path)
        else:
            x1, y1, x2, y2 = map(int, line["line_bbox"])
            with Image.open(images / page["image"]) as original:
                image = np.asarray(original.convert("RGB").crop((x1, y1, x2, y2)))
        left, top, right, bottom = map(int, line["line_bbox"])
        if image.shape[:2] != (bottom - top, right - left):
            raise ValueError("crop_line_bbox_size_mismatch")
        relative = [{"bbox": [box["bbox"][0] - left, box["bbox"][1] - top,
                               box["bbox"][2], box["bbox"][3]]} for box in line["boxes"]]
        export_line(root, name, image, crop_path,
                    {"boxes": relative, "trusted_complete": line.get('supervise_trusted_background', True),
                     "is_vertical": line['is_vertical'],
                     "supervision_background_contrast_threshold": line.get('supervision_background_contrast_threshold', 3.),
                     "supervision_background_margin_ratio": line.get('supervision_background_margin_ratio', .1)})
        count += 1
    return count


def validate_page_result(page, source):
    if page["page_status"] != "processed":
        if page.get("boxes") or any(line.get("boxes") for line in page.get("lines", [])):
            raise ValueError("rejected_page_has_character_boxes")
        return page
    if source is None:
        raise ValueError("source_textline_labels_required")
    if (source.get("bbox_format") != "xyxy"
            or source.get("coordinate_system") != "image_pixels"
            or page.get("bbox_format") != "xywh"
            or page.get("coordinate_system") != "image_pixels"):
        raise ValueError("unsupported_source_coordinates")
    width, height = int(source["width"]), int(source["height"])
    if (width < 1 or height < 1 or page.get("image") != source["image"]
            or page.get("width") != width or page.get("height") != height):
        raise ValueError("page_source_metadata_mismatch")
    if Path(source["image"]).name != source["image"]:
        raise ValueError("page_image_must_be_a_filename")
    eligible = {item["id"]: item["source"] for item in unique_lines(source["lines"])
                if item["reason"] is None}
    flattened = [box for line in page["lines"] for box in line.get("boxes", [])]
    if flattened != page["boxes"]:
        raise ValueError("page_line_character_boxes_mismatch")
    accepted, seen = [], set()
    for entry in page["lines"]:
        if entry.get("status") not in ("accepted", "partial"):
            if entry.get("boxes"):
                raise ValueError("rejected_line_has_character_boxes")
            continue
        line_id = str(entry["id"])
        line = eligible.get(line_id)
        if line is None or not as_bool(line.get("is_textline", False)):
            raise ValueError("character_source_is_not_textline")
        if line_id in seen:
            raise ValueError("duplicate_accepted_line")
        seen.add(line_id)
        bounds = np.asarray(line["bbox"], dtype=np.float64)
        if (bounds.shape != (4,) or not np.isfinite(bounds).all()
                or not np.allclose(bounds, np.round(bounds), atol=1e-6, rtol=0)):
            raise ValueError("invalid_source_textline_bbox")
        bounds = np.round(bounds).astype(int).tolist()
        left, top, right, bottom = bounds
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("line_bbox_out_of_page")
        if entry.get("line_bbox") != line["bbox"] or entry.get("text") != line.get("text"):
            raise ValueError("cached_textline_annotation_changed")
        if not entry.get("boxes"):
            raise ValueError("accepted_line_has_no_character_boxes")
        units = transcription_units(line.get("text"), "")
        partial = entry["status"] == "partial"
        found, expected = len(entry["boxes"]), len(units)
        if ((partial and not 0 < found < expected) or (not partial and found != expected)):
            raise ValueError("character_gt_count_mismatch")
        aligned = entry.get("alignment_status", "unresolved" if partial else "gt_order") == "gt_order"
        inferred = sum(box.get("source") == "inferred" for box in entry["boxes"])
        raw = entry.get("raw_detected_count", found)
        if (entry.get("detected_count", found) != found
                or entry.get("missing_count", expected - found) != expected - found
                or (partial and aligned)
                or entry.get("inferred_count", inferred) != inferred
                or entry.get("observed_count", found-inferred) != found-inferred
                or type(raw) is not int or raw < 0
                or entry.get("raw_missing_count", max(0, expected-raw)) != max(0, expected-raw)
                or entry.get("raw_excess_count", max(0, raw-expected)) != max(0, raw-expected)
                or ("raw_peak_centers" in entry and len(entry["raw_peak_centers"]) != raw)):
            raise ValueError("cached_line_count_summary_changed")
        if entry.get("character_count", len(units)) != len(units):
            raise ValueError("character_gt_count_mismatch")
        if entry.get("counted_text", "".join(unit["text"] for unit in units)) != "".join(unit["text"] for unit in units):
            raise ValueError("cached_counted_text_changed")
        vertical = as_bool(line.get("is_vertical"))
        if entry.get("is_vertical", vertical) != vertical:
            raise ValueError("cached_textline_orientation_changed")
        entry["is_textline"], entry["is_vertical"] = True, vertical
        previous = -np.inf
        for index, box in enumerate(entry["boxes"]):
            if str(box.get("line_id")) != line_id or box.get("class_id") != 0:
                raise ValueError("invalid_character_source_line")
            if box.get("index") != index or box.get("text") != (units[index]["text"] if aligned else None):
                raise ValueError("character_gt_order_mismatch")
            box["bbox"] = bounded_xywh(box["bbox"], bounds)
            center = np.asarray(box.get("center"), dtype=np.float64)
            x, y, w, h = box["bbox"]
            if (center.shape != (2,) or not np.isfinite(center).all()
                    or not (x - 1e-6 <= center[0] <= x + w + 1e-6
                            and y - 1e-6 <= center[1] <= y + h + 1e-6)):
                raise ValueError("invalid_character_center")
            position = float(center[1 if vertical else 0])
            if position <= previous:
                raise ValueError("character_reading_order_mismatch")
            previous = position
            if box.get("source", "observed") not in ("observed", "inferred"):
                raise ValueError("invalid_box_source")
            if not aligned:
                if any(key in box for key in ("unicode", "label_text", "raw_text", "gt_start", "gt_end", "classification")):
                    raise ValueError("character_gt_alignment_mismatch")
            else:
                unit = units[index]
                alignment = dict(unit, unicode=unicode_label(unit["label_text"]))
                for key, value in alignment.items():
                    if key in box and box[key] != value:
                        raise ValueError("character_gt_alignment_mismatch")
                    box[key] = value
            accepted.append(box)
    page["boxes"] = accepted
    if "count_summary" in page:
        saved = page["count_summary"]
        expected = page_count_summary(page, source, saved["maximum_missing_ratio"])
        # Legacy caches contain a redundant alias of raw_missing_ratio.
        comparable = {key: value for key, value in saved.items() if key not in ("filter_missing_ratio", "filter_basis")}
        if comparable != expected:
            raise ValueError("cached_page_count_summary_changed")
        page["count_summary"] = expected
    return page


def export_page_labels(root, page, source, images=None):
    validate_page_result(page, source)
    image = Path(page["image"])
    if image.name != page["image"]:
        raise ValueError("page_image_must_be_a_filename")
    destination = root / f"{image.stem}.txt"
    mask_path = root.parent / "valid_masks" / f"{image.stem}.png"
    if not training_page_allowed(page) or not page["boxes"]:
        destination.unlink(missing_ok=True)
        mask_path.unlink(missing_ok=True)
        return False
    width, height = int(page["width"]), int(page["height"])
    bounds = {str(line["id"]): line["line_bbox"] for line in page["lines"]
              if line["status"] in ("accepted", "partial")}
    rows = [yolo_row(box["bbox"], width, height, bounds[str(box["line_id"])])
            for box in page["boxes"]]
    root.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".txt.tmp")
    temporary.write_text("\n".join(rows) + "\n")
    os.replace(temporary, destination)
    mask = export_valid_mask(mask_path, width, height, [box["bbox"] for box in page["boxes"]])
    if images is not None:
        rgb = read_rgb(Path(images)/page['image'])
        unknown = np.zeros(mask.shape, dtype=bool)
        for line in page['lines']:
            if not trusted_line(line):
                continue
            l, t, r, b = map(int, line['line_bbox'])
            local = [[box['bbox'][0]-l, box['bbox'][1]-t, *box['bbox'][2:]] for box in line['boxes']]
            patch = supervision_mask(rgb[t:b, l:r], local, vertical=line['is_vertical'],
                                     trusted_complete=line.get('supervise_trusted_background', True),
                                     margin_ratio=line.get('supervision_background_margin_ratio', .1),
                                     contrast_threshold=line.get('supervision_background_contrast_threshold', 3.))
            mask[t:b, l:r] = np.maximum(mask[t:b, l:r], patch)
            unknown[t:b, l:r] |= patch == 0
        mask[unknown] = 0
        _write_valid_mask(mask_path, mask)
    return True


CLASSIFICATION_FIELDS = [
    "image_path", "unicode", "class_id", "book_id", "page_id", "instance_id",
    "x", "y", "source_image_id", "block_id",
    "text", "label_text", "raw_character", "source_label", "line_id", "character_index", "gt_start", "gt_end", "gt_text",
    "width", "height", "bbox_x", "bbox_y", "bbox_width", "bbox_height", "score", "label_source",
    "box_source", "evidence_score", "alignment_method",
]


def classification_line_allowed(line):
    return trusted_line(line)


def load_class_mapping(path):
    classes = json.loads(path.read_text())
    if (not isinstance(classes, dict) or any(not isinstance(key, str) or not key for key in classes)
            or any(type(value) is not int for value in classes.values())
            or sorted(classes.values()) != list(range(len(classes)))):
        raise ValueError("classes.json must map Unicode labels to consecutive integer IDs")
    return classes


def prepare_classification(root, base_path):
    base = load_class_mapping(base_path) if base_path else {}
    path = root / "classes.json"
    if path.exists():
        classes = load_class_mapping(path)
        if any(classes.get(key) != value for key, value in base.items()):
            raise ValueError("Saved classification mapping differs from supplied base classes")
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError("Classification output is nonempty without classes.json")
        classes = dict(base)
        write_json(path, classes)
    return classes, len(base)


def classification_record(page, line, box, classes):
    label = box["unicode"]
    class_id = classes[label]
    page_stem = Path(page["image"]).stem
    line_id, index = str(line["id"]), box["index"]
    source_stem = Path(page.get("source_label") or page["image"]).stem
    name = f"{label}_{source_stem}__line_{quote(line_id, safe='')}__char_{index:04d}.jpg"
    x, y, w, h = box["bbox"]
    left, top, right, bottom = map(int, line["line_bbox"])
    x1, y1 = max(left, int(np.floor(x))), max(top, int(np.floor(y)))
    x2, y2 = min(right, int(np.ceil(x + w))), min(bottom, int(np.ceil(y + h)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("empty_classification_crop")
    info = {"image_path": f"characters/{name}", "class_id": class_id,
            "crop_bbox": [x1, y1, x2 - x1, y2 - y1]}
    row = {
        "image_path": info["image_path"], "unicode": label, "class_id": class_id,
        "book_id": page.get("book_id") or "unknown",
        "page_id": page.get("page_id") or page_stem,
        "instance_id": f"{line_id}:C{index:04d}",
        "x": x1, "y": y1, "source_image_id": page_stem, "block_id": line_id,
        "text": box["text"], "label_text": box["label_text"], "raw_character": box["raw_text"],
        "source_label": page.get("source_label") or f"{page_stem}.json", "line_id": line_id,
        "character_index": index, "gt_start": box["gt_start"], "gt_end": box["gt_end"],
        "gt_text": line["text"], "width": x2 - x1, "height": y2 - y1,
        "bbox_x": x, "bbox_y": y, "bbox_width": w, "bbox_height": h,
        "score": box["score"],
        "label_source": "ndl_gt_order_inferred" if box.get("source") == "inferred" else "ndl_gt_order",
        "box_source": box.get("source", "observed"), "evidence_score": box.get("evidence_score", ""),
        "alignment_method": line.get("alignment_method", "peak_order"),
    }
    return info, row


def export_classification_page(root, page, source, images, classes):
    validate_page_result(page, source)
    boxes = [box for line in page["lines"] if classification_line_allowed(line)
             for box in line["boxes"]]
    if not training_page_allowed(page) or not boxes:
        return 0
    new_labels = sorted({box["unicode"] for box in boxes} - classes.keys())
    for label in new_labels:
        classes[label] = len(classes)
    if new_labels:
        write_json(root / "classes.json", classes)
    (root / "characters").mkdir(parents=True, exist_ok=True)
    original = None
    for line in page["lines"]:
        if not classification_line_allowed(line):
            continue
        for box in line["boxes"]:
            info, _ = classification_record(page, line, box, classes)
            previous = box.get("classification")
            if previous is not None and previous != info:
                raise ValueError("cached_classification_mapping_changed")
            destination = root / info["image_path"]
            if previous is None or not destination.is_file():
                if original is None:
                    with Image.open(images / page["image"]) as image:
                        if image.size != (page["width"], page["height"]):
                            raise ValueError("page_image_label_size_mismatch")
                        original = image.convert("RGB")
                x, y, w, h = info["crop_bbox"]
                temporary = destination.with_suffix(".jpg.tmp")
                original.crop((x, y, x + w, y + h)).save(temporary, format="JPEG", quality=95)
                os.replace(temporary, destination)
            box["classification"] = info
    return len(boxes)


def write_classification_metadata(root, pages, labels, classes, base_count):
    temporary = root / "metadata.csv.tmp"
    samples, pending_pages, exported_pages, exported_lines = 0, 0, 0, 0
    observed = Counter()
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CLASSIFICATION_FIELDS)
        writer.writeheader()
        for path in sorted(pages.glob("*.json")):
            page = json.loads(path.read_text())
            if page.get("source_label", path.name) != path.name:
                raise ValueError("cached_source_label_changed")
            page["source_label"] = path.name
            source = (json.loads((labels / path.name).read_text())
                      if page["page_status"] == "processed" else None)
            validate_page_result(page, source)
            boxes = [box for line in page["lines"] if classification_line_allowed(line)
                     for box in line["boxes"]]
            if not training_page_allowed(page) or not boxes:
                continue
            if any("classification" not in box for box in boxes):
                pending_pages += 1
                continue
            rows = []
            for line in page["lines"]:
                if not classification_line_allowed(line):
                    continue
                for box in line["boxes"]:
                    info, row = classification_record(page, line, box, classes)
                    if box["classification"] != info:
                        raise ValueError("saved_classification_mapping_mismatch")
                    rows.append(row)
            if any(not (root / row["image_path"]).is_file() for row in rows):
                pending_pages += 1
                continue
            writer.writerows(rows)
            samples += len(rows)
            exported_pages += 1
            exported_lines += sum(classification_line_allowed(line) for line in page["lines"])
            observed.update(row["unicode"] for row in rows)
    os.replace(temporary, root / "metadata.csv")
    report = {
        "format": "regionscore-classification-v1", "scope": "all exported pages in this output",
        "samples": samples, "pages": exported_pages, "lines": exported_lines,
        "pending_pages": pending_pages, "classes": len(classes), "observed_classes": len(observed),
        "base_classes": base_count, "added_classes": len(classes) - base_count,
        "classes_sha256": file_hash(root / "classes.json"),
        "label_source": "NDL GT order aligned to accepted pseudo boxes",
        "gt_offset_unit": "zero-based Python Unicode code points; end exclusive",
    }
    write_json(root / "export_report.json", report)
    return report


def process_page(path, images, crops, predictor, output, export_yolo=False, save_heatmaps=False):
    source = json.loads(path.read_text())
    width, height = int(source["width"]), int(source["height"])
    if width < 1 or height < 1:
        raise ValueError("invalid_page_size")
    image_name = source["image"]
    if Path(image_name).name != image_name:
        raise ValueError("page_image_must_be_a_filename")
    page_path = images / image_name
    with Image.open(page_path) as page_image:
        if page_image.size != (width, height):
            raise ValueError("page_image_label_size_mismatch")
    if source.get("bbox_format") != "xyxy" or source.get("coordinate_system") != "image_pixels":
        raise ValueError("unsupported_source_coordinates")
    result = {
        "format": "regionscore-page-v1", "image": image_name,
        "source_label": path.name,
        "page_id": source.get("page_id"), "book_id": source.get("book_id"),
        "width": width, "height": height, "bbox_format": "xywh",
        "coordinate_system": "image_pixels", "annotation_scope": "provided_text_lines_only",
        "transcription_policy": TRANSCRIPTION_POLICY_VERSION,
        "page_status": "processed", "lines": [], "boxes": [],
    }
    page_image = None
    cfg = predictor.settings
    for item in unique_lines(source["lines"]):
        line, line_id = item["source"], item["id"]
        entry = {"id": line_id, "source_index": item["source_index"],
                 "duplicate_entries": item["duplicate_entries"], "line_bbox": line.get("bbox"),
                 "text": line.get("text"), "status": "rejected", "reason": item["reason"],
                 "boxes": []}
        result["lines"].append(entry)
        if item["reason"]:
            continue
        try:
            if not as_bool(line.get("is_textline", False)):
                raise ValueError("not_textline")
            vertical = as_bool(line.get("is_vertical"))
            original_units = transcription_units(line.get("text"), cfg["reject_text_symbols"],
                                                 include_punctuation=True)
            ignored = sum(is_transcription_punctuation(unit["text"]) for unit in original_units)
            entry.update(original_character_count=len(original_units), ignored_punctuation_count=ignored,
                         ignored_whitespace_count=sum(character.isspace() for character in line["text"]),
                         character_count=len(original_units)-ignored, counted_text="",
                         detected_count=0, missing_count=len(original_units)-ignored,
                         alignment_status="no_detections")
            characters = transcription_characters(line.get("text"), cfg["reject_text_symbols"])
            number = len(characters)
            entry["character_count"] = number
            entry["counted_text"] = "".join(characters)
            entry["is_vertical"] = vertical
            if number > cfg["maximum_characters"]:
                raise ValueError("character_count_out_of_range")
            bbox = np.asarray(line["bbox"], dtype=np.float64)
            if bbox.shape != (4,) or not np.isfinite(bbox).all():
                raise ValueError("invalid_line_bbox")
            if not np.allclose(bbox, np.round(bbox), atol=1e-6, rtol=0):
                raise ValueError("non_integer_line_bbox")
            x1, y1, x2, y2 = map(int, np.round(bbox))
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError("line_bbox_out_of_page")
            bw, bh = x2 - x1, y2 - y1
            short, length = (bw, bh) if vertical else (bh, bw)
            if short < cfg["minimum_line_short_side"]:
                raise ValueError("line_too_narrow")
            ratio = length / (number * short)
            if not cfg["minimum_pitch_width_ratio"] <= ratio <= cfg["maximum_pitch_width_ratio"]:
                raise ValueError("inconsistent_line_geometry_and_count")
            name = f"{path.stem}__bbox_{quote(line_id, safe='')}"
            crop_path = crops / f"{name}.jpg"
            if crop_path.is_file():
                image = read_rgb(crop_path)
            else:
                if page_image is None:
                    page_image = read_rgb(page_path)
                image = page_image[y1:y2, x1:x2].copy()
            if image.shape[:2] != (bh, bw):
                raise ValueError("crop_line_bbox_size_mismatch")
            heat = predictor.heatmap(image, vertical)
            spacing_hints = np.zeros(number + 1, dtype=float)
            cursor = 0
            for unit in original_units:
                if is_transcription_punctuation(unit["text"]):
                    spacing_hints[cursor] += 0.25
                else:
                    cursor += 1
            decoded = character_boxes(heat, characters, vertical, cfg, image=image,
                                      spacing_hints=np.minimum(spacing_hints, 0.6),
                                      ignored_punctuation_count=ignored)
            entry.update({k: v for k, v in decoded.items() if k != "boxes"})
            entry["crop_boxes"] = decoded["boxes"]
            if save_heatmaps:
                folder = output / "heatmaps"
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(folder / f"{name}.npz", region=heat)
            if decoded["status"] not in ("accepted", "partial"):
                continue
            mapped = page_boxes(decoded["boxes"], [x1, y1, x2, y2])
            for box in mapped:
                box["line_id"] = line_id
                box["class_id"] = 0
            entry["boxes"] = mapped
            result["boxes"].extend(mapped)
        except (ValueError, OSError, KeyError, TypeError) as error:
            entry["reason"] = str(error)
            entry["status"] = "rejected"
            entry["boxes"] = []
            if "character_count" in entry:
                entry.update(detected_count=0, missing_count=entry["character_count"],
                             observed_count=0, inferred_count=0, alignment_status="no_detections")
                entry.setdefault("raw_detected_count", 0)
                entry.setdefault("raw_missing_count", entry["character_count"])
    result["count_summary"] = page_count_summary(
        result, source, cfg.get("maximum_page_missing_ratio", COUNT_PEAK_DEFAULTS["maximum_page_missing_ratio"]))
    validate_page_result(result, source)
    if export_yolo:
        export_page_lines(output / "yolo_lines", result, source, images, crops)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Trusted region checkpoint produced by train.py (normally last.pt)")
    parser.add_argument("--ndl-root", type=Path,
                        default=Path(__file__).resolve().parents[2] / "dataset_ndl/train",
                        help="Prepared NDL root containing img/, labels/ and optional bbox/")
    parser.add_argument("--images", type=Path, help="Override ndl-root/img")
    parser.add_argument("--crops", type=Path, help="Override ndl-root/bbox")
    parser.add_argument("--labels", type=Path, help="Override ndl-root/labels")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "predictions" / "ndl_train")
    parser.add_argument("--config", type=Path, help="Optional JSON: override checkpoint's predict section")
    parser.add_argument("--box-decoder", choices=("peaks", "watershed"),
                        help="Character boxes: legacy peaks or independent region-score watershed; "
                             "watershed accepts only exact-count lines and bypasses completion/refinement")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--page", action="append", help="Page stem or JSON filename; repeatable")
    parser.add_argument("--limit-pages", type=int)
    parser.add_argument("--export-yolo-lines", action="store_true",
                        help="Export detected line images/labels only from pages passing the missing-count policy")
    parser.add_argument("--exact-count-lines", action="store_true",
                        help="Export only lines whose independent detection count and box count equal GT; "
                             "enables --export-yolo-lines, disables gap completion, bypasses page filtering")
    parser.add_argument("--export-yolo-pages", action="store_true",
                        help="Export accepted character boxes as page-normalized class-0 YOLO labels")
    parser.add_argument("--export-classification", action="store_true",
                        help="Export character crops, metadata.csv and classes.json aligned to NDL GT")
    parser.add_argument("--classification-classes", type=Path,
                        help="Optional existing classes.json; preserve its IDs and append unseen labels")
    parser.add_argument("--save-heatmaps", action="store_true")
    parser.add_argument("--line-short-side", type=int)
    parser.add_argument("--overlap-fraction", type=float)
    parser.add_argument("--minimum-mean-peak", type=float,
                        help="Flag low-confidence lines below this mean; does not reject them")
    parser.add_argument("--peak-threshold", type=float,
                        help="Flag selected weak peaks below this absolute score; does not remove candidates")
    parser.add_argument("--tile-batch-size", type=int)
    parser.add_argument("--maximum-page-missing-ratio", type=float,
                        help="Skip training exports when the BEFORE-completion missing ratio exceeds this limit (default 0.30)")
    parser.add_argument("--no-gap-completion", dest="gap_completion", action="store_false", default=None,
                        help="Disable image-supported sequence alignment and use the original peak decoder")
    parser.add_argument("--no-heatmap-extent-refinement", dest="heatmap_extent_refinement",
                        action="store_false", default=None,
                        help="Disable legacy reading-axis refinement; B+C is controlled separately by --bbox-refinement")
    parser.add_argument("--bbox-refinement", choices=("off", "ink", "ink_heatmap"),
                        help="Character bounds: off, B ink, or B+C ink_heatmap (default ink_heatmap)")
    parser.add_argument("--bbox-refine-padding-ratio", type=float,
                        help="Ink padding relative to the shorter box side, with a 1px minimum (default 0.04)")
    parser.add_argument("--bbox-refine-min-ink-pixels", type=int,
                        help="Minimum foreground pixels required to refine a character (default 3)")
    parser.add_argument("--extent-refine-weight", type=float,
                        help="Heatmap contribution to edge adjustment, in [0, 0.5] (default 0.25)")
    parser.add_argument("--extent-refine-max-edge-shift", type=float,
                        help="Maximum movement per edge as a fraction of original extent (default 0.10)")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.exact_count_lines:
        args.export_yolo_lines = True
    if args.classification_classes and not args.export_classification:
        raise ValueError("--classification-classes requires --export-classification")
    cv2.setNumThreads(0)
    images = (args.images or args.ndl_root / "img").resolve()
    crops = (args.crops or args.ndl_root / "bbox").resolve()
    labels = (args.labels or args.ndl_root / "labels").resolve()
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError("NDL image/label directory missing")
    if args.page:
        files = [labels / (name if name.endswith(".json") else name + ".json") for name in args.page]
        if any(path.parent.resolve() != labels or not path.is_file() for path in files):
            raise ValueError("--page must name existing JSON files inside the label directory")
        files = list(dict.fromkeys(files))
    else:
        files = sorted(labels.glob("*.json"))
    if args.limit_pages is not None:
        if args.limit_pages < 1:
            raise ValueError("--limit-pages must be >= 1")
        files = files[:args.limit_pages]
    if not files:
        raise ValueError("No page labels found")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "regionscore-v1":
        raise ValueError("Unsupported checkpoint format")
    cfg = dict(COUNT_PEAK_DEFAULTS, **checkpoint["config"]["predict"])
    if args.config:
        cfg.update(json.loads(args.config.read_text())["predict"])
    for key in ("line_short_side", "overlap_fraction", "minimum_mean_peak",
                "peak_threshold", "tile_batch_size", "maximum_page_missing_ratio", "gap_completion",
                "heatmap_extent_refinement", "extent_refine_weight", "extent_refine_max_edge_shift",
                "bbox_refinement", "bbox_refine_padding_ratio", "bbox_refine_min_ink_pixels", "box_decoder"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    split_version = CHARACTER_SPLIT_VERSION
    if cfg.get("box_decoder") == "watershed":
        from box_watershed import WATERSHED_DEFAULTS, BOX_REFINEMENT_VERSION
        cfg = dict(WATERSHED_DEFAULTS, **cfg)
        cfg.update(gap_completion=False, heatmap_extent_refinement=False, bbox_refinement="off")
        split_version = BOX_REFINEMENT_VERSION
    if args.exact_count_lines:
        cfg["gap_completion"] = False
    validate_settings(cfg)
    device = torch.device(args.device)
    model = RegionNet(pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    predictor = Predictor(model.to(device), device, cfg)
    output = args.output.resolve()
    manifest = {
        "format": "regionscore-predict-v1", "checkpoint_sha256": file_hash(args.checkpoint),
        "images": str(images), "crops": str(crops), "labels": str(labels),
        "predict": cfg, "export_yolo_lines": args.export_yolo_lines,
        "box_constraint": "source-textline-v1",
        "character_split": split_version,
        "page_count_policy": "raw-candidates-and-accepted-v3",
        "valid_mask_policy": "trusted-line-background-v2",
        "quality_policy": QUALITY_VERSION,
        "transcription_policy": {
            "version": TRANSCRIPTION_POLICY_VERSION,
            "ignore_whitespace": True, "ignore_unicode_categories": "P*",
            "ignore_symbols": PUNCTUATION_SYMBOLS,
        },
        "save_heatmaps": args.save_heatmaps,
    }
    if args.exact_count_lines:
        manifest["line_export_policy"] = ("trusted-exact-watershed-v2"
                                          if cfg.get("box_decoder") == "watershed"
                                          else "trusted-exact-peaks-v2")
    if args.export_yolo_pages:
        manifest["export_yolo_pages"] = True
    if args.export_classification:
        manifest["classification"] = {
            "format": "gt-units-v1",
            "base_classes_sha256": file_hash(args.classification_classes)
            if args.classification_classes else None,
        }
    manifest_path = output / "run.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Output belongs to different weights/settings; choose a new --output")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Output is nonempty without run.json; choose a new --output")
    else:
        write_json(manifest_path, manifest)
    classification_root = output / "classification"
    if args.export_classification:
        classes, base_class_count = prepare_classification(
            classification_root, args.classification_classes)
    counts, reasons = Counter(), Counter()
    try:
        for index, path in enumerate(files):
            destination = output / "pages" / path.name
            source = None
            if destination.exists():
                page = json.loads(destination.read_text())
                if page["page_status"] == "processed":
                    source = json.loads(path.read_text())
                    validate_page_result(page, source)
                    if page["count_summary"]["maximum_missing_ratio"] != cfg["maximum_page_missing_ratio"]:
                        raise ValueError("cached_page_missing_ratio_setting_changed")
                    with Image.open(images / source["image"]) as image:
                        if image.size != (source["width"], source["height"]):
                            raise ValueError("page_image_label_size_mismatch")
                else:
                    validate_page_result(page, None)
                counts["resumed_pages"] += 1
            else:
                try:
                    page = process_page(path, images, crops, predictor, output,
                                        False, args.save_heatmaps)
                except (ValueError, OSError, KeyError, TypeError) as error:
                    page = {"image": path.stem + ".jpg", "page_status": "rejected",
                            "reason": str(error), "lines": [], "boxes": []}
                write_json(destination, page)
            if page.get("source_label", path.name) != path.name:
                raise ValueError("cached_source_label_changed")
            page["source_label"] = path.name
            counts["pages"] += 1
            counts["boxes"] += len(page["boxes"])
            if page["page_status"] == "processed":
                stats = page["count_summary"]
                for key in ("total_gt_count", "detected_count", "missing_count", "raw_detected_count",
                            "raw_missing_count", "raw_excess_count", "accepted_count", "rejected_gt_count",
                            "quality_rejected_lines", "inferred_count", "observed_count"):
                    counts[key] += stats[key]
                counts["training_eligible_pages" if stats["training_eligible"] else "training_excluded_pages"] += 1
                if not stats["training_eligible"]:
                    reasons["training:" + stats["exclusion_reason"]] += 1
            if args.export_yolo_lines:
                if source is None and page["page_status"] == "processed":
                    source = json.loads(path.read_text())
                counts["exported_yolo_lines"] += export_page_lines(
                    output / "yolo_lines", page, source, images, crops,
                    exact_count=args.exact_count_lines)
                if args.exact_count_lines:
                    selected = [line for line in page["lines"] if exact_count_line_allowed(line)]
                    counts["exact_count_lines"] += len(selected)
                    counts["exact_count_boxes"] += sum(len(line["boxes"]) for line in selected)
            if args.export_yolo_pages:
                if source is None and page["page_status"] == "processed":
                    source = json.loads(path.read_text())
                exported = export_page_labels(output / "yolo_pages" / "labels", page, source, images=images)
                counts["exported_yolo_pages" if exported else "skipped_yolo_pages"] += 1
            if args.export_classification:
                if source is None and page["page_status"] == "processed":
                    source = json.loads(path.read_text())
                count = export_classification_page(classification_root, page, source, images, classes)
                counts["classification_samples"] += count
                write_json(destination, page)
            if page["page_status"] != "processed":
                counts["rejected_pages"] += 1
                reasons["page:" + page["reason"]] += 1
            for line in page["lines"]:
                counts[line["status"] + "_lines"] += 1
                if line["status"] in ("accepted", "partial") and line.get("quality") == "low_confidence":
                    counts["low_confidence_lines"] += 1
                if line["status"] not in ("accepted", "partial"):
                    reasons[line["reason"]] += 1
            if (index + 1) % 25 == 0 or index + 1 == len(files):
                print(f"{index + 1}/{len(files)} pages; {counts['accepted_lines']} accepted lines; "
                      f"{counts['partial_lines']} partial lines; {counts['boxes']} detected boxes; "
                      f"{counts['training_eligible_pages']} training-eligible pages; "
                      f"{counts['exported_yolo_lines']} exported lines", flush=True)
    finally:
        write_json(output / "summary.json", {
            "scope": "pages selected in this invocation",
            "counts": dict(counts), "rejection_reasons": dict(reasons),
        })
    if args.export_classification:
        report = write_classification_metadata(
            classification_root, output / "pages", labels, classes, base_class_count)
        print(f"Classification: {report['samples']} samples, {report['classes']} classes, "
              f"{report['pending_pages']} pending pages; {classification_root}", flush=True)
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
