import math
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP, localcontext
import unicodedata

import numpy as np
from line_alignment import ALIGNMENT_DEFAULTS, complete_line
from extent_refinement import EXTENT_DEFAULTS, refine_extents
from box_refinement import BOX_REFINEMENT_DEFAULTS, refine_character_bounds
from box_watershed import WATERSHED_DEFAULTS
from pseudo_quality import QUALITY_DEFAULTS, finalize_line


CHARACTER_SPLIT_VERSION = "image-sequence-peaks-v9"
TRANSCRIPTION_POLICY_VERSION = "skip-space-punctuation-v1"
# Common circular separators are Unicode symbols rather than P* punctuation.
# Ideographic zero (〇) and kana/kanji iteration marks remain real characters.
PUNCTUATION_SYMBOLS = "○◯●◎◉◦"
COUNT_PEAK_DEFAULTS = {
    **WATERSHED_DEFAULTS,
    **ALIGNMENT_DEFAULTS,
    **EXTENT_DEFAULTS,
    **BOX_REFINEMENT_DEFAULTS,
    **QUALITY_DEFAULTS,
    "relative_peak_threshold": 0.01,
    "minimum_peak_distance_ratio": 0.25,
    "peak_merge_distance_ratio": 0.65,
    "peak_merge_valley_ratio": 0.75,
    "minimum_heatmap_peak": 0.05,
    "minimum_heatmap_contrast": 0.02,
    "maximum_page_missing_ratio": 0.30,
}


def is_transcription_punctuation(text):
    return bool(text) and (unicodedata.category(text[0]).startswith("P")
                           or text[0] in PUNCTUATION_SYMBOLS)


def transcription_units(text, reject_symbols, *, include_punctuation=False):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty_text")
    if "\n" in text or "\r" in text:
        raise ValueError("multiline_transcription")
    if any(character in reject_symbols for character in text):
        raise ValueError("ambiguous_transcription")
    result = []
    for index, character in enumerate(text):
        value = ord(character)
        variation = 0xFE00 <= value <= 0xFE0F or 0xE0100 <= value <= 0xE01EF
        attached = variation or unicodedata.category(character) in ("Mn", "Mc", "Me")
        if character.isspace():
            continue
        if not attached and unicodedata.category(character).startswith("C"):
            raise ValueError("unsupported_transcription_control")
        contiguous = bool(result and result[-1]["gt_end"] == index)
        if attached and not contiguous:
            raise ValueError("unattached_combining_mark")
        normalized = unicodedata.normalize("NFC", character)
        compose = (contiguous and unicodedata.normalize("NFC", result[-1]["text"] + normalized)
                   != result[-1]["text"] + normalized)
        if attached or compose:
            unit = result[-1]
            unit["gt_end"] = index + 1
            unit["raw_text"] = text[unit["gt_start"]:unit["gt_end"]]
            unit["text"] = unicodedata.normalize("NFC", unit["raw_text"])
        else:
            result.append({"text": normalized,
                           "raw_text": character, "gt_start": index, "gt_end": index + 1})
    if not result:
        raise ValueError("empty_text")
    for unit in result:
        first = ord(unit["raw_text"][0])
        compatibility_ideograph = 0xF900 <= first <= 0xFAFF or 0x2F800 <= first <= 0x2FA1F
        unit["label_text"] = unit["raw_text"] if compatibility_ideograph else unit["text"]
    if not include_punctuation:
        result = [unit for unit in result if not is_transcription_punctuation(unit["text"])]
        if not result:
            raise ValueError("no_trainable_characters")
    return result


def transcription_characters(text, reject_symbols):
    return [unit["text"] for unit in transcription_units(text, reject_symbols)]


def unicode_label(text):
    if not text:
        raise ValueError("empty_character")
    return "_".join(f"U+{ord(character):04X}" for character in text)


def unique_lines(lines):
    groups = {}
    for index, line in enumerate(lines):
        key = str(line.get("id", ""))
        groups.setdefault(key, []).append((index, line))
    result = []
    for key, group in groups.items():
        first = group[0][1]
        identity = lambda item: (tuple(item.get("bbox", [])), item.get("text"),
                                 item.get("is_vertical"), item.get("is_textline"))
        conflict = any(identity(line) != identity(first) for _, line in group[1:])
        reason = "missing_line_id" if not key else ("conflicting_line_id" if conflict else None)
        result.append({"id": key, "source_index": group[0][0], "source": first,
                       "duplicate_entries": len(group) - 1, "reason": reason})
    boxes = {}
    for item in result:
        if item["reason"] is None:
            key = tuple(item["source"].get("bbox", []))
            boxes.setdefault(key, []).append(item)
    for group in boxes.values():
        if len(group) <= 1:
            continue
        if len({item["source"].get("text") for item in group}) > 1:
            for item in group:
                item["reason"] = "conflicting_box_transcription"
        else:
            for item in group[1:]:
                item["reason"] = "duplicate_box"
    return sorted(result, key=lambda item: item["source_index"])


def _candidates(profile, threshold):
    left = np.r_[-np.inf, profile[:-1]]
    right = np.r_[profile[1:], -np.inf]
    mask = (profile >= threshold) & (profile >= left) & (profile >= right)
    indices = np.flatnonzero(mask)
    if not len(indices):
        return indices
    # Collapse plateaus so one broad response does not become many markers.
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return np.array([run[np.argmax(profile[run])] for run in runs], dtype=np.int64)


def _select_ordered(positions, scores, number, length, settings):
    if len(positions) < number:
        return None
    if number == 1:
        return np.array([int(np.argmax(scores))])
    pitch = length / number
    count = len(positions)
    gaps = positions[None, :] - positions[:, None]
    transition = settings["spacing_weight"] * (gaps / pitch - 1.0) ** 2
    invalid_gap = ((gaps < settings["minimum_gap_ratio"] * pitch)
                   | (gaps > settings["maximum_gap_ratio"] * pitch))
    transition[invalid_gap] = np.inf
    transition[np.tril_indices(count)] = np.inf
    unary = -np.log(np.maximum(scores, 1e-6))
    previous = unary + 0.03 * ((positions - pitch / 2) / pitch) ** 2
    trace = np.full((number, count), -1, dtype=np.int32)
    for depth in range(1, number):
        costs = previous[:, None] + transition
        choice = np.argmin(costs, axis=0)
        previous = costs[choice, np.arange(count)] + unary
        trace[depth] = choice
    final = previous + 0.03 * ((length - positions - pitch / 2) / pitch) ** 2
    last = int(np.argmin(final))
    if not np.isfinite(final[last]):
        return None
    selected = [last]
    for depth in range(number - 1, 0, -1):
        last = int(trace[depth, last])
        selected.append(last)
    return np.array(selected[::-1])


def _merge_character_peaks(profile, candidates, pitch, baseline, settings):
    """Suppress nearby maxima from the same response blob, strongest first."""
    minimum_distance = settings["minimum_peak_distance_ratio"] * pitch
    merge_distance = settings["peak_merge_distance_ratio"] * pitch
    valley_ratio = settings["peak_merge_valley_ratio"]
    retained = []
    ranking = sorted(candidates.tolist(), key=lambda index: (-profile[index], index))
    for candidate in ranking:
        duplicate = False
        for previous in retained:
            distance = abs(candidate - previous)
            if distance < minimum_distance:
                duplicate = True
                break
            if distance < merge_distance:
                left, right = sorted((candidate, previous))
                valley = max(0.0, float(profile[left:right + 1].min()) - baseline)
                weaker_peak = min(profile[candidate], profile[previous]) - baseline
                if valley >= valley_ratio * weaker_peak:
                    duplicate = True
                    break
        if not duplicate:
            retained.append(candidate)
    return np.array(sorted(retained), dtype=np.int64)


def character_boxes(heatmap, characters, vertical, settings, *, image=None, spacing_hints=None,
                    ignored_punctuation_count=0):
    settings = dict(COUNT_PEAK_DEFAULTS, **settings)
    decoder = settings.get("box_decoder", "peaks")
    if decoder == "watershed":
        # Count independent 2D detections before assigning any GT characters.
        # Do not run count-guided peak selection, completion or box refinement.
        result = _watershed_character_boxes(heatmap, characters, vertical, settings)
        return finalize_line(result, characters, vertical, settings, image=image,
                             ignored_punctuation_count=ignored_punctuation_count)
    if decoder != "peaks":
        raise ValueError("box_decoder must be peaks or watershed")
    result = _peak_character_boxes(heatmap, characters, vertical, settings)
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if image is not None:
        result = complete_line(image, heatmap, characters, vertical, settings, result, spacing_hints)
    result = refine_extents(image, heatmap, vertical, settings, result)
    result = refine_character_bounds(image, heatmap, vertical, settings, result)
    return finalize_line(result, characters, vertical, settings, image=image,
                         ignored_punctuation_count=ignored_punctuation_count)


def _watershed_character_boxes(heatmap, characters, vertical, settings):
    """Assign GT only when the independent watershed count matches exactly."""
    from box_watershed import watershed_character_boxes

    expected = len(characters)
    if not 1 <= expected <= settings["maximum_characters"]:
        return dict(status="rejected", reason="character_count_out_of_range", boxes=[])
    boxes = watershed_character_boxes(heatmap, vertical, settings)
    detected = len(boxes)
    diagnostics = dict(box_decoder="watershed", expected_count=expected,
                       candidate_count=detected, watershed_detected_count=detected,
                       candidate_boxes=[dict(b) for b in boxes],
                       inferred_count=0, quality_warnings=[])
    if detected != expected:
        # Rejected candidates are reported separately; none become training boxes.
        return dict(status="rejected", reason="watershed_count_mismatch", boxes=[],
                    detected_count=0, missing_count=expected, raw_detected_count=detected,
                    raw_missing_count=max(0, expected-detected), observed_count=0,
                    alignment_status="no_detections", **diagnostics)
    axis = 1 if vertical else 0
    positions = np.array([box["center"][axis] for box in boxes])
    if np.any(np.diff(positions) <= 0):
        return dict(status="rejected", reason="ambiguous_multitrack_layout", boxes=[],
                    detected_count=0, missing_count=expected, raw_detected_count=detected,
                    raw_missing_count=max(0, expected-detected), observed_count=0,
                    alignment_status="no_detections", **diagnostics)
    scores = np.array([box["score"] for box in boxes])
    weak = int(np.count_nonzero(scores < settings["peak_threshold"]))
    if weak:
        diagnostics["quality_warnings"].append("weak_character_peaks")
    confidence = float(scores.mean())
    if confidence < settings["minimum_mean_peak"]:
        diagnostics["quality_warnings"].append("low_mean_response")
    for index, box in enumerate(boxes):
        box.update(index=index, text=characters[index], source="observed")
    return dict(status="accepted", reason=None, boxes=boxes, detected_count=detected,
                missing_count=0, raw_detected_count=detected, raw_missing_count=0,
                observed_count=detected, alignment_status="gt_order", confidence=confidence,
                weak_peak_count=weak,
                quality="low_confidence" if diagnostics["quality_warnings"] else "normal",
                **diagnostics)


def _peak_character_boxes(heatmap, characters, vertical, settings):
    settings = dict(COUNT_PEAK_DEFAULTS, **settings)
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if heatmap.ndim != 2 or not heatmap.size or not np.isfinite(heatmap).all():
        raise ValueError("Invalid heatmap")
    oriented = heatmap if vertical else heatmap.T
    length, width = oriented.shape
    number = len(characters)
    if not 1 <= number <= settings["maximum_characters"]:
        return {"status": "rejected", "reason": "character_count_out_of_range", "boxes": []}
    pitch = length / number
    profile = np.clip(oriented, 0, 1).max(axis=1)
    sigma = float(np.clip(pitch * 0.05, 0.5, 2.0))
    radius = int(math.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    profile = np.convolve(np.pad(profile, (radius, radius), mode="edge"), kernel, mode="valid")
    maximum_response = float(profile.max())
    baseline = float(profile.min())
    contrast = maximum_response - baseline
    diagnostics = {"expected_count": number, "candidate_count": 0,
                   "maximum_response": maximum_response, "response_baseline": baseline,
                   "response_contrast": contrast}
    # Retain weak individual characters, but do not turn a blank/flat map into N boxes.
    if (maximum_response < settings["minimum_heatmap_peak"]
            or contrast < settings["minimum_heatmap_contrast"]):
        return dict(status="rejected", reason="weak_heatmap", boxes=[], **diagnostics)
    threshold = baseline + settings["relative_peak_threshold"] * contrast
    candidates = _candidates(profile, threshold)
    raw_count = int(len(candidates))
    candidates = _merge_character_peaks(profile, candidates, pitch, baseline, settings)
    merged_count = raw_count - len(candidates)
    maximum = min(512, max(32, 6 * number))
    if len(candidates) > maximum:
        candidates = np.sort(candidates[np.argsort(profile[candidates])[-maximum:]])
    diagnostics.update(candidate_count=int(len(candidates)), raw_candidate_count=raw_count,
                       merged_peak_count=merged_count, candidate_threshold=float(threshold))
    positions = candidates.astype(np.float64) + 0.5
    scores = profile[candidates]
    # Absolute scores are reported below; selection ranks response relative to this line.
    relative_scores = np.clip((scores - baseline) / contrast, 1e-6, 1.0)
    selected = _select_ordered(positions, relative_scores, number, length, settings)
    if not len(candidates):
        return dict(status="rejected", reason="no_separated_peaks", boxes=[], **diagnostics)
    if selected is None:
        if len(candidates) < number:
            selected = np.arange(len(candidates))
        else:
            # Missing characters can leave large gaps. Keep real separated peaks
            # rather than discard the line or invent centers in those gaps.
            relaxed = dict(settings, maximum_gap_ratio=float("inf"))
            selected = _select_ordered(positions, relative_scores, number, length, relaxed)
        if selected is None:
            return dict(status="rejected", reason="invalid_peak_spacing", boxes=[], **diagnostics)
    centers, strengths = positions[selected], scores[selected]
    warnings = []
    detected = len(selected)
    missing = number - detected
    if missing:
        warnings.append("missing_character_peaks")
    weak_count = int(np.count_nonzero(strengths < settings["peak_threshold"]))
    if weak_count:
        warnings.append("weak_character_peaks")
    if strengths.mean() < settings["minimum_mean_peak"]:
        warnings.append("low_mean_response")
    irregular = detected > 1 and np.max(np.diff(centers)) > settings["maximum_gap_ratio"] * pitch
    if irregular:
        warnings.append("abnormal_peak_spacing")
    boundaries = np.r_[0.0, (centers[:-1] + centers[1:]) / 2, float(length)]
    overlap = np.zeros(detected + 1)
    if detected > 1:
        # Total overlap at each boundary; cap it to protect a nearby small character.
        extent = np.diff(boundaries)
        overlap[1:-1] = np.minimum(
            settings["overlap_fraction"] * np.diff(centers),
            0.25 * np.minimum(extent[:-1], extent[1:]))
    boxes = []
    for index, (center, score) in enumerate(zip(centers, strengths)):
        top = max(0.0, boundaries[index] - overlap[index] / 2)
        bottom = min(float(length), boundaries[index + 1] + overlap[index + 1] / 2)
        if missing or irregular:
            # Midpoints alone would stretch a surviving box over missing words.
            half_extent = 0.5 * (1.0 + settings["overlap_fraction"]) * pitch
            top, bottom = max(top, center - half_extent), min(bottom, center + half_extent)
        xywh = ([0.0, top, float(width), bottom - top] if vertical
                else [top, 0.0, bottom - top, float(width)])
        cross = int(np.argmax(oriented[min(length - 1, int(center))]))
        center_xy = [cross + 0.5, float(center)] if vertical else [float(center), cross + 0.5]
        boxes.append({"index": index, "text": None if missing else characters[index], "bbox": xywh,
                      "center": center_xy, "score": float(score)})
    return dict(status="partial" if missing else "accepted", reason=None, boxes=boxes,
                detected_count=detected, missing_count=missing,
                alignment_status="unresolved" if missing else "gt_order",
                confidence=float(strengths.mean()), weak_peak_count=weak_count,
                quality="low_confidence" if warnings else "normal",
                quality_warnings=warnings, **diagnostics)


def bounded_xywh(box, bounds, tolerance=1e-6):
    box = np.asarray(box, dtype=np.float64)
    bounds = np.asarray(bounds, dtype=np.float64)
    if (box.shape != (4,) or bounds.shape != (4,)
            or not np.isfinite(box).all() or not np.isfinite(bounds).all()):
        raise ValueError("invalid_character_bbox")
    x, y, w, h = box
    left, top, right, bottom = bounds
    if not (right > left and bottom > top and w > 0 and h > 0):
        raise ValueError("invalid_character_bbox")
    if (x < left - tolerance or y < top - tolerance
            or x + w > right + tolerance or y + h > bottom + tolerance):
        raise ValueError("character_bbox_out_of_textline")
    x1, y1 = max(left, x), max(top, y)
    x2, y2 = min(right, x + w), min(bottom, y + h)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("invalid_character_bbox")
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def yolo_row(box, width, height, bounds=None):
    if width <= 0 or height <= 0:
        raise ValueError("invalid_image_size")
    if bounds is None:
        bounds = [0, 0, width, height]
    x, y, w, h = bounded_xywh(box, bounds)
    units = 100000000
    values = []
    with localcontext() as context:
        context.prec = 40
        for start, extent, length in ((x, w, width), (y, h, height)):
            first = Decimal(str(start)) * units / Decimal(length)
            last = (Decimal(str(start)) + Decimal(str(extent))) * units / Decimal(length)
            # Leave one decimal-grid unit inside each edge before serialization.
            first, last = first + 1, last - 1
            center = int(((first + last) / 2).to_integral_value(rounding=ROUND_HALF_UP))
            size = int((2 * min(Decimal(center) - first, last - Decimal(center)))
                       .to_integral_value(rounding=ROUND_FLOOR))
            if size < 1:
                raise ValueError("character_bbox_too_small_for_yolo_precision")
            values.append((center, size))
    cx, bw = values[0]
    cy, bh = values[1]
    encoded = [f"{value // units}.{value % units:08d}" for value in (cx, cy, bw, bh)]
    return "0 " + " ".join(encoded)


def page_boxes(boxes, line_bbox):
    x1, y1, x2, y2 = line_bbox
    result = []
    for box in boxes:
        item = dict(box)
        x, y, w, h = bounded_xywh(box["bbox"], [0, 0, x2 - x1, y2 - y1])
        item["bbox"] = bounded_xywh([x1 + x, y1 + y, w, h], line_bbox)
        item["center"] = [x1 + item["center"][0], y1 + item["center"][1]]
        result.append(item)
    return result
