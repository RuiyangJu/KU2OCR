"""Geometry-only reading order with validated gaps and local text hierarchies."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from bisect import bisect_right
from pathlib import Path
from tempfile import TemporaryDirectory


def _text_label(value) -> str:
    if isinstance(value, list):
        if not value:
            raise ValueError("char predictions must not be empty")
        value = value[0]
    if not isinstance(value, str) or not value:
        raise ValueError("Character label must be a nonempty string")
    if any(0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise ValueError("Character label contains a Unicode surrogate")
    if value.upper().startswith("U+"):
        if not re.fullmatch(r"U\+[0-9A-Fa-f]{4,6}(?:_U\+[0-9A-Fa-f]{4,6})*", value, re.IGNORECASE):
            raise ValueError(f"Invalid Unicode label: {value!r}")
        codepoints = [int(part[2:], 16) for part in value.split("_")]
        if any(codepoint > 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF for codepoint in codepoints):
            raise ValueError(f"Invalid Unicode code point: {value!r}")
        return "".join(chr(codepoint) for codepoint in codepoints)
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
        if not all(math.isfinite(v) for v in (x, y, w, h, cx, cy, x + w, y + h)) or w <= 0 or h <= 0:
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
    return (row["cy"], -row["cx"], row["y"], row["x"], row["w"], row["h"])


def _check_factor(value, name="column_factor"):
    try:
        valid = (not isinstance(value, bool) and isinstance(value, (int, float))
                 and math.isfinite(value) and value > 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be finite and positive")


def _median(values):
    values = sorted(values)
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    lower, upper = values[middle - 1:middle + 1]
    if lower >= 0 or upper <= 0:
        return lower + (upper - lower) / 2
    return (lower + upper) / 2


def _median_center(items):
    return _median(item["cx"] for item in items)


def _column_continuation(upper, lower, column_factor):
    """Recognize aligned column continuations and short per-column end notes.

    These are conservative geometric cues, not semantic block labels. A large
    horizontal blank alone cannot distinguish a new region from interrupted
    columns. Small independent regions remain eligible for block ordering.
    """
    upper_left = min(row["x"] for row in upper)
    upper_right = max(row["x"] + row["w"] for row in upper)
    lower_left = min(row["x"] for row in lower)
    lower_right = max(row["x"] + row["w"] for row in lower)
    if upper_right <= lower_left or lower_right <= upper_left:
        # Disjoint horizontal columns already have a right-to-left order;
        # their different top positions do not imply top-to-bottom blocks.
        return True
    upper_cols = group_columns(upper, column_factor)
    lower_cols = group_columns(lower, column_factor)
    if min(len(upper_cols), len(lower_cols)) < 2:
        return False
    width = _median(row["w"] for row in upper + lower)

    def aligned_fraction(source, target, tolerance):
        return sum(min(abs(col["median_cx"] - other["median_cx"])
                       for other in target) <= tolerance * width
                   for col in source) / len(source)

    loose_alignment = min(aligned_fraction(upper_cols, lower_cols, 0.8),
                          aligned_fraction(lower_cols, upper_cols, 0.8))
    upper_count = _median(len(col["items"]) for col in upper_cols)
    lower_count = _median(len(col["items"]) for col in lower_cols)
    # A row of short labels belongs to the aligned columns rather than to a
    # separately read horizontal region. Check both top labels and bottom notes.
    short_side = min(len(upper), len(lower)) <= 0.3 * max(len(upper), len(lower))
    if short_side and min(upper_count, lower_count) <= 2 and loose_alignment >= 0.6:
        return True

    smaller, larger = sorted((upper_cols, lower_cols), key=len)
    tight_alignment = aligned_fraction(smaller, larger, 0.35)
    width_ratio = _median(row["w"] for row in lower) / _median(row["w"] for row in upper)
    return (min(len(upper_cols), len(lower_cols)) >= 4
            and tight_alignment >= 0.9 and 0.4 <= width_ratio <= 2.5)


def split_into_blocks_adaptive(rows, height_factor=1.5, mad_factor=3.0,
                               column_factor=0.8, *, validate_blocks=True):
    """Split at unusually large whitespace between merged y-axis intervals.

    With at least three gaps, use max(height_factor * median(h),
    median(gap) + mad_factor * MAD(gap)). With only one or two gaps,
    use the height-based threshold: too few gaps can make a block gap
    inflate its own median/MAD threshold and prevent any split. Candidate cuts
    are then checked for aligned columns and short attached labels.
    """
    _check_factor(height_factor, "height_factor")
    _check_factor(mad_factor, "mad_factor")
    _check_factor(column_factor)
    if not isinstance(validate_blocks, bool):
        raise ValueError("validate_blocks must be a boolean")
    if not rows:
        return []

    intervals = sorted((row["y"], row["y"] + row["h"]) for row in rows)
    if not all(math.isfinite(end) for _, end in intervals):
        raise ValueError("Vertical box extent is not finite")
    bands = []
    start, end = intervals[0]
    for top, bottom in intervals[1:]:
        if top <= end:
            end = max(end, bottom)
        else:
            bands.append((start, end))
            start, end = top, bottom
    bands.append((start, end))
    if len(bands) == 1:
        return [rows]

    gaps = [bands[index + 1][0] - bands[index][1]
            for index in range(len(bands) - 1)]
    if not all(math.isfinite(gap) for gap in gaps):
        raise ValueError("Vertical whitespace gap is not finite")
    block_gap_thresh = height_factor * _median(row["h"] for row in rows)
    if len(gaps) >= 3:
        median_gap = _median(gaps)
        mad_gap = _median(abs(gap - median_gap) for gap in gaps)
        block_gap_thresh = max(block_gap_thresh, median_gap + mad_factor * mad_gap)
    if not math.isfinite(block_gap_thresh):
        raise ValueError("Block gap threshold is not finite")

    boundaries = [_median((bands[index][1], bands[index + 1][0]))
                  for index, gap in enumerate(gaps) if gap > block_gap_thresh]
    if not boundaries:
        return [rows]
    blocks = [[] for _ in range(len(boundaries) + 1)]
    for row in rows:
        blocks[bisect_right(boundaries, row["cy"])].append(row)
    blocks = [block for block in blocks if block]
    if not validate_blocks:
        return blocks
    validated = [blocks[0]]
    for block in blocks[1:]:
        if _column_continuation(validated[-1], block, column_factor):
            validated[-1] = validated[-1] + block
        else:
            validated.append(block)
    return validated


def group_columns(rows, column_factor=0.8):
    """Group characters within one block using its median character width."""
    _check_factor(column_factor)
    if not rows:
        return []
    column_thresh = _median(row["w"] for row in rows) * column_factor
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
    return columns


def _inline_size(row):
    return math.sqrt(row['w']) * math.sqrt(row['h'])


def _inline_stats(items):
    return {'cx': _median(r['cx'] for r in items),
            'w': _median(r['w'] for r in items),
            'h': _median(r['h'] for r in items),
            'size': _median(_inline_size(r) for r in items),
            'top': min(r['y'] for r in items),
            'bottom': max(r['y'] + r['h'] for r in items),
            'n': len(items)}


def _inline_runs(items):
    """Keep distant short notes as separate insertions in their host column."""
    items = sorted(items, key=_geometry_key)
    height = _median(r['h'] for r in items)
    runs = [[items[0]]]
    bottom = items[0]['y'] + items[0]['h']
    for row in items[1:]:
        if row['y'] - bottom > 1.4 * height:
            runs.append([])
        runs[-1].append(row)
        bottom = max(bottom, row['y'] + row['h'])
    return runs


def _inline_pair_units(items, block_width, block_height, block_size):
    """Find local double tracks only where small boxes overlap vertically.

    A repeated, clearly separated pair of small tracks is read as a unit: the
    complete right track, then the complete left track. Dense or ambiguous
    center distributions keep the original top-to-bottom order.
    """
    ordered = sorted(items, key=_geometry_key)
    pairs = []
    for index, left in enumerate(ordered):
        if left['w'] > 1.2 * block_width or left['h'] > 1.6 * block_height:
            continue
        for right in ordered[index + 1:]:
            if right['y'] > left['y'] + left['h']:
                # cy order can put a tall box after a short one; do not break.
                if right['cy'] - left['cy'] > 2 * block_height:
                    break
                continue
            if right['w'] > 1.2 * block_width or right['h'] > 1.6 * block_height:
                continue
            overlap_y = min(left['y'] + left['h'], right['y'] + right['h']) - max(left['y'], right['y'])
            overlap_x = min(left['x'] + left['w'], right['x'] + right['w']) - max(left['x'], right['x'])
            if (overlap_y < .3 * min(left['h'], right['h'])
                    or overlap_x > .15 * min(left['w'], right['w'])
                    or abs(left['cx'] - right['cx']) > 2 * block_width
                    or min(_inline_size(left), _inline_size(right)) > .9 * block_size):
                continue
            pairs.append((min(left['y'], right['y']),
                          max(left['y'] + left['h'], right['y'] + right['h'])))
    if not pairs:
        return []
    pairs.sort()
    spans = []
    start, end = pairs[0]
    count = 1
    for top, bottom in pairs[1:]:
        if top <= end + .7 * block_height:
            end = max(end, bottom)
            count += 1
        else:
            spans.append((start, end, count))
            start, end, count = top, bottom, 1
    spans.append((start, end, count))
    units = []
    for top, bottom, count in spans:
        if count < 2:
            continue
        local = [r for r in ordered if top <= r['cy'] <= bottom]
        if len(local) < 4:
            continue
        by_x = sorted(local, key=lambda r: (r['cx'], _geometry_key(r)))
        gaps = [(by_x[i + 1]['cx'] - by_x[i]['cx'], i + 1)
                for i in range(1, len(by_x) - 2)]
        if not gaps:
            continue
        gap, cut = max(gaps)
        left_track, right_track = by_x[:cut], by_x[cut:]
        local_width = _median(r['w'] for r in local)
        if gap < max(.18 * block_width, .45 * local_width):
            continue
        ls, rs = _inline_stats(left_track), _inline_stats(right_track)
        if (max(ls['size'], rs['size']) > .95 * block_size
                or max(ls['h'], rs['h']) > 1.15 * block_height
                or min(ls['size'], rs['size']) < .65 * max(ls['size'], rs['size'])):
            continue
        common = min(ls['bottom'], rs['bottom']) - max(ls['top'], rs['top'])
        smaller_span = min(ls['bottom'] - ls['top'], rs['bottom'] - rs['top'])
        if common < .65 * smaller_span:
            continue
        # Each track must itself be nearly vertical, not a chain of body boxes
        # around a shifted glyph. Strict separation is supplied by the x gap.
        if any(max(r['cx'] for r in track) - min(r['cx'] for r in track)
               > .9 * local_width for track in (left_track, right_track)):
            continue
        units.append(sorted(right_track, key=_geometry_key) + sorted(left_track, key=_geometry_key))
    return units


def _order_columns_with_annotations(columns):
    """Return original rows, preserving ordinary column ordering by default.

    Short smaller columns can attach to a long adjacent body column. Right
    notes are emitted as a local y-position insertion. A left small column is
    only attached if it and small boxes in the right host make a double-track
    unit. Geometry identity is internal object identity, never an instance ID.
    """
    if not columns:
        return []
    all_rows = [r for c in columns for r in c['items']]
    if not all_rows:
        return []
    width = _median(r['w'] for r in all_rows)
    height = _median(r['h'] for r in all_rows)
    size = _median(_inline_size(r) for r in all_rows)
    groups = [list(c['items']) for c in columns]
    info = [_inline_stats(g) for g in groups]
    attachments = {}
    note_runs = {}
    for index, (items, note) in enumerate(zip(groups, info)):
        if not 2 <= note['n'] <= 8:
            continue
        candidates = []
        for host_index, host in enumerate(info):
            if host_index == index or host['n'] < max(8, 2.5 * note['n']):
                continue
            separation = abs(note['cx'] - host['cx'])
            if (host['bottom'] - host['top'] < 7 * host['h']
                    or note['size'] > .8 * host['size']
                    or note['h'] > .95 * host['h']
                    or separation > 1.8 * host['w']
                    or separation < .3 * host['w']
                    or note['top'] < host['top'] - host['h']
                    or note['bottom'] > host['bottom'] + host['h']):
                continue
            runs = _inline_runs(items)
            if max(max(r['y'] + r['h'] for r in run) - min(r['y'] for r in run)
                   for run in runs) > .35 * (host['bottom'] - host['top']):
                continue
            if note['cx'] < host['cx']:
                # A short column to the left is often the following body
                # column. Require the repeated small-track evidence before
                # joining it to the right-hand body column.
                nearby = [r for r in groups[host_index]
                          if note['top'] - height <= r['cy'] <= note['bottom'] + height]
                units = _inline_pair_units(nearby + items, width, height, size)
                if not any(sum(id(r) in {id(n) for n in items} for r in unit) >= 2
                           for unit in units):
                    continue
            candidates.append((separation / host['w'], host_index, runs))
        if candidates:
            _, host_index, runs = min(candidates, key=lambda c: (c[0], c[1]))
            attachments[index] = host_index
            note_runs[index] = runs
    # A host should not disappear as a note elsewhere. Sizes and length gates
    # already prevent most chains; this guard also resolves ambiguous layouts.
    attachments = {i: h for i, h in attachments.items() if h not in attachments}
    out = []
    for host_index, base in enumerate(groups):
        if host_index in attachments:
            continue
        left_notes = []
        right_runs = []
        for note_index, assigned_host in attachments.items():
            if assigned_host != host_index:
                continue
            if info[note_index]['cx'] < info[host_index]['cx']:
                left_notes.extend(groups[note_index])
            else:
                right_runs.extend(note_runs[note_index])
        combined = base + left_notes
        units = _inline_pair_units(combined, width, height, size)
        consumed = {id(r) for unit in units for r in unit}
        events = [(min(r['cy'] for r in unit), min(_geometry_key(r) for r in unit), unit)
                  for unit in units]
        events.extend((r['cy'], _geometry_key(r), [r])
                      for r in combined if id(r) not in consumed)
        events.extend((min(r['cy'] for r in run), min(_geometry_key(r) for r in run), run)
                      for run in right_runs)
        events.sort(key=lambda event: (event[0], event[1]))
        out.extend(r for _, _, event in events for r in event)
    return out


def _layout_extent(rows, axis):
    size = 'w' if axis == 'x' else 'h'
    ends = [row[axis] + row[size] for row in rows]
    if not all(math.isfinite(end) for end in ends):
        raise ValueError("Layout box extent is not finite")
    return min(row[axis] for row in rows), max(ends)


def _layout_bands(rows, axis, bridge=0.0):
    size = 'w' if axis == 'x' else 'h'
    intervals = sorted((row[axis], row[axis] + row[size]) for row in rows)
    merged = []
    for lo, hi in intervals:
        if merged and lo <= merged[-1][1] + bridge:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def _layout_partition(rows, axis, boundaries):
    size = 'w' if axis == 'x' else 'h'
    parts = [[] for _ in range(len(boundaries) + 1)]
    for row in rows:
        center = row[axis] + row[size] / 2
        parts[bisect_right(boundaries, center)].append(row)
    return parts


def _layout_column_centers(rows, factor):
    threshold = _median(row['w'] for row in rows) * factor
    columns = []
    for row in sorted(rows, key=lambda row: -(row['x'] + row['w'] / 2)):
        center = row['x'] + row['w'] / 2
        if columns and abs(center - _median(columns[-1])) <= threshold:
            columns[-1].append(center)
        else:
            columns.append([center])
    return [_median(column) for column in columns]


def _layout_repeated_y_regions(rows, column_factor):
    """Recognize multiple substantial bands, not isolated character gaps."""
    if len(rows) < 18:
        return None
    height = _median(row['h'] for row in rows)
    width = _median(row['w'] for row in rows)
    bands = _layout_bands(rows, 'y', bridge=0.35 * height)
    if not 3 <= len(bands) <= 12:
        return None
    gaps = [bands[i + 1][0] - bands[i][1] for i in range(len(bands) - 1)]
    heights = [hi - lo for lo, hi in bands]
    if min(gaps) < 0.4 * height or max(gaps) > 3 * min(gaps):
        return None
    if min(heights) < 2.5 * height or max(heights) > 1.8 * min(heights):
        return None
    boundaries = [_median((bands[i][1], bands[i + 1][0])) for i in range(len(bands) - 1)]
    parts = _layout_partition(rows, 'y', boundaries)
    if min(map(len, parts)) < 5 or max(map(len, parts)) > 3 * min(map(len, parts)):
        return None
    left, right = _layout_extent(rows, 'x')
    spans = [_layout_extent(part, 'x') for part in parts]
    if any(hi - lo < max(2.5 * width, 0.6 * (right - left)) for lo, hi in spans):
        return None
    columns = [_layout_column_centers(part, column_factor) for part in parts]
    counts = list(map(len, columns))
    if min(counts) < 2 or max(counts) > 2 * min(counts):
        return None
    # Require neighboring bands to occupy comparable columns, allowing the
    # modest horizontal drift common to handwritten vertical text.
    for first, second in zip(columns, columns[1:]):
        matched = sum(min(abs(a - b) for b in second) <= 1.2 * width for a in first)
        if matched < 0.6 * min(len(first), len(second)):
            return None
    if all(_column_continuation(first, second, column_factor)
           for first, second in zip(parts, parts[1:])):
        # Preserve this region and stop recursion: splitting it into narrower
        # strips would hide the evidence that these are continuous columns.
        return [rows]
    return parts


def _layout_plan(rows, column_factor, depth):
    repeated = _layout_repeated_y_regions(rows, column_factor)
    if repeated is not None:
        return repeated, len(repeated) if len(repeated) > 1 else 0
    if depth == 0 or len(rows) < 18:
        return [rows], 0

    best_regions, best_score = [rows], 0
    width = _median(row['w'] for row in rows)
    xbands = _layout_bands(rows, 'x')
    candidates = [(xbands[i + 1][0] - xbands[i][1],
                   _median((xbands[i + 1][0], xbands[i][1])))
                  for i in range(len(xbands) - 1)
                  if xbands[i + 1][0] - xbands[i][1] >= 1.6 * width]
    for _, boundary in sorted(candidates, reverse=True)[:3]:
        left, right = _layout_partition(rows, 'x', [boundary])
        if min(len(left), len(right)) < 5:
            continue
        right_regions, right_score = _layout_plan(right, column_factor, depth - 1)
        left_regions, left_score = _layout_plan(left, column_factor, depth - 1)
        score = right_score + left_score
        if score > best_score:
            best_regions, best_score = right_regions + left_regions, score

    # A heading or spanning sidebar can obscure a repeated table. Accept a
    # horizontal parent split only when a child supplies the repeated-table
    # evidence; ordinary large whitespace alone does not activate this path.
    height = _median(row['h'] for row in rows)
    ybands = _layout_bands(rows, 'y')
    candidates = [(ybands[i + 1][0] - ybands[i][1],
                   _median((ybands[i + 1][0], ybands[i][1])))
                  for i in range(len(ybands) - 1)
                  if ybands[i + 1][0] - ybands[i][1] >= 0.5 * height]
    for _, boundary in sorted(candidates, reverse=True)[:3]:
        upper, lower = _layout_partition(rows, 'y', [boundary])
        if min(len(upper), len(lower)) < 8:
            continue
        if any(_layout_extent(part, 'y')[1] - _layout_extent(part, 'y')[0] < 2 * height
               for part in (upper, lower)):
            continue
        upper_regions, upper_score = _layout_plan(upper, column_factor, depth - 1)
        lower_regions, lower_score = _layout_plan(lower, column_factor, depth - 1)
        score = upper_score + lower_score
        if score > best_score:
            best_regions, best_score = upper_regions + lower_regions, score
    return best_regions, best_score


def _split_repeated_regions(rows, column_factor=0.8):
    """Return geometry-supported regions in reading order, or None.

    A result always preserves each original row object exactly once. Horizontal
    partitions are visited from top to bottom; vertical partitions from right
    to left. The final character ordering within each region stays with the
    caller's existing column method.
    """
    if not rows:
        return None
    regions, score = _layout_plan(rows, column_factor, depth=4)
    return regions if score and len(regions) > 1 else None


def order_block(block, column_factor=0.8, *, inline_layout=True):
    """Read columns right to left and characters top to bottom within a block."""
    columns = group_columns(block, column_factor)
    if not isinstance(inline_layout, bool):
        raise ValueError("inline_layout must be a boolean")
    if inline_layout:
        return _order_columns_with_annotations(columns)
    return [row for column in columns for row in sorted(column["items"], key=_geometry_key)]


def order_rows(rows, column_factor=0.8, height_factor=1.5, mad_factor=3.0, *,
               validate_blocks=True, inline_layout=True, table_layout=True):
    """Read blocks top to bottom, with independent column grouping in each."""
    _check_factor(column_factor)
    blocks = split_into_blocks_adaptive(rows, height_factor, mad_factor,
                                        column_factor, validate_blocks=validate_blocks)
    if not isinstance(table_layout, bool):
        raise ValueError("table_layout must be a boolean")
    if not isinstance(inline_layout, bool):
        raise ValueError("inline_layout must be a boolean")
    if table_layout:
        regions = _split_repeated_regions(rows, column_factor)
        if regions is not None:
            blocks = regions
        else:
            blocks = [region for block in blocks
                      for region in (_split_repeated_regions(block, column_factor) or [block])]
    return [row for block in blocks
            for row in order_block(block, column_factor, inline_layout=inline_layout)]


def json_to_order(json_path: Path, column_factor=0.8,
                  height_factor=1.5, mad_factor=3.0, *, validate_blocks=True,
                  inline_layout=True, table_layout=True) -> dict:
    path = Path(json_path)
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            data = json.load(stream)
        page_id = data.get("page_id", path.stem) if isinstance(data, dict) else path.stem
        if not isinstance(page_id, str) or not page_id:
            raise ValueError("page_id must be a nonempty string")
        ordered = order_rows(_rows(data, page_id), column_factor, height_factor, mad_factor,
                             validate_blocks=validate_blocks, inline_layout=inline_layout,
                             table_layout=table_layout)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{path}: {error}") from error
    result = {"page_id": page_id, "method": "layout_aware_adaptive_gap",
              "predicted_order": [row["id"] for row in ordered],
              "text": "".join(row["char"] for row in ordered),
              "parameters": {"column_factor": column_factor, "height_factor": height_factor,
                             "mad_factor": mad_factor, "validate_blocks": validate_blocks,
                             "inline_layout": inline_layout, "table_layout": table_layout}}
    if isinstance(data, dict) and "book_id" in data:
        result["book_id"] = data["book_id"]
    return result


def json_to_text(json_path: Path, column_factor=0.8,
                 height_factor=1.5, mad_factor=3.0, *, validate_blocks=True,
                 inline_layout=True, table_layout=True) -> str:
    """Backward-compatible text wrapper; use json_to_order to retain identity."""
    return json_to_order(json_path, column_factor, height_factor, mad_factor,
                         validate_blocks=validate_blocks, inline_layout=inline_layout,
                         table_layout=table_layout)["text"]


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
    height_factor = getattr(args, "height_factor", 1.5)
    mad_factor = getattr(args, "mad_factor", 3.0)
    _check_factor(factor)
    _check_factor(height_factor, "height_factor")
    _check_factor(mad_factor, "mad_factor")
    layout_options = {name: getattr(args, name, True)
                      for name in ("validate_blocks", "inline_layout", "table_layout")}
    for name, value in layout_options.items():
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")
    order_output = Path(getattr(args, "order_output", None) or output_dir / "reading_order.jsonl").resolve()
    text_paths = [output_dir / f"{path.stem}.txt" for path in paths]
    protected = {source, *paths}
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
    with TemporaryDirectory(prefix=".adacc-text-", dir=output_dir) as text_temp, \
            TemporaryDirectory(prefix=".adacc-order-", dir=order_output.parent) as order_temp:
        staged_order = Path(order_temp) / "reading_order.jsonl"
        seen_pages, counts = set(), []
        with staged_order.open("w", encoding="utf-8") as stream:
            for json_path, txt_path in zip(paths, text_paths):
                result = json_to_order(json_path, factor, height_factor, mad_factor, **layout_options)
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
    parser.add_argument("--column-factor", "--column_factor", type=float, default=0.8,
                        help="Median character-width multiplier for column grouping (default: 0.8)")
    parser.add_argument("--height-factor", "--height_factor", type=float, default=1.5,
                        help="Median character-height multiplier for the block gap lower bound (default: 1.5)")
    parser.add_argument("--mad-factor", "--mad_factor", type=float, default=3.0,
                        help="Gap MAD multiplier for adaptive block segmentation (default: 3.0)")
    parser.add_argument("--no-block-validation", dest="validate_blocks", action="store_false",
                        help="Use gap thresholds alone without checking column continuity")
    parser.add_argument("--no-inline-layout", dest="inline_layout", action="store_false",
                        help="Disable local small-text and attached annotation ordering")
    parser.add_argument("--no-table-layout", dest="table_layout", action="store_false",
                        help="Disable repeated-region and local table segmentation")
    parser.add_argument("--order-output", help="Instance-order JSONL (default: output_dir/reading_order.jsonl)")
    main(parser.parse_args())
