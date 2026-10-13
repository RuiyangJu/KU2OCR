"""Geometry-only reconstructions of paper sections 3.1--3.3.

The paper does not specify executable column searches or numeric thresholds.
Here Simple-Rules uses a fixed Euclidean step threshold. Adaptive-Rules uses
the page mean width and the minimum center-x distance to the current column.
Its default accepts nearby characters; the apparently reversed inequality in
section 3.3 remains available as an explicitly named, optional interpretation.

The wider-parent/two-child search below approximates the paper's description
of Warichu, not an unpublished author implementation. It reads the parent,
then the right subcolumn, then the left subcolumn, before a wide continuation.
IDs are output bookkeeping only, and GT order is never used. Exact duplicate
geometry has no geometry-only tie breaker, so its input order is retained.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import frexp, fsum, hypot, isfinite, ldexp

from ..utils.data import Character


@dataclass
class RuleConfig:
    # Implementation choice in the normalized reference frame, not a value
    # specified in the paper. Tune using the training partition only.
    fixed_distance: float = 42.0
    reference_size: int = 672
    # Reasonable same-column interpretation: accept min x-distance <= mean
    # width. True instead follows the paper's counterintuitive verbal negation.
    literal_adaptive_condition: bool = False
    # The paper does not quantify "substantially overlap".
    warichu_overlap: float = 0.55


def _geometry_key(c: Character) -> tuple:
    """Deterministic ties use geometry, never a possibly ordered Char ID."""
    return (c.cy, -c.cx, c.bbox[1], -c.bbox[2], c.bbox[3], c.bbox[0])


def _check_chars(chars: list[Character]) -> None:
    if len({c.id for c in chars}) != len(chars):
        raise ValueError("duplicate character IDs")
    for c in chars:
        try:
            valid = (len(c.bbox) == 4
                     and all(not isinstance(v, bool) and isfinite(v) for v in c.bbox)
                     and all(isfinite(v) for v in (c.width, c.height, c.cx, c.cy))
                     and c.width > 0 and c.height > 0)
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise ValueError(f"Invalid bbox: {c.bbox}")


def _positive_finite(value, *, allow_zero=False) -> bool:
    try:
        return (not isinstance(value, bool) and isfinite(value)
                and (value >= 0 if allow_zero else value > 0))
    except (TypeError, ValueError, OverflowError):
        return False


def _mean_width(chars) -> float:
    # Summing widths, or even summing width/n, can overflow for finite inputs.
    widths = [char.width for char in chars]
    largest = max(widths)
    return largest * (fsum(width / largest for width in widths) / len(widths))


def _rescale(value, reference_size, extent) -> float:
    # Keep intermediate products and quotients in range; only the final
    # scaled coordinate may underflow/overflow. This also avoids overflowing
    # value * reference_size when value / extent is comfortably representable.
    value_m, value_e = frexp(value)
    size_m, size_e = frexp(reference_size)
    extent_m, extent_e = frexp(extent)
    return ldexp(value_m * size_m / extent_m, value_e + size_e - extent_e)


def normalize(chars: list[Character], width: float, height: float,
              reference_size: int) -> list[Character]:
    if not all(_positive_finite(v) for v in (width, height, reference_size)):
        raise ValueError("positive finite image dimensions / reference_size required")
    _check_chars(chars)
    try:
        scaled = [Character(c.id, (
            _rescale(c.bbox[0], reference_size, width),
            _rescale(c.bbox[1], reference_size, height),
            _rescale(c.bbox[2], reference_size, width),
            _rescale(c.bbox[3], reference_size, height),
        ), c.order) for c in chars]
    except OverflowError as error:
        raise ValueError("Normalized bbox is outside the finite coordinate range") from error
    _check_chars(scaled)
    return scaled


def top_right(ids: set[int], chars: list[Character]) -> int:
    """Highest character near the rightmost column (an implementation choice)."""
    if not ids:
        raise ValueError("top_right requires at least one candidate")
    rightmost = max(chars[i].cx for i in ids)
    mean_width = _mean_width([chars[i] for i in ids])
    candidates = [i for i in sorted(ids)
                  if chars[i].cx >= rightmost - 0.5 * mean_width]
    return min(candidates, key=lambda i: _geometry_key(chars[i]))


def forward_candidates(current: int, available: set[int],
                       chars: list[Character]) -> list[int]:
    """Nearest down-page positions, with geometry-only ties."""
    c = chars[current]
    return sorted((i for i in sorted(available) if chars[i].cy > c.cy),
                  key=lambda i: (hypot(chars[i].cx - c.cx, chars[i].cy - c.cy),
                                 abs(chars[i].cx - c.cx), _geometry_key(chars[i])))


def simple_rules(chars: list[Character], cfg: RuleConfig | None = None) -> list[str]:
    cfg = cfg or RuleConfig()
    _check_chars(chars)
    if not _positive_finite(cfg.fixed_distance, allow_zero=True):
        raise ValueError("fixed_distance must be finite and nonnegative")
    remaining = set(range(len(chars)))
    ordered = []
    while remaining:
        current = top_right(remaining, chars)
        remaining.remove(current)
        ordered.append(chars[current].id)
        while True:
            nexts = forward_candidates(current, remaining, chars)
            if not nexts:
                break
            candidate = nexts[0]
            if hypot(chars[current].cx - chars[candidate].cx,
                     chars[current].cy - chars[candidate].cy) > cfg.fixed_distance:
                break
            remaining.remove(candidate)
            ordered.append(chars[candidate].id)
            current = candidate
    return ordered


def _x_overlap_fraction(a: Character, b: Character) -> float:
    overlap = max(0.0, min(a.bbox[2], b.bbox[2]) - max(a.bbox[0], b.bbox[0]))
    return overlap / min(a.width, b.width)


def _warichu_pair(parent: int, available: set[int], chars: list[Character],
                  overlap: float) -> tuple[int, int] | None:
    """Find two smaller, side-by-side glyphs just below a wider parent.

    The 0.8 width ratio, three-parent-height search radius and 0.4 separation
    ratio are reconstruction choices: the paper gives none of those numbers.
    Return right and left children; never use an ID or GT rank for selection.
    """
    p = chars[parent]
    nearby = [i for i in sorted(available)
              if p.cy < chars[i].cy <= p.cy + 3.0 * p.height
              and chars[i].width < 0.8 * p.width
              and _x_overlap_fraction(chars[i], p) >= overlap]
    pairs = []
    for offset, a in enumerate(nearby):
        for b in nearby[offset + 1:]:
            ca, cb = chars[a], chars[b]
            # "same position in y" is approximated by overlapping y intervals.
            if min(ca.bbox[3], cb.bbox[3]) <= max(ca.bbox[1], cb.bbox[1]):
                continue
            if abs(ca.cx - cb.cx) < 0.4 * min(ca.width, cb.width):
                continue
            right, left = (a, b) if ca.cx > cb.cx else (b, a)
            pairs.append((right, left))
    return min(pairs, key=lambda pair: (
        max(chars[pair[0]].cy, chars[pair[1]].cy),
        min(chars[pair[0]].cy, chars[pair[1]].cy),
        _geometry_key(chars[pair[0]]), _geometry_key(chars[pair[1]]),
    ), default=None)


def _adaptive_start(available: set[int], chars: list[Character],
                    overlap: float) -> int:
    start = top_right(available, chars)
    # The right child can lie to the right of its parent center. In that case,
    # promote an unread wider parent that overlaps both children, not the child.
    parents = [i for i in sorted(available) if chars[i].cy < chars[start].cy
               and chars[start].width < 0.8 * chars[i].width
               and _x_overlap_fraction(chars[start], chars[i]) >= overlap]
    for parent in sorted(parents, key=lambda i: _geometry_key(chars[i])):
        pair = _warichu_pair(parent, available - {parent}, chars, overlap)
        if pair is not None and start in pair:
            return parent
    return start


def _warichu_block(parent: int, available: set[int], chars: list[Character],
                   overlap: float) -> list[int]:
    pair = _warichu_pair(parent, available, chars, overlap)
    if pair is None:
        return []
    right, left = pair
    p = chars[parent]
    first_y = min(chars[right].cy, chars[left].cy)
    # A wide glyph spanning both subcolumns terminates the split region and
    # must be read after BOTH subcolumns. This boundary is an approximation.
    joins = [i for i in available if chars[i].cy > max(chars[right].cy, chars[left].cy)
             and chars[i].width >= 0.8 * p.width
             and _x_overlap_fraction(chars[i], chars[right]) >= overlap
             and _x_overlap_fraction(chars[i], chars[left]) >= overlap]
    end_y = min((chars[i].cy for i in joins), default=float("inf"))
    children = [i for i in sorted(available)
                if first_y <= chars[i].cy < end_y
                and chars[i].width < 0.8 * p.width
                and _x_overlap_fraction(chars[i], p) >= overlap]
    right_column, left_column = [], []
    for i in children:
        # Assign a subcolumn by transverse proximity; a spatial tie belongs
        # to the right column. IDs/order labels have no role.
        if abs(chars[i].cx - chars[right].cx) <= abs(chars[i].cx - chars[left].cx):
            right_column.append(i)
        else:
            left_column.append(i)
    return (sorted(right_column, key=lambda i: _geometry_key(chars[i]))
            + sorted(left_column, key=lambda i: _geometry_key(chars[i])))


def adaptive_rules(chars: list[Character], cfg: RuleConfig | None = None) -> list[str]:
    cfg = cfg or RuleConfig()
    _check_chars(chars)
    if not _positive_finite(cfg.warichu_overlap) or cfg.warichu_overlap > 1:
        raise ValueError("warichu_overlap must be in (0, 1]")
    if not chars:
        return []
    remaining = set(range(len(chars)))
    out = []
    mean_width = _mean_width(chars)
    while remaining:
        current = _adaptive_start(remaining, chars, cfg.warichu_overlap)
        remaining.remove(current)
        out.append(chars[current].id)
        column = [current]
        while True:
            block = _warichu_block(current, remaining, chars, cfg.warichu_overlap)
            if block:
                for candidate in block:
                    remaining.remove(candidate)
                    out.append(chars[candidate].id)
                    column.append(candidate)
                current = block[-1]
            nexts = forward_candidates(current, remaining, chars)
            if not nexts:
                break
            candidate = nexts[0]
            dx = min(abs(chars[candidate].cx - chars[i].cx) for i in column)
            accept = (dx > mean_width if cfg.literal_adaptive_condition
                      else dx <= mean_width)
            if not accept:
                break
            remaining.remove(candidate)
            out.append(chars[candidate].id)
            column.append(candidate)
            current = candidate
    return out
