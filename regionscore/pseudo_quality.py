import math

import cv2
import numpy as np

from line_alignment import foreground

QUALITY_VERSION = 'trusted-line-v2'
QUALITY_DEFAULTS = {
    'pseudo_cross_residual_ratio': 0.45,
    'pseudo_min_center_gap_ratio': 0.35,
    'pseudo_max_center_gap_ratio': 3.0,
    'pseudo_max_box_iou': 0.55,
    'pseudo_max_aspect_ratio': 25.0,
    'pseudo_max_extent_ratio': 2.5,
    'pseudo_min_ink_pixels': 3,
    'pseudo_max_ink_overflow': 0.08,
    'supervision_background_margin_ratio': 0.10,
    'supervision_background_contrast_threshold': 3.0,
    'supervise_trusted_background': True,
}


def validate_quality_settings(settings):
    cfg = dict(QUALITY_DEFAULTS, **settings)
    for key in QUALITY_DEFAULTS:
        if not np.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if not 0 < cfg['pseudo_min_center_gap_ratio'] < cfg['pseudo_max_center_gap_ratio']:
        raise ValueError('Invalid pseudo-label center gap ratios')
    for key in ('pseudo_max_box_iou', 'pseudo_max_ink_overflow'):
        if not 0 < cfg[key] < 1:
            raise ValueError(f'{key} must be in (0, 1)')
    for key in ('pseudo_max_aspect_ratio', 'pseudo_max_extent_ratio'):
        if cfg[key] <= 1:
            raise ValueError(f'{key} must exceed 1')
    if type(cfg['pseudo_min_ink_pixels']) is not int or cfg['pseudo_min_ink_pixels'] < 1:
        raise ValueError('pseudo_min_ink_pixels must be a positive integer')
    if type(cfg['supervise_trusted_background']) is not bool:
        raise ValueError('supervise_trusted_background must be boolean')
    if not 0 < cfg['supervision_background_contrast_threshold'] <= 255:
        raise ValueError('supervision_background_contrast_threshold must be in (0, 255]')
    return cfg


def layout_warnings(boxes, vertical, settings):
    if not boxes:
        return []
    cfg = dict(QUALITY_DEFAULTS, **settings)
    b = np.asarray([box['bbox'] for box in boxes], dtype=float)
    c = np.asarray([box['center'] for box in boxes], dtype=float)
    if (not np.isfinite(b).all() or not np.isfinite(c).all() or (b[:, 2:] <= 0).any()):
        return ['invalid_character_geometry']
    axis, cross = (1, 0) if vertical else (0, 1)
    warnings = []
    if (b[:, 2:].max(axis=1)/b[:, 2:].min(axis=1) > cfg['pseudo_max_aspect_ratio']).any():
        warnings.append('extreme_character_aspect_ratio')
    if len(boxes) >= 3:
        median_size = np.maximum(1., np.median(b[:, 2:], axis=0))
        if (b[:, 2:]/median_size > cfg['pseudo_max_extent_ratio']).any():
            warnings.append('abnormal_character_extent')
    if len(boxes) > 1:
        gaps = np.diff(c[:, axis])
        sizes = (b[:-1, axis+2] + b[1:, axis+2])/2
        ratios = gaps/np.maximum(sizes, 1.)
        if (gaps <= 0).any():
            warnings.append('ambiguous_multitrack_layout')
        if (ratios < cfg['pseudo_min_center_gap_ratio']).any():
            warnings.append('duplicate_or_multitrack_regions')
        if (ratios > cfg['pseudo_max_center_gap_ratio']).any():
            warnings.append('abnormal_character_spacing')
        cross_size = (b[:-1, cross+2]+b[1:, cross+2])/2
        if ((np.abs(np.diff(c[:, cross])) > .8*cross_size) & (ratios < 1.)).any():
            warnings.append('ambiguous_multitrack_layout')
    if len(boxes) >= 3 and np.ptp(c[:, axis]) > 0:
        # A slanted single track is allowed; alternating parallel tracks are not.
        t = (c[:, axis]-c[:, axis].mean())/max(1., np.ptp(c[:, axis]))
        fit = np.polyval(np.polyfit(t, c[:, cross], 1), t)
        scale = max(1., float(np.median(b[:, cross+2])))
        if np.max(np.abs(c[:, cross]-fit))/scale > cfg['pseudo_cross_residual_ratio']:
            warnings.append('ambiguous_multitrack_layout')
    for i in range(len(b)):
        other = b[i+1:]
        if not len(other):
            continue
        intersection = np.maximum(0, np.minimum(b[i, :2]+b[i, 2:], other[:, :2]+other[:, 2:])
                                  - np.maximum(b[i, :2], other[:, :2])).prod(axis=1)
        union = b[i, 2:].prod()+other[:, 2:].prod(axis=1)-intersection
        if (intersection/np.maximum(union, 1e-9) > cfg['pseudo_max_box_iou']).any():
            warnings.append('duplicate_character_regions')
            break
    return sorted(set(warnings))


def box_ink_warnings(image, boxes, vertical, settings):
    """Check support and detached ink near each box; do not expand into all ink."""
    if image is None or not boxes:
        return []
    cfg = dict(QUALITY_DEFAULTS, **settings)
    ink, _ = foreground(image, vertical)
    if not vertical:
        ink = ink.T
    height, width = ink.shape
    warnings = []
    for box in boxes:
        x, y, w, h = box['bbox']
        l, t = max(0, math.floor(x)), max(0, math.floor(y))
        r, d = min(width, math.ceil(x+w)), min(height, math.ceil(y+h))
        inside = int(ink[t:d, l:r].sum())
        reasons = list(box.get('quality_warnings', []))
        if inside < cfg['pseudo_min_ink_pixels']:
            reasons.append('insufficient_ink_support')
        margin = max(1, int(round(.12*min(w, h))))
        # Check only across the text line, avoiding the adjacent character above/below.
        if vertical:
            ll, rr, tt, dd = max(0, l-margin), min(width, r+margin), t, d
        else:
            ll, rr, tt, dd = l, r, max(0, t-margin), min(height, d+margin)
        outside = int(ink[tt:dd, ll:rr].sum())-inside
        if outside > max(2, cfg['pseudo_max_ink_overflow']*max(1, inside)):
            reasons.append('possible_clipped_strokes')
        box['quality_warnings'] = sorted(set(reasons))
        warnings.extend(reasons)
    return sorted(set(warnings))


def finalize_line(result, characters, vertical, settings, *, image=None, ignored_punctuation_count=0):
    """Keep raw candidates, and assign GT only to complete, quality-checked lines."""
    cfg = dict(QUALITY_DEFAULTS, **settings)
    out = dict(result)
    expected = len(characters)
    candidates = [dict(b) for b in result.get('candidate_boxes', result.get('boxes', []))]
    boxes = [dict(b) for b in result.get('boxes', [])]
    raw = int(result.get('raw_detected_count', len(candidates)))
    warnings = list(result.get('quality_warnings', []))
    if len(boxes) != expected:
        warnings.append(result.get('reason') or 'character_count_mismatch')
    if ignored_punctuation_count:
        warnings.append('punctuation_alignment_requires_review')
    if any(b.get('source') == 'inferred' for b in candidates):
        warnings.append('inferred_character_requires_review')
    if result.get('alignment_status') not in (None, 'gt_order') and boxes:
        warnings.append('unresolved_character_alignment')
    warnings.extend(layout_warnings(candidates, vertical, cfg))
    for candidate in candidates:
        warnings.extend(candidate.get('quality_warnings', []))
    warnings.extend(box_ink_warnings(image, candidates, vertical, cfg))
    scores = [b.get('score', 0.) for b in candidates]
    if scores and min(scores) < cfg.get('peak_threshold', .2):
        warnings.append('weak_character_peaks')
    if scores and np.mean(scores) < cfg.get('minimum_mean_peak', .4):
        warnings.append('low_mean_response')
    for b in candidates:
        b['text'] = None
        for key in ('unicode', 'label_text', 'raw_text', 'gt_start', 'gt_end', 'classification'):
            b.pop(key, None)
    warnings = sorted(set(warnings))
    trusted = bool(expected and len(boxes) == expected and not warnings)
    out.update(quality_version=QUALITY_VERSION, candidate_boxes=candidates,
               raw_detected_count=raw, raw_missing_count=max(0, expected-raw),
               raw_excess_count=max(0, raw-expected), accepted_count=expected if trusted else 0,
               rejected_gt_count=0 if trusted else expected, training_eligible=trusted,
               quality_warnings=warnings, quality='normal' if trusted else 'low_confidence',
               supervise_trusted_background=cfg['supervise_trusted_background'],
               supervision_background_contrast_threshold=cfg['supervision_background_contrast_threshold'],
               supervision_background_margin_ratio=cfg['supervision_background_margin_ratio'])
    if not trusted:
        out.update(status='rejected', reason=warnings[0] if warnings else 'no_character_boxes',
                   boxes=[], detected_count=0, missing_count=expected,
                   observed_count=0, inferred_count=0, alignment_status='unresolved')
    else:
        for i, b in enumerate(boxes):
            b.update(index=i, text=characters[i], source='observed')
        out.update(status='accepted', reason=None, boxes=boxes, detected_count=expected,
                   missing_count=0, observed_count=expected, inferred_count=0, alignment_status='gt_order')
    return out


def trusted_line(line):
    return (line.get('status') == 'accepted'
            and line.get('alignment_status') == 'gt_order'
            and line.get('training_eligible', True)
            and line.get('quality') != 'low_confidence'
            and not line.get('quality_warnings')
            and not line.get('ignored_punctuation_count', 0)
            and not line.get('inferred_count', 0)
            and bool(line.get('boxes')))


def supervision_mask(image, boxes, *, vertical=True, trusted_complete=False, margin_ratio=.1,
                     contrast_threshold=3.):
    """Known boxes + clean line background; unassigned ink and its neighborhood stay ignored."""
    height, width = image.shape[:2]
    valid = np.zeros((height, width), np.uint8)
    for box in boxes:
        x, y, w, h = box
        valid[max(0, math.floor(y)):min(height, math.ceil(y+h)),
              max(0, math.floor(x)):min(width, math.ceil(x+w))] = 255
    if trusted_complete and boxes:
        ink, _ = foreground(image, vertical)
        if not vertical:
            ink = ink.T
        # The alignment foreground threshold can omit faded strokes. Treat weaker
        # local dark marks as unknown too, before labeling clean background.
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        short = width if vertical else height
        size = max(3, int(round(short*1.5)) | 1)
        paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
        faint = cv2.subtract(paper, gray) >= contrast_threshold
        ink = (ink > 0) | faint
        unknown = ((ink > 0) & (valid == 0)).astype(np.uint8)
        radius = max(1, int(round(margin_ratio*np.median([min(b[2:]) for b in boxes]))))
        uncertain = cv2.dilate(unknown, np.ones((2*radius+1, 2*radius+1), np.uint8)) > 0
        valid[(ink == 0) & ~uncertain] = 255
        # Even a detached mark adjacent to a box must not become a false negative.
        valid[uncertain] = 0
    return valid
