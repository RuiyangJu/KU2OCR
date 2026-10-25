import math

import numpy as np

from extent_refinement import _crossing
from line_alignment import foreground, smooth

BOX_REFINEMENT_VERSION = 'local-ink-heatmap-v1'
BOX_REFINEMENT_DEFAULTS = {
    'bbox_refinement': 'ink_heatmap',
    'bbox_refine_padding_ratio': 0.04,
    'bbox_refine_min_ink_pixels': 3,
}


def _heat_extent(profile, seed, settings):
    """Decode a single local Gaussian shoulder; never extrapolate missing edges."""
    profile = smooth(np.clip(profile, 0, 1), .6)
    if len(profile) < 5:
        return None, 'too_small'
    radius = max(1, int(round(len(profile) * .15)))
    lo, hi = max(0, seed-radius), min(len(profile), seed+radius+1)
    peak = lo + int(np.argmax(profile[lo:hi]))
    background = float(np.percentile(profile, 5))
    prominence = float(profile[peak]) - background
    if (profile[peak] < settings.get('minimum_heatmap_peak', .05)
            or prominence < settings.get('extent_refine_min_prominence', .02)):
        return None, 'weak_response'
    if background > .35 * float(profile[peak]):
        return None, 'high_background_response'
    threshold = background + settings.get('extent_refine_relative_level', math.exp(-2.)) * prominence
    left = _crossing(profile, peak, 0, threshold, -1)
    right = _crossing(profile, peak, len(profile)-1, threshold, 1)
    if left is None or right is None:
        return None, 'unbounded_or_merged_response'
    half_left = _crossing(profile, peak, 0, background+.5*prominence, -1)
    half_right = _crossing(profile, peak, len(profile)-1, background+.5*prominence, 1)
    if half_left is None or half_right is None:
        return None, 'unbounded_half_response'
    asymmetry = (peak+.5-left) / max(1e-6, right-peak-.5)
    expected = math.sqrt(math.log(settings.get('extent_refine_relative_level', math.exp(-2.))) / math.log(.5))
    shoulders = (right-left) / max(1e-6, half_right-half_left)
    lv = profile[max(0, int(math.floor(left-.5))):peak+1][::-1]
    rv = profile[peak:min(len(profile), int(math.ceil(right-.5)))+1]
    rebound = max(float(np.maximum(np.diff(lv), 0).max(initial=0)),
                  float(np.maximum(np.diff(rv), 0).max(initial=0)))
    if (not .3 <= asymmetry <= 3.33 or rebound > .2*prominence
            or not .7*expected <= shoulders <= 1.5*expected):
        return None, 'irregular_response_shape'
    return (float(left), float(right)), 'local_gaussian_extent'


def refine_character_bounds(image, heatmap, vertical, settings, result):
    settings = dict(BOX_REFINEMENT_DEFAULTS, **settings)
    mode = settings['bbox_refinement']
    if mode not in ('off', 'ink', 'ink_heatmap'):
        raise ValueError('bbox_refinement must be off, ink, or ink_heatmap')
    if mode == 'off':
        return result
    result = dict(result, bbox_refinement_version=BOX_REFINEMENT_VERSION,
                  bbox_refined_count=0)
    if not result.get('boxes'):
        return result
    if image is None:
        result['bbox_refinement_reason'] = 'image_required'
        return result
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if image.shape[:2] != heatmap.shape or not np.isfinite(heatmap).all():
        raise ValueError('bbox_refinement_image_heatmap_mismatch')
    mask, _ = foreground(image, vertical)
    if not vertical:
        mask = mask.T
    height, width = heatmap.shape
    cross_axis = 0 if vertical else 1
    output = []
    for original in result['boxes']:
        box = dict(original, bbox=list(original['bbox']))
        audit = dict(version=BOX_REFINEMENT_VERSION, mode=mode, applied=False,
                     coordinate_space='line_crop_pixels',
                     original_bbox=list(original['bbox']), axes={})
        box['bbox_refinement'] = audit
        output.append(box)
        if original.get('source') == 'inferred':
            audit['reason'] = 'inferred_without_model_peak'
            continue
        if original.get('alignment_margin', float('inf')) < settings.get('completion_min_alignment_margin', .25):
            audit['reason'] = 'ambiguous_alignment'
            continue
        x, y, w, h = map(float, original['bbox'])
        starts, ends = np.array([x, y]), np.array([x+w, y+h])
        left, top = max(0, int(math.floor(x))), max(0, int(math.floor(y)))
        right, bottom = min(width, int(math.ceil(x+w))), min(height, int(math.ceil(y+h)))
        local_mask = mask[top:bottom, left:right]
        if local_mask.size == 0:
            audit['reason'] = 'empty_search_region'
            continue
        yy, xx = np.nonzero(local_mask)
        if len(xx) < settings['bbox_refine_min_ink_pixels']:
            audit['reason'] = 'insufficient_ink_support'
            continue
        # Protect every detected foreground pixel, not just the largest component.
        ink_lo = np.array([left+int(xx.min()), top+int(yy.min())], dtype=float)
        ink_hi = np.array([left+int(xx.max())+1, top+int(yy.max())+1], dtype=float)
        padding = max(1., settings['bbox_refine_padding_ratio'] * min(w, h))
        ink_lo = np.maximum(starts, ink_lo-padding)
        ink_hi = np.minimum(ends, ink_hi+padding)
        if np.any(ink_hi <= ink_lo):
            audit['reason'] = 'invalid_ink_geometry'
            continue
        audit['ink_bbox'] = [float(ink_lo[0]), float(ink_lo[1]),
                             float(ink_hi[0]-ink_lo[0]), float(ink_hi[1]-ink_lo[1])]
        local_heat = heatmap[top:bottom, left:right]
        center = original.get('center', [x+w/2, y+h/2])
        # Select a local peak near the existing character center, not across a line.
        sx = int(np.clip(math.floor(center[0])-left, 0, right-left-1))
        sy = int(np.clip(math.floor(center[1])-top, 0, bottom-top-1))
        rx, ry = max(1, int(.2*w)), max(1, int(.2*h))
        xa, xb = max(0, sx-rx), min(right-left, sx+rx+1)
        ya, yb = max(0, sy-ry), min(bottom-top, sy+ry+1)
        py, px = np.unravel_index(int(np.argmax(local_heat[ya:yb, xa:xb])), (yb-ya, xb-xa))
        px, py = int(px+xa), int(py+ya)
        # Narrow center strips avoid neighboring characters contaminating profiles.
        xband, yband = max(1, int(.04*w)), max(1, int(.04*h))
        profiles = [local_heat[max(0, py-yband):min(bottom-top, py+yband+1), :].max(axis=0),
                    local_heat[:, max(0, px-xband):min(right-left, px+xband+1)].max(axis=1)]
        seeds, offsets = [px, py], [left, top]
        axes = [cross_axis] if mode == 'ink' else [0, 1]
        for axis in axes:
            candidate = None
            if mode == 'ink_heatmap':
                candidate, reason = _heat_extent(profiles[axis], seeds[axis], settings)
            else:
                reason = 'ink_only'
            if candidate is not None:
                # Model geometry may include meaningful margins; ink protects strokes.
                lo = min(offsets[axis]+candidate[0], ink_lo[axis])
                hi = max(offsets[axis]+candidate[1], ink_hi[axis])
                source = 'heatmap_and_ink'
            elif axis == cross_axis:
                lo, hi = ink_lo[axis], ink_hi[axis]
                source = 'ink_fallback' if mode == 'ink_heatmap' else 'ink'
            else:
                audit['axes']['xy'[axis]] = dict(applied=False, reason=reason, source='original')
                continue
            # Export validation and reading order use the original model center.
            # Keep it inside the refined box without moving alignment anchors.
            lo, hi = min(lo, center[axis]), max(hi, center[axis])
            lo, hi = max(starts[axis], lo), min(ends[axis], hi)
            extent = ends[axis]-starts[axis]
            # Extreme contractions need review; never force a square aspect ratio.
            if hi-lo < max(2., .15*extent):
                audit['axes']['xy'[axis]] = dict(applied=False, reason='excessive_contraction', source='original')
                continue
            changed = max(abs(lo-starts[axis]), abs(hi-ends[axis])) >= .05
            audit['axes']['xy'[axis]] = dict(applied=bool(changed), reason=reason,
                                             source=source, candidate_range=[float(lo), float(hi)])
            if changed:
                box['bbox'][axis], box['bbox'][axis+2] = float(lo), float(hi-lo)
        audit['applied'] = any(a['applied'] for a in audit['axes'].values())
        audit['reason'] = 'refined' if audit['applied'] else 'kept_original'
        if audit['applied']:
            result['bbox_refined_count'] += 1
    result['boxes'] = output
    return result
