import math

import numpy as np

from line_alignment import foreground, smooth


EXTENT_DEFAULTS = {
    'heatmap_extent_refinement': True,
    'extent_refine_weight': 0.25,
    'extent_refine_max_edge_shift': 0.10,
    # Relative response at the edge of a sigma=.25 training Gaussian.
    'extent_refine_relative_level': math.exp(-2.),
    'extent_refine_min_prominence': 0.02,
}


def _crossing(profile, peak, limit, threshold, direction):
    """First outward crossing, interpolated in original crop coordinates."""
    previous = peak
    for index in range(peak + direction, limit + direction, direction):
        if profile[index] <= threshold:
            fraction = (profile[previous] - threshold) / max(
                1e-12, profile[previous] - profile[index])
            return float(previous + .5 + direction * fraction)
        previous = index
    return None


def refine_extents(image, heatmap, vertical, settings, result):
    if not settings['heatmap_extent_refinement']:
        return result
    result = dict(result, extent_refined_count=0)
    if not result.get('boxes'):
        return result
    if image is None:
        result['extent_refinement_reason'] = 'image_required'
        return result
    if image.shape[:2] != heatmap.shape:
        raise ValueError('extent_image_heatmap_shape_mismatch')
    if settings['extent_refine_weight'] == 0 or settings['extent_refine_max_edge_shift'] == 0:
        result['extent_refinement_reason'] = 'zero_adjustment'
        return result

    oriented = heatmap if vertical else heatmap.T
    length, width = oriented.shape
    raw_profile = np.clip(oriented, 0, 1).max(axis=1)
    profile = smooth(raw_profile, .6)
    # Spatial background pixels replace a fixed absolute color cutoff.
    background = float(np.percentile(np.clip(oriented, 0, 1), 5))
    mask, _ = foreground(image, vertical)
    ink = mask.sum(axis=1)
    axis = 1 if vertical else 0
    centers = np.array([box['center'][axis] for box in result['boxes']], dtype=float)
    boxes = []
    for i, original in enumerate(result['boxes']):
        box = dict(original)
        box['bbox'] = list(original['bbox'])
        boxes.append(box)
        audit = dict(applied=False, axis='y' if vertical else 'x',
                     original_bbox=list(original['bbox']))
        box['extent_refinement'] = audit

        def keep(reason):
            audit['reason'] = reason

        if box.get('source') == 'inferred':
            keep('inferred_without_model_peak')
            continue
        if box.get('alignment_margin', float('inf')) < settings['completion_min_alignment_margin']:
            keep('ambiguous_center')
            continue
        top = float(box['bbox'][axis])
        size = float(box['bbox'][axis + 2])
        bottom, center = top + size, centers[i]
        if size < 6:
            keep('too_small')
            continue
        # A neighboring center cannot become this character's outer shoulder.
        lower, upper = max(.5, top - .35*size), min(length-.5, bottom + .35*size)
        if i:
            lower = max(lower, centers[i-1] + .2*(center-centers[i-1]))
        if i+1 < len(centers):
            upper = min(upper, centers[i+1] - .2*(centers[i+1]-center))
        lo, hi = int(math.ceil(lower-.5)), int(math.floor(upper-.5))
        near_lo = max(lo, int(math.ceil(center-.12*size-.5)))
        near_hi = min(hi, int(math.floor(center+.12*size-.5)))
        if near_hi < near_lo or hi-lo < 4:
            keep('insufficient_context')
            continue
        peak = near_lo + int(np.argmax(profile[near_lo:near_hi+1]))
        prominence = float(profile[peak])-background
        residual = raw_profile[lo:hi+1]-profile[lo:hi+1]
        noise = float(1.4826*np.median(np.abs(residual-np.median(residual))))
        if prominence < max(settings['extent_refine_min_prominence'], 4*noise):
            keep('low_prominence')
            continue
        if background > .35*float(profile[peak]):
            keep('high_background_response')
            continue
        threshold = background + settings['extent_refine_relative_level']*prominence
        left = _crossing(profile, peak, lo, threshold, -1)
        right = _crossing(profile, peak, hi, threshold, 1)
        if left is None or right is None:
            keep('unbounded_or_merged_response')
            continue
        half_threshold = background + .5*prominence
        half_left = _crossing(profile, peak, lo, half_threshold, -1)
        half_right = _crossing(profile, peak, hi, half_threshold, 1)
        peak_position = peak+.5
        asymmetry = (peak_position-left)/max(1e-6, right-peak_position)
        expected_ratio = math.sqrt(math.log(settings['extent_refine_relative_level']) / math.log(.5))
        shoulder_ratio = (right-left)/max(1e-6, half_right-half_left)
        left_values = profile[max(lo, int(math.floor(left-.5))):peak+1][::-1]
        right_values = profile[peak:min(hi, int(math.ceil(right-.5)))+1]
        rebound = max(float(np.maximum(np.diff(left_values), 0).max(initial=0)),
                      float(np.maximum(np.diff(right_values), 0).max(initial=0)))
        if (not .35 <= asymmetry <= 2.85 or rebound > .15*prominence
                or not .75*expected_ratio <= shoulder_ratio <= 1.4*expected_ratio):
            keep('irregular_response_shape')
            continue
        target_top = peak_position-(peak_position-left)*(1+settings['overlap_fraction'])
        target_bottom = peak_position+(right-peak_position)*(1+settings['overlap_fraction'])
        if not .4*size <= target_bottom-target_top <= 1.8*size:
            keep('scale_disagreement')
            continue

        first, last = max(0, int(math.floor(top))), min(length, int(math.ceil(bottom)))
        active = np.flatnonzero(ink[first:last] >= max(1., .02*width)) + first
        if not len(active) or float(ink[first:last].sum()) < max(3., .01*size*width):
            keep('insufficient_ink_support')
            continue
        weight = settings['extent_refine_weight']
        limit = settings['extent_refine_max_edge_shift']*size
        new_top = top + float(np.clip(weight*(target_top-top), -limit, limit))
        new_bottom = bottom + float(np.clip(weight*(target_bottom-bottom), -limit, limit))
        # Protect substantial ink rows already included by the original box.
        protected_top = max(top, float(active[0])-1.)
        protected_bottom = min(bottom, float(active[-1])+2.)
        new_top = min(new_top, protected_top)
        new_bottom = max(new_bottom, protected_bottom)
        # Expansion needs ink in the added band, not merely a broad heat tail.
        if new_top < top:
            a, b = max(0, int(math.ceil(new_top-.5))), max(0, int(math.ceil(top-.5)))
            if not np.any(ink[a:b] >= max(1., .02*width)):
                new_top = top
        if new_bottom > bottom:
            a, b = min(length, int(math.ceil(bottom-.5))), min(length, int(math.ceil(new_bottom-.5)))
            if not np.any(ink[a:b] >= max(1., .02*width)):
                new_bottom = bottom
        # Context limits restrict expansion; they must not force contraction.
        new_top = max(0., new_top, min(top, lower))
        new_bottom = min(float(length), new_bottom, max(bottom, upper))
        if (new_bottom <= new_top or not new_top <= center <= new_bottom
                or abs(new_top-top) > limit+1e-6 or abs(new_bottom-bottom) > limit+1e-6):
            keep('geometry_guard')
            continue
        audit.update(candidate_axis_range=[float(target_top), float(target_bottom)],
                     relative_level=float(settings['extent_refine_relative_level']),
                     prominence=prominence)
        if max(abs(new_top-top), abs(new_bottom-bottom)) < .05:
            keep('ink_protected_or_already_matched')
            continue
        box['bbox'][axis] = float(new_top)
        box['bbox'][axis+2] = float(new_bottom-new_top)
        audit.update(applied=True, reason='reliable_heatmap_extent')
        result['extent_refined_count'] += 1
    result['boxes'] = boxes
    return result
