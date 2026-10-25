import math

import cv2
import numpy as np
from scipy.ndimage import find_objects, gaussian_filter
from skimage.morphology import h_maxima
from skimage.segmentation import watershed


BOX_REFINEMENT_VERSION = 'region-watershed-v2'
WATERSHED_DEFAULTS = {
    'bbox_refinement': 'watershed',
    'bbox_refine_padding_ratio': 0.04,
    'bbox_watershed_low_threshold': math.exp(-2.),
    'bbox_watershed_high_threshold': 0.6,
    'bbox_watershed_sigma': 0.6,
    'bbox_watershed_min_area': 3,
    'bbox_watershed_seed_method': 'local_maxima',
    'bbox_watershed_seed_prominence': 0.02,
    'bbox_watershed_local_contrast': 0.10,
    'bbox_watershed_seed_distance_ratio': 0.45,
    'bbox_watershed_merge_valley_ratio': 0.85,
    'bbox_watershed_max_seeds': 2048,
    'minimum_heatmap_peak': 0.05,
    'extent_refine_min_prominence': 0.02,
}
# Same exported names as box_refinement.py for callers selecting this module.
BOX_REFINEMENT_DEFAULTS = WATERSHED_DEFAULTS.copy()


def _settings(settings):
    cfg = dict(WATERSHED_DEFAULTS, **({} if settings is None else settings))
    low, high = (cfg['bbox_watershed_low_threshold'],
                 cfg['bbox_watershed_high_threshold'])
    if not 0 < low < 1 or not 0 < high < 1:
        raise ValueError('Watershed thresholds must be in (0, 1)')
    if cfg['bbox_watershed_seed_method'] == 'components' and low >= high:
        raise ValueError('Component seeds require low threshold < high threshold')
    for key in ('bbox_watershed_sigma', 'bbox_refine_padding_ratio'):
        if not np.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    for key in ('minimum_heatmap_peak', 'extent_refine_min_prominence'):
        if not np.isfinite(cfg[key]) or not 0 < cfg[key] <= 1:
            raise ValueError(f'{key} must be in (0, 1]')
    area = cfg['bbox_watershed_min_area']
    if type(area) is not int or area < 1:
        raise ValueError('bbox_watershed_min_area must be a positive integer')
    if cfg['bbox_watershed_seed_method'] not in ('local_maxima', 'components'):
        raise ValueError('bbox_watershed_seed_method must be local_maxima or components')
    for key in ('bbox_watershed_seed_prominence', 'bbox_watershed_local_contrast',
                'bbox_watershed_seed_distance_ratio', 'bbox_watershed_merge_valley_ratio'):
        if not np.isfinite(cfg[key]) or not 0 < cfg[key] < 1:
            raise ValueError(f'{key} must be in (0, 1)')
    if type(cfg['bbox_watershed_max_seeds']) is not int or cfg['bbox_watershed_max_seeds'] < 1:
        raise ValueError('bbox_watershed_max_seeds must be a positive integer')
    return cfg


def _heatmap(heatmap):
    heat = np.asarray(heatmap, dtype=np.float32)
    if heat.ndim != 2 or not heat.size or not np.isfinite(heat).all():
        raise ValueError('watershed_requires_finite_nonempty_2d_heatmap')
    return np.clip(heat, 0, 1)


def _peak_scale(heat, y, x, background):
    threshold = background + .5*(float(heat[y, x])-background)
    spans = []
    for profile, center in ((heat[y, :], x), (heat[:, x], y)):
        lo = hi = center
        while lo > 0 and profile[lo-1] >= threshold:
            lo -= 1
        while hi+1 < len(profile) and profile[hi+1] >= threshold:
            hi += 1
        spans.append(max(2., float(hi-lo+1)))
    # A connected neighbor can inflate the half-height span along one axis.
    # Cap only the NMS scale; the final box retains its measured aspect ratio.
    limit = 2*min(spans)
    return [min(s, limit) for s in spans]


def _local_markers(heat, background, cfg):
    maxima = h_maxima(heat, cfg['bbox_watershed_seed_prominence'])
    count, components = cv2.connectedComponents(maxima.astype(np.uint8), connectivity=8)
    if count-1 > cfg['bbox_watershed_max_seeds']:
        raise ValueError('watershed_seed_limit_exceeded')
    proposals = []
    for label, region in enumerate(find_objects(components), 1):
        if region is None:
            continue
        ys, xs = region
        local = np.where(components[region] == label, heat[region], -np.inf)
        py, px = np.unravel_index(int(np.argmax(local)), local.shape)
        y, x = int(ys.start+py), int(xs.start+px)
        peak = float(heat[y, x])
        if peak < cfg['minimum_heatmap_peak']:
            continue
        scale = _peak_scale(heat, y, x, background)
        radius = max(4, int(math.ceil(max(scale)*1.5)))
        patch = heat[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1]
        local_bg = max(background, float(np.percentile(patch, 5)))
        if peak-local_bg < max(cfg['extent_refine_min_prominence'],
                               cfg['bbox_watershed_local_contrast']*max(peak, 1e-6)):
            continue
        proposals.append((peak, y, x, scale, local_bg))
    retained = []
    for proposal in sorted(proposals, key=lambda p: (-p[0], p[1], p[2])):
        peak, y, x, scale, local_bg = proposal
        duplicate = False
        for other_peak, oy, ox, other_scale, other_bg in retained:
            distance = math.hypot((x-ox)/min(scale[0], other_scale[0]),
                                  (y-oy)/min(scale[1], other_scale[1]))
            if distance < cfg['bbox_watershed_seed_distance_ratio']:
                duplicate = True
                break
            if distance < 1.5:
                samples = max(2, int(math.ceil(math.hypot(x-ox, y-oy)))+1)
                yy = np.rint(np.linspace(y, oy, samples)).astype(int)
                xx = np.rint(np.linspace(x, ox, samples)).astype(int)
                base = min(local_bg, other_bg)
                valley = (float(heat[yy, xx].min())-base)/max(1e-6, min(peak, other_peak)-base)
                if valley >= cfg['bbox_watershed_merge_valley_ratio']:
                    duplicate = True
                    break
        if not duplicate:
            retained.append(proposal)
    markers = np.zeros(heat.shape, np.int32)
    seeds = []
    for label, (peak, y, x, scale, local_bg) in enumerate(retained, 1):
        markers[y, x] = label
        seeds.append(dict(label=label, x=x, y=y, peak=peak, background=local_bg,
                          edge_threshold=local_bg+cfg['bbox_watershed_low_threshold']*(peak-local_bg)))
    return markers, seeds


def _segment(heat, cfg):
    """Separate seed finding from per-character amplitude-normalized boundaries."""
    blurred = gaussian_filter(heat, cfg['bbox_watershed_sigma'], mode='nearest')
    background = float(np.percentile(blurred, 5))
    peak = float(blurred.max())
    prominence = peak - background
    low = background + cfg['bbox_watershed_low_threshold'] * prominence
    high = max(cfg['minimum_heatmap_peak'],
               background + cfg['bbox_watershed_high_threshold'] * prominence)
    metadata = dict(background=background, peak=peak, low_threshold=low,
                    high_threshold=high, marker_count=0)
    if (peak < cfg['minimum_heatmap_peak']
            or prominence < cfg['extent_refine_min_prominence']):
        return blurred, np.zeros(heat.shape, dtype=np.int32), metadata
    support = blurred > low
    if cfg['bbox_watershed_seed_method'] == 'components':
        cores = (blurred >= high) & support
        count, markers = cv2.connectedComponents(cores.astype(np.uint8), connectivity=8)
        seeds = []
        metadata['marker_count'] = count-1
    else:
        markers, seeds = _local_markers(blurred, background, cfg)
        metadata['marker_count'] = len(seeds)
        # A weak character must not disappear due to the strongest peak in its line.
        floor = background+cfg['bbox_watershed_low_threshold']*cfg['extent_refine_min_prominence']
        support = blurred > floor
        metadata['support_threshold'] = floor
    metadata['seed_method'] = cfg['bbox_watershed_seed_method']
    metadata['seeds'] = seeds
    if not metadata['marker_count']:
        return blurred, np.zeros(heat.shape, dtype=np.int32), metadata
    # Direct topographic flooding, rather than OpenCV's color-gradient watershed.
    labels = watershed(-blurred, markers, mask=support, connectivity=1)
    if seeds:
        # Flooding determines ownership; each seed's own response determines extent.
        thresholds = np.zeros(len(seeds)+1, np.float32)
        for seed in seeds:
            thresholds[seed['label']] = seed['edge_threshold']
        labels = np.where(blurred > thresholds[labels], labels, 0).astype(np.int32)
        for seed, region in zip(seeds, find_objects(labels, max_label=len(seeds))):
            if region is None:
                continue
            ys, xs = region
            selected = labels[region] == seed['label']
            _, parts = cv2.connectedComponents(selected.astype(np.uint8), connectivity=4)
            component = parts[seed['y']-ys.start, seed['x']-xs.start]
            view = labels[region]
            view[selected & (parts != component)] = 0
    return blurred, labels, metadata


def _regions(labels, cfg):
    """Find region slices without rescanning the entire map for every box."""
    areas = np.bincount(labels.ravel())
    return {label: bounds for label, bounds in enumerate(find_objects(labels), 1)
            if bounds is not None and areas[label] >= cfg['bbox_watershed_min_area']}


def _bounds(region, shape, padding_ratio):
    ys, xs = region
    padding = padding_ratio * min(xs.stop - xs.start, ys.stop - ys.start)
    lo = np.maximum([0., 0.], [xs.start - padding, ys.start - padding])
    hi = np.minimum([shape[1], shape[0]], [xs.stop + padding, ys.stop + padding])
    return lo, hi


def watershed_character_boxes(heatmap, vertical=True, settings=None):
    """Return region-only character detections, ordered along the reading axis.

    Each detection contains index, bbox (xywh), center (peak pixel center),
    score and watershed_label. Order assumes a single text line. No transcript
    is assigned; detection count is determined solely by the region heatmap.
    """
    cfg = _settings(settings)
    heat = _heatmap(heatmap)
    blurred, labels, metadata = _segment(heat, cfg)
    seeds = {s['label']: s for s in metadata.get('seeds', [])}
    boxes = []
    for label, region in _regions(labels, cfg).items():
        ys, xs = region
        local = np.where(labels[region] == label, blurred[region], -np.inf)
        py, px = np.unravel_index(int(np.argmax(local)), local.shape)
        lo, hi = _bounds(region, heat.shape, cfg['bbox_refine_padding_ratio'])
        seed = seeds.get(label)
        if seed:
            # Use the seed's center; region ownership can contain a stronger neighbor's tail.
            px, py = seed['x']-xs.start, seed['y']-ys.start
        warnings = []
        if seed and seed['background'] > .35*seed['peak']:
            warnings.append('watershed_high_background_response')
        edge = []
        if ys.start == 0:
            edge.extend(blurred[0, xs][labels[0, xs] == label])
        if ys.stop == heat.shape[0]:
            edge.extend(blurred[-1, xs][labels[-1, xs] == label])
        if xs.start == 0:
            edge.extend(blurred[ys, 0][labels[ys, 0] == label])
        if xs.stop == heat.shape[1]:
            edge.extend(blurred[ys, -1][labels[ys, -1] == label])
        if edge and max(edge) > .5*float(blurred[ys.start+py, xs.start+px]):
            warnings.append('watershed_region_touches_crop_edge')
        boxes.append(dict(bbox=[*lo.tolist(), *(hi - lo).tolist()],
                          center=[float(xs.start + px + .5), float(ys.start + py + .5)],
                          score=float(blurred[ys.start+py, xs.start+px]), watershed_label=int(label),
                          quality_warnings=warnings,
                          watershed_threshold=seed['edge_threshold'] if seed else metadata['low_threshold']))
    axis = 1 if vertical else 0
    boxes.sort(key=lambda box: (box['center'][axis], box['center'][1 - axis]))
    for index, box in enumerate(boxes):
        box['index'] = index
    return boxes


def refine_character_bounds(image, heatmap, vertical, settings, result):
    """Refine existing boxes with full-line watershed, keeping alignment intact.

    Inferred, weak, merged or ambiguously aligned characters keep their old
    boxes with audit reasons. Original boxes remain search limits, and original
    centers stay inside the refined boxes. Image is optional, used only to check
    shape. Mode 'ink_heatmap' is a legacy alias for 'watershed', without ink
    processing; 'off' returns the input unchanged.
    """
    mode = (settings or {}).get('bbox_refinement', 'watershed')
    if mode == 'off':
        return result
    if mode not in ('watershed', 'ink_heatmap'):
        raise ValueError('bbox_refinement must be off or watershed (legacy alias: ink_heatmap)')
    cfg = _settings(settings)
    refined = dict(result, bbox_refinement_version=BOX_REFINEMENT_VERSION,
                   bbox_refined_count=0)
    if not result.get('boxes'):
        return refined
    heat = _heatmap(heatmap)
    if image is not None and image.shape[:2] != heat.shape:
        raise ValueError('bbox_refinement_image_heatmap_mismatch')
    blurred, labels, metadata = _segment(heat, cfg)
    regions = _regions(labels, cfg)
    refined['bbox_watershed'] = dict(metadata, region_count=len(regions))
    height, width = heat.shape
    output, assignments = [], {}
    for original in result['boxes']:
        box = dict(original, bbox=list(original['bbox']))
        audit = dict(version=BOX_REFINEMENT_VERSION, mode='watershed', applied=False,
                     coordinate_space='line_crop_pixels',
                     original_bbox=list(original['bbox']), axes={})
        box['bbox_refinement'] = audit
        output.append(box)
        if original.get('source') == 'inferred':
            audit['reason'] = 'inferred_without_model_peak'
            continue
        if original.get('alignment_margin', float('inf')) < cfg.get('completion_min_alignment_margin', .25):
            audit['reason'] = 'ambiguous_alignment'
            continue
        bounds = np.asarray(original['bbox'], dtype=float)
        if bounds.shape != (4,) or not np.isfinite(bounds).all() or np.any(bounds[2:] <= 0):
            raise ValueError('invalid_character_bbox')
        x, y, w, h = bounds
        center = np.asarray(original.get('center', [x + w / 2, y + h / 2]), dtype=float)
        if (center.shape != (2,) or not np.isfinite(center).all()
                or np.any(center < bounds[:2]) or np.any(center > bounds[:2] + bounds[2:])):
            raise ValueError('invalid_character_center')
        # Search near the alignment anchor rather than jumping to a neighbor.
        left = max(0, int(math.floor(max(x, center[0] - max(1., .2 * w)))))
        right = min(width, int(math.ceil(min(x + w, center[0] + max(1., .2 * w)))))
        top = max(0, int(math.floor(max(y, center[1] - max(1., .2 * h)))))
        bottom = min(height, int(math.ceil(min(y + h, center[1] + max(1., .2 * h)))))
        if right <= left or bottom <= top:
            audit['reason'] = 'empty_search_region'
            continue
        local = blurred[top:bottom, left:right]
        py, px = np.unravel_index(int(np.argmax(local)), local.shape)
        label = int(labels[top + py, left + px])
        if local[py, px] < cfg['minimum_heatmap_peak'] or label not in regions:
            audit['reason'] = 'no_supported_watershed_region'
            continue
        audit['watershed_label'] = label
        assignments.setdefault(label, []).append((box, bounds, center))
    for label, matches in assignments.items():
        if len(matches) != 1:
            for box, _, _ in matches:
                box['bbox_refinement']['reason'] = 'shared_watershed_region'
            continue
        box, bounds, center = matches[0]
        audit = box['bbox_refinement']
        lo, hi = _bounds(regions[label], heat.shape, cfg['bbox_refine_padding_ratio'])
        lo = np.maximum(np.maximum(bounds[:2], 0), np.minimum(lo, center))
        hi = np.minimum(np.minimum(bounds[:2] + bounds[2:], [width, height]),
                        np.maximum(hi, center))
        if (np.any(hi - lo < np.maximum(2., .15 * bounds[2:]))
                or np.any(center < lo) or np.any(center > hi)):
            audit['reason'] = 'excessive_contraction_or_outside_crop'
            continue
        for axis in (0, 1):
            changed = max(abs(lo[axis] - bounds[axis]),
                          abs(hi[axis] - bounds[axis] - bounds[axis + 2])) >= .05
            audit['axes']['xy'[axis]] = dict(applied=bool(changed),
                reason='watershed_extent', source='region_watershed',
                candidate_range=[float(lo[axis]), float(hi[axis])])
        audit['applied'] = any(item['applied'] for item in audit['axes'].values())
        audit['reason'] = 'refined' if audit['applied'] else 'kept_original'
        if audit['applied']:
            box['bbox'] = [*lo.tolist(), *(hi - lo).tolist()]
            refined['bbox_refined_count'] += 1
    refined['boxes'] = output
    return refined
