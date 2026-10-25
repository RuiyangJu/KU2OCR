import math

import cv2
import numpy as np

ALIGNMENT_VERSION = 'image-sequence-v1'
ALIGNMENT_DEFAULTS = {
    'gap_completion': True,
    'completion_min_ink_support': 0.25,
    'completion_min_alignment_margin': 0.25,
    'completion_spacing_weight': 1.0,
    'completion_min_retained_peak_ratio': 0.65,
}


def smooth(values, sigma):
    radius = max(1, int(math.ceil(3 * sigma)))
    xx = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (xx / max(sigma, .3)) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(values, (radius, radius), mode='edge'), kernel, mode='valid')


def foreground(image, vertical):
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('alignment_requires_rgb_image')
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = gray if vertical else gray.T
    length, width = gray.shape
    size = max(3, int(round(width * 1.5)) | 1)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    contrast = cv2.subtract(background, gray)
    threshold, _ = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = max(8., float(threshold))
    mask = (contrast > threshold).astype(np.uint8)
    strict = (contrast > threshold * 1.2).astype(np.uint8)
    # Remove thin rules only at the crop edges and spanning most of a long line.
    # Interior strokes and ordinary disconnected character components are retained.
    if length > 3 * width and mask.any():
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if h > .75 * length and w <= max(1, .12 * width) and (x < .08 * width or x+w > .92 * width):
                selected = labels == label
                mask[selected] = 0
                strict[selected] = 0
    return mask, strict


def window_mean(values, positions, half_width):
    left = np.maximum(0, np.floor(positions - half_width).astype(int))
    right = np.minimum(len(values), np.ceil(positions + half_width).astype(int))
    prefix = np.r_[0., np.cumsum(values, dtype=np.float64)]
    return (prefix[right] - prefix[left]) / np.maximum(1, right-left)


def maxima(values):
    indices = np.flatnonzero((values >= np.r_[-np.inf, values[:-1]])
                             & (values >= np.r_[values[1:], -np.inf]))
    if not len(indices):
        return indices
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return np.array([run[len(run)//2] for run in runs], dtype=int)


def pitch_curve(length, positions, pitch):
    result = np.full(length, pitch, np.float64)
    if len(positions) >= 2:
        distances = np.diff(positions)
        valid = distances >= .55 * pitch
        distances = distances[valid]
        mids = ((positions[:-1]+positions[1:])/2)[valid]
        if len(distances):
            steps = np.maximum(1, np.rint(distances / pitch))
            local = np.clip(distances / steps, .65 * pitch, 1.5 * pitch)
            result = np.interp(np.arange(length)+.5, mids, local)
            result = smooth(result, max(.5, pitch*.4))
    return result


def neighbors(positions, distance, forward):
    arrays = []
    for i, center in enumerate(positions):
        if forward:
            lo, hi = i+1, int(np.searchsorted(positions, center+distance, side='right'))
        else:
            lo, hi = int(np.searchsorted(positions, center-distance)), i
        arrays.append(np.arange(lo, hi, dtype=np.int32))
    width = max(1, max(map(len, arrays)))
    table = np.zeros((len(positions), width), dtype=np.int32)
    valid = np.zeros_like(table, dtype=bool)
    for i, values in enumerate(arrays):
        table[i, :len(values)] = values
        valid[i, :len(values)] = True
    return table, valid


def has_multiple_tracks(heatmap, pitch):
    """Reject clear parallel heatmap tracks, rather than flatten them into one line."""
    length, width = heatmap.shape
    if width < 8 or float(heatmap.max()) < .2:
        return False
    active = (heatmap > max(.12, .45*float(heatmap.max()))).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(active, 8)
    components = [(centers[i,0], centers[i,1]) for i in range(1,count)
                  if stats[i,4] >= max(3., .02*pitch*width)
                  and stats[i,2] < .55*width and stats[i,3] >= .12*pitch]
    if len(components) < 6:
        return False
    components = np.array(sorted(components))
    split = int(np.argmax(np.diff(components[:,0])))+1
    if (split < 3 or len(components)-split < 3
            or components[split,0]-components[split-1,0] < .25*width):
        return False
    left, right = components[:split,1], components[split:,1]
    overlap = min(left.max(),right.max())-max(left.min(),right.min())
    return bool(overlap > .5*length)


def monotone_path(positions, unary, local_pitch, expected, gap_hints, weight):
    """Sparse forward/backward DP and displacement-aware alternative-path margins."""
    number, count = len(expected), len(positions)
    pitch = float(np.median(local_pitch))
    reach = max(3.2, 2.8 + float(np.max(gap_hints))) * float(np.max(local_pitch))
    parents, parent_valid = neighbors(positions, reach, False)
    children, child_valid = neighbors(positions, reach, True)
    pd = positions[:, None]-positions[parents]
    cd = positions[children]-positions[:, None]
    pp = (local_pitch[:, None]+local_pitch[parents])/2
    cp = (local_pitch[:, None]+local_pitch[children])/2

    def transitions(distance, average, valid, hint):
        target = average + hint * pitch
        ratio = distance / target
        return np.where(valid & (ratio >= .28) & (ratio <= 2.8),
                        weight * (ratio-1.)**2, np.inf)

    slot_costs = unary[None, :] + .035*((positions[None, :]-expected[:, None])/pitch)**2
    forward = np.full((number, count), np.inf)
    trace = np.full((number, count), -1, dtype=np.int32)
    forward[0] = slot_costs[0] + .5*((positions-expected[0])/pitch)**2
    for slot in range(1, number):
        transition = transitions(pd, pp, parent_valid, gap_hints[slot])
        costs = forward[slot-1, parents] + transition
        choices = np.argmin(costs, axis=1)
        forward[slot] = slot_costs[slot]+costs[np.arange(count), choices]
        trace[slot] = parents[np.arange(count), choices]
    last_cost = .5*((positions-expected[-1])/pitch)**2
    final = forward[-1]+last_cost
    index = int(np.argmin(final))
    if not np.isfinite(final[index]):
        return None
    optimum = float(final[index])
    selected = [index]
    for slot in range(number-1, 0, -1):
        index = int(trace[slot, index])
        selected.append(index)
    selected = np.array(selected[::-1])
    backward = np.full_like(forward, np.inf)
    backward[-1] = last_cost
    for slot in range(number-2, -1, -1):
        transition = transitions(cd, cp, child_valid, gap_hints[slot+1])
        backward[slot] = np.min(transition + slot_costs[slot+1, children]
                                + backward[slot+1, children], axis=1)
    margins, ranges = [], []
    for slot, node in enumerate(selected):
        marginal = forward[slot]+backward[slot]
        far = np.abs(positions-positions[node]) > .4 * local_pitch[node]
        alternative = float(np.min(marginal[far])) if far.any() else float('inf')
        margins.append(float(np.clip(alternative-optimum, 0, 1e6)))
        plausible = positions[marginal <= optimum+.25]
        ranges.append([float(plausible.min()), float(plausible.max())])
    return selected, np.array(margins), ranges, optimum


def complete_line(image, heatmap, characters, vertical, settings, baseline, spacing_hints=None):
    """Return an audited decoder result, preserving before-completion accounting."""
    axis = 1 if vertical else 0
    oriented = heatmap if vertical else heatmap.T
    length, width = oriented.shape
    number = len(characters)
    if not 1 <= number <= settings['maximum_characters']:
        return baseline
    raw_boxes = baseline.get('boxes', [])
    anchors = np.array([box['center'][axis] for box in raw_boxes], dtype=float)
    raw_count = len(anchors)
    result = dict(baseline)
    result.update(raw_detected_count=raw_count, raw_missing_count=number-raw_count,
                  raw_peak_centers=anchors.tolist(), inferred_count=0, observed_count=raw_count,
                  alignment_method=ALIGNMENT_VERSION, completion_applied=False,
                  completion_reason='disabled', removed_peak_count=0)
    result['boxes'] = [dict(box, source='observed', evidence_score=float(box['score'])) for box in raw_boxes]
    result.setdefault('detected_count', raw_count)
    result.setdefault('missing_count', number-raw_count)
    result.setdefault('alignment_status', 'gt_order' if raw_count == number else 'unresolved')
    if not settings['gap_completion']:
        return result
    if image.shape[:2] != heatmap.shape:
        raise ValueError('alignment_image_heatmap_shape_mismatch')
    mask, strict = foreground(image, vertical)
    projection = mask.mean(axis=1)
    if int(mask.sum()) < max(3, .01 * width):
        result.update(status='rejected', reason='no_text_foreground', boxes=[], detected_count=0,
                      observed_count=0, missing_count=number, alignment_status='no_detections',
                      completion_reason='no_text_foreground', removed_peak_count=raw_count)
        return result
    if raw_count < min(2, number):
        # A weak map must not become N training boxes merely because GT says N.
        result['completion_reason'] = 'insufficient_peak_anchors'
        return result
    cumulative = np.cumsum(projection)
    start = float(np.searchsorted(cumulative, cumulative[-1]*.002))
    stop = float(min(length, np.searchsorted(cumulative, cumulative[-1]*.998)+1))
    hints = np.zeros(number+1) if spacing_hints is None else np.asarray(spacing_hints, dtype=float)
    if hints.shape != (number+1,) or not np.isfinite(hints).all() or np.any(hints < 0):
        raise ValueError('invalid_gt_spacing_hints')
    pitch = (stop-start)/max(1., number+float(hints.sum()))
    if pitch < 2. or stop-start < .5*number:
        result['completion_reason'] = 'unreliable_character_scale'
        return result
    if has_multiple_tracks(oriented, pitch):
        result.update(status='rejected', reason='ambiguous_multitrack_layout', boxes=[],
                      detected_count=0, observed_count=0, inferred_count=0, missing_count=number,
                      alignment_status='no_detections', completion_reason='ambiguous_multitrack_layout',
                      removed_peak_count=raw_count)
        return result
    expected = start + pitch*(np.arange(number)+.5+np.cumsum(hints[:-1]))
    local_curve = pitch_curve(length, anchors, pitch)
    profile = smooth(np.clip(oriented, 0, 1).max(axis=1), max(.5, pitch*.04))
    ink_profile = smooth(projection, max(.5, pitch*.07))
    hp, ip = maxima(profile), maxima(ink_profile)
    hp = hp[profile[hp] > max(.01, float(profile.max())*.01)]
    ip = ip[ink_profile[ip] > max(.01, float(ink_profile.max())*.05)]
    budget = 4*number+32
    if len(hp) > budget: hp = hp[np.argsort(profile[hp])[-budget:]]
    if len(ip) > budget: ip = ip[np.argsort(ink_profile[ip])[-budget:]]
    step = max(1., pitch*.12)
    positions = np.unique(np.clip(np.r_[np.arange(start+.5, stop, step), anchors, expected,
                                      hp.astype(float)+.5, ip.astype(float)+.5], .5, length-.5))
    positions = positions[(positions >= start) & (positions <= stop)]
    local = np.interp(positions, np.arange(length)+.5, local_curve)
    density = window_mean(projection, positions, .3*local)
    strict_density = window_mean(strict.mean(axis=1), positions, .3*local)
    denominator = max(.06, float(np.percentile(density[density>0], 70)))
    support = np.clip(density/denominator, 0, 1)
    stable_support = np.clip(strict_density/denominator, 0, 1)
    center_support = np.clip(window_mean(projection, positions, .09*local)/denominator, 0, 1)
    row_support = window_mean((projection > max(.02, 1./width)).astype(float), positions, .3*local)
    baseline_response = float(profile.min())
    contrast = float(profile.max())-baseline_response
    heat_quality = min(1., float(profile.max())/.2)*min(1., contrast/.06)
    response = np.interp(positions-.5, np.arange(length), profile)
    relative_heat = np.clip((response-baseline_response)/max(contrast, 1e-6), 0, 1)
    nearest = np.abs(positions[:, None]-anchors[None, :]).min(axis=1)
    anchor_bonus = np.exp(-.5*(nearest/np.maximum(1., .14*local))**2)
    unary = (1.2*heat_quality*(1-relative_heat) + .9*(1-support)
             + 1.2*(1-center_support) + .4*(1-row_support) - .65*anchor_bonus
             + 1.2*(support < settings['completion_min_ink_support']))
    path = monotone_path(positions, unary, local, expected, hints, settings['completion_spacing_weight'])
    if path is None:
        result['completion_reason'] = 'no_feasible_alignment'
        return result
    selected, margins, ranges, cost = path
    centers = positions[selected]
    # Match observed anchors once each; an inferred box never inherits a fabricated model score.
    assignments, used = {}, set()
    pairs = sorted((abs(center-anchor)/local[node], slot, old)
                   for slot, (center, node) in enumerate(zip(centers, selected))
                   for old, anchor in enumerate(anchors))
    for distance, slot, old in pairs:
        if distance <= .32 and slot not in assignments and old not in used:
            assignments[slot] = old
            used.add(old)
    nodes, unknown = [], []
    for slot, node in enumerate(selected):
        observed = slot in assignments and support[node] >= .08 and center_support[node] >= .06
        inferred = (support[node] >= settings['completion_min_ink_support']
                    and stable_support[node] >= settings['completion_min_ink_support']*.8
                    and row_support[node] >= .2
                    and margins[slot] >= settings['completion_min_alignment_margin'])
        if not observed and not inferred:
            unknown.append({'gt_index':slot, 'possible_axis_range':ranges[slot]})
            continue
        nodes.append(dict(slot=slot, center=float(positions[node]), node=int(node),
                          source='observed' if observed else 'inferred', margin=float(margins[slot])))
    retained = sum(node['source']=='observed' for node in nodes)
    if retained < math.ceil(settings['completion_min_retained_peak_ratio']*raw_count):
        result['completion_reason'] = 'excessive_anchor_disagreement'
        return result
    # Do not replace credible model boxes with a less supported partial result.
    if len(nodes) < raw_count:
        result['completion_reason'] = 'insufficient_completion_evidence'
        return result
    detected = len(nodes)
    confident = (detected == number and min(margins) >= settings['completion_min_alignment_margin']
                 and not np.any(hints))
    full_boundaries = np.r_[start, (centers[:-1]+centers[1:])/2, stop]
    boxes = []
    for index, item in enumerate(nodes):
        slot, center, node = item['slot'], item['center'], item['node']
        half = .5*(1+settings['overlap_fraction'])*local[node]
        top = max(0., full_boundaries[slot]-.04*local[node], center-half)
        bottom = min(float(length), full_boundaries[slot+1]+.04*local[node], center+half)
        if bottom <= top:
            result['completion_reason'] = 'invalid_completed_geometry'
            return result
        cross = int(np.argmax(oriented[min(length-1, int(center))]))
        xywh = [0., top, float(width), bottom-top] if vertical else [top, 0., bottom-top, float(width)]
        center_xy = [cross+.5, center] if vertical else [center, cross+.5]
        boxes.append(dict(index=index, text=characters[slot] if confident else None,
                          bbox=xywh, center=center_xy, score=float(response[node]), source=item['source'],
                          evidence_score=float(min(support[node], stable_support[node])),
                          alignment_margin=item['margin'], proposed_gt_index=slot))
    warnings = list(baseline.get('quality_warnings', []))
    inferred_count = sum(box['source']=='inferred' for box in boxes)
    if inferred_count: warnings.append('image_supported_inferred_boxes')
    if not confident: warnings.append('geometric_alignment_unresolved')
    if detected < number: warnings.append('missing_character_peaks')
    result.update(status='accepted' if detected == number else 'partial', reason=None, boxes=boxes,
                  detected_count=detected, missing_count=number-detected,
                  observed_count=detected-inferred_count, inferred_count=inferred_count,
                  removed_peak_count=raw_count-retained, alignment_status='gt_order' if confident else 'unresolved',
                  completion_applied=True, completion_reason='aligned_with_image_evidence',
                  alignment_min_margin=float(min(margins)), alignment_cost=float(cost),
                  estimated_pitch=float(pitch), active_axis_range=[start,stop], unresolved_slots=unknown,
                  confidence=float(np.mean([box['score'] for box in boxes])) if boxes else 0.,
                  quality='low_confidence' if warnings else 'normal', quality_warnings=sorted(set(warnings)),
                  weak_peak_count=sum(box['score']<settings['peak_threshold'] for box in boxes))
    if not boxes:
        result.update(status='rejected', reason='no_supported_alignment', alignment_status='no_detections')
    return result
