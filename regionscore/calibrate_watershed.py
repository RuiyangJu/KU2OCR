import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from box_watershed import WATERSHED_DEFAULTS, _settings, watershed_character_boxes


def match_boxes(predicted, truth, minimum_iou=.5):
    p = np.asarray(predicted, dtype=float).reshape(-1, 4)
    g = np.asarray(truth, dtype=float).reshape(-1, 4)
    if not len(p) or not len(g):
        return 0, 0.
    intersection = np.maximum(0, np.minimum(p[:, None, 2:], g[None, :, 2:])
                              - np.maximum(p[:, None, :2], g[None, :, :2])).prod(axis=2)
    union = (p[:, 2:]-p[:, :2]).prod(axis=1)[:, None]+(g[:, 2:]-g[:, :2]).prod(axis=1)[None, :]-intersection
    iou = intersection/np.maximum(union, 1e-9)
    valid = iou >= minimum_iou
    # First maximize the number of valid matches, then their IoU sum.
    rows, cols = linear_sum_assignment(-(valid*(min(len(p), len(g))+1)+np.where(valid, iou, 0)))
    selected = iou[rows, cols]
    return int((selected >= minimum_iou).sum()), float(selected[selected >= minimum_iou].sum())


def calibrate(manifest, grid=None, minimum_iou=.5):
    manifest = Path(manifest).resolve()
    data = json.loads(manifest.read_text())
    if data.get('split') != 'validation' or not data.get('samples'):
        raise ValueError('Manifest must declare split=validation and nonempty character-box samples')
    samples = []
    digest = hashlib.sha256(manifest.read_bytes())
    for entry in data['samples']:
        path = (manifest.parent/entry['heatmap']).resolve()
        digest.update(path.read_bytes())
        with np.load(path) as archive:
            heat = archive['region'].copy()
        truth = np.asarray(entry['boxes_xyxy'], dtype=float).reshape(-1, 4)
        if (heat.ndim != 2 or not np.isfinite(heat).all() or not np.isfinite(truth).all()
                or (truth[:, 2:] <= truth[:, :2]).any() or (truth < 0).any()
                or (truth[:, 2:] > [heat.shape[1], heat.shape[0]]).any()):
            raise ValueError(f'Invalid heatmap or original-crop character boxes: {path}')
        if type(entry.get('vertical', True)) is not bool:
            raise ValueError('vertical must be boolean')
        samples.append((heat, truth, entry.get('vertical', True)))
    if not any(len(truth) for _, truth, _ in samples):
        raise ValueError('Calibration requires character-level GT boxes, not only blank samples or transcripts')
    grid = grid or {'bbox_watershed_low_threshold': [.10, float(np.exp(-2)), .18],
                    'bbox_watershed_seed_prominence': [.02, .04, .06],
                    'bbox_watershed_local_contrast': [.10, .20]}
    if (not grid or any(k not in WATERSHED_DEFAULTS for k in grid)
            or any(not isinstance(v, list) or not v for v in grid.values())):
        raise ValueError('Grid keys must be watershed settings with nonempty value lists')
    if not 0 < minimum_iou <= 1:
        raise ValueError('minimum_iou must be in (0, 1]')
    rows = []
    for values in itertools.product(*grid.values()):
        settings = _settings(dict(zip(grid, values)))
        tp = predicted_count = gt_count = exact_lines = 0
        iou_sum = 0.
        for heat, truth, vertical in samples:
            boxes = watershed_character_boxes(heat, vertical, settings)
            predicted = [[b['bbox'][0], b['bbox'][1], b['bbox'][0]+b['bbox'][2],
                          b['bbox'][1]+b['bbox'][3]] for b in boxes]
            matches, overlap = match_boxes(predicted, truth, minimum_iou)
            tp += matches
            predicted_count += len(boxes)
            gt_count += len(truth)
            iou_sum += overlap
            exact_lines += len(boxes) == len(truth)
        rows.append({'settings': dict(zip(grid, values)), 'true_positives': tp,
                     'predictions': predicted_count, 'gt_characters': gt_count,
                     'precision': tp/max(1, predicted_count), 'recall': tp/max(1, gt_count),
                     'f1': 2*tp/max(1, predicted_count+gt_count),
                     'mean_matched_iou': iou_sum/max(1, tp), 'exact_count_lines': exact_lines})
    rows.sort(key=lambda r: (r['f1'], r['mean_matched_iou'], r['precision']), reverse=True)
    return {'predict': dict(box_decoder='watershed', **rows[0]['settings']), 'calibration': {
        'manifest': str(manifest), 'fingerprint': digest.hexdigest(), 'split': 'validation',
        'samples': len(samples), 'minimum_iou': minimum_iou, 'ranking': rows,
        'scope': 'Detection box matching on supplied held-out heatmaps; not OCR accuracy.'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New prediction-config JSON')
    parser.add_argument('--grid', type=Path, help='Optional JSON mapping setting names to value lists')
    parser.add_argument('--minimum-iou', type=float, default=.5)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Choose a new --output; calibration never overwrites an existing config')
    result = calibrate(args.manifest, json.loads(args.grid.read_text()) if args.grid else None, args.minimum_iou)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    best = result['calibration']['ranking'][0]
    print(f"Validation box F1={best['f1']:.4f}, matched IoU={best['mean_matched_iou']:.4f}; {args.output}")


if __name__ == '__main__':
    main()
