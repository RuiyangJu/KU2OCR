import argparse
from collections import Counter
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEFAULT_PREDICTIONS = BASE.parents[1] / 'regionscore/predictions/ndl_finetuned_watershed'


def page_rows(page, maximum_missing_ratio=0.1):
    """Select by final retained boxes, then validate full-page class-0 labels."""
    if page.get('format') != 'regionscore-page-v1':
        raise ValueError('Unsupported page prediction format')
    width, height = page['width'], page['height']
    if any(type(value) is not int or value <= 0 for value in (width, height)):
        raise ValueError('Page dimensions must be positive integers')
    name = page['image']
    if Path(name).name != name or name in ('', '.', '..'):
        raise ValueError('Page image must be a filename')
    boxes = page['boxes']
    summary = page['count_summary']
    if summary.get('unresolved_gt_lines'):
        raise ValueError('Unresolved GT character counts')
    total, detected, missing = (summary[key] for key in
                                ('total_gt_count', 'detected_count', 'missing_count'))
    if (any(type(value) is not int or value < 0 for value in (total, detected, missing))
            or not total or not boxes or len(boxes) != detected or total != detected + missing):
        raise ValueError('Inconsistent page character counts')
    ratio = summary['missing_ratio']
    if (type(ratio) not in (int, float) or not math.isfinite(ratio)
            or not 0 <= ratio <= 1 or abs(ratio - missing/total) > 1e-8):
        raise ValueError('missing_ratio disagrees with final character counts')
    if (type(maximum_missing_ratio) not in (int, float) or not math.isfinite(maximum_missing_ratio)
            or not 0 <= maximum_missing_ratio <= 1):
        raise ValueError('maximum_missing_ratio must be finite and in [0, 1]')
    if ratio > maximum_missing_ratio:
        raise ValueError('Page exceeds final missing ratio limit')
    if boxes != [box for line in page['lines'] for box in line.get('boxes', [])]:
        raise ValueError('Page and line boxes disagree')
    bounds = {str(line['id']): line['line_bbox'] for line in page['lines']}
    rows, seen = [], set()
    for box in boxes:
        x, y, w, h = box['bbox']
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError('Invalid character box')
        left, top, right, bottom = bounds[str(box['line_id'])]
        if not (0 <= left < right <= width and 0 <= top < bottom <= height
                and left-1e-6 <= x and top-1e-6 <= y
                and x+w <= right+1e-6 and y+h <= bottom+1e-6):
            raise ValueError('Character box outside source line/page')
        key = tuple(box['bbox'])
        if key in seen:
            raise ValueError('Duplicate character box')
        seen.add(key)
        rows.append(f'0 {(x+w/2)/width:.8f} {(y+h/2)/height:.8f} {w/width:.8f} {h/height:.8f}')
    return rows


def prepare(predictions, output, maximum_missing_ratio=0.1):
    if (type(maximum_missing_ratio) not in (int, float)
            or not math.isfinite(maximum_missing_ratio) or not 0 <= maximum_missing_ratio <= 1):
        raise ValueError('maximum_missing_ratio must be finite and in [0, 1]')
    predictions = predictions.expanduser().resolve()
    output = output.expanduser().resolve()
    run = json.loads((predictions/'run.json').read_text())
    image_root = Path(run['images']).expanduser().resolve()
    if not image_root.is_dir():
        raise FileNotFoundError(f'Original full-page images not found: {image_root}')
    for folder in ('images', 'labels'):
        (output/folder).mkdir(parents=True, exist_ok=True)
    counts, reasons = Counter(), Counter()
    entries, complete, invalid = [], [], []
    seen = set()
    pages = sorted((predictions/'pages').glob('*.json'))
    if not pages:
        raise ValueError('No page prediction JSON files')
    for index, path in enumerate(pages, 1):
        page = json.loads(path.read_text())
        counts['source_pages'] += 1
        if page.get('page_status') != 'processed':
            counts['rejected_pages'] += 1
            continue
        summary = page['count_summary']
        ratio = summary.get('missing_ratio')
        if (type(ratio) not in (int, float) or not math.isfinite(ratio)
                or not 0 <= ratio <= maximum_missing_ratio):
            counts['missing_ratio_excluded_pages'] += 1
            continue
        counts['passed_missing_ratio_pages'] += 1
        try:
            rows = page_rows(page, maximum_missing_ratio)
        except (ValueError, KeyError, TypeError) as error:
            counts['invalid_pages'] += 1
            reasons[str(error)] += 1
            invalid.append({'page': str(path), 'image': page.get('image'), 'reason': str(error)})
            continue
        name = page['image']
        stem = Path(name).stem
        if stem in seen:
            raise ValueError(f'Duplicate page image stem: {stem}')
        seen.add(stem)
        source = image_root/name
        if not source.is_file():
            raise FileNotFoundError(source)
        image = output/'images'/name
        if image.is_symlink():
            if image.resolve() != source:
                raise ValueError(f'Conflicting image symlink: {image}')
        elif image.exists():
            raise ValueError(f'Refusing to replace existing image: {image}')
        else:
            image.symlink_to(source)
        label = output/'labels'/f'{stem}.txt'
        temporary = label.with_suffix('.txt.tmp')
        temporary.write_text('\n'.join(rows)+'\n')
        temporary.replace(label)
        entry = './images/'+name
        entries.append(entry)
        if summary['missing_count'] == 0:
            complete.append(entry)
        counts['training_pages'] += 1
        counts['character_boxes'] += len(rows)
        counts['missing_characters'] += summary['missing_count']
        counts['gt_characters'] += summary['total_gt_count']
        if index % 1000 == 0:
            print(f'Prepared {index}/{len(pages)} source pages', flush=True)
    if not entries:
        raise ValueError('No full pages satisfy the final missing ratio and box checks')
    (output/'train.txt').write_text('\n'.join(entries)+'\n')
    (output/'train_complete.txt').write_text('\n'.join(complete)+('\n' if complete else ''))
    # A real validation split is deliberately absent in this training-only YAML.
    # The AP trainer prepares its evaluation split from the training images.
    yaml = (f'# Full-page character pseudo-labels; final missing ratio <= {maximum_missing_ratio:.0%}, valid nonduplicate boxes.\n'
            '# Use finetune_pseudo.py. AP evaluation uses training images; no independent validation split.\n'
            f'path: {json.dumps(str(output))}\ntrain: train.txt\nnames:\n  0: text\n')
    (output/'data.yaml').write_text(yaml)
    report = {'input_unit': 'full_page', 'selection': 'missing_ratio_at_most_limit_then_valid_boxes',
              'missing_ratio_basis': 'final_retained_boxes',
              'maximum_missing_ratio': maximum_missing_ratio, 'threshold_inclusive': True,
              'predictions': str(predictions), 'source_images': str(image_root),
              'annotation_scope': 'provided_text_lines_only', 'valid_masks_used': False,
              'counts': dict(counts), 'complete_pages': len(complete), 'exclusion_reasons': dict(reasons),
              'invalid_pages': invalid}
    (output/'dataset_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    print(f'Dataset YAML: {output / "data.yaml"}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument('--output', type=Path, default=BASE/'data')
    parser.add_argument('--maximum-missing-ratio', type=float,
                        help='Inclusive final-box missing ratio limit; no page training_eligible requirement (default: 0.1)')
    parser.add_argument('--crop-size', type=int, nargs=2, metavar=('WIDTH', 'HEIGHT'),
                        help='Export fixed-size original-page windows instead of full pages (e.g. 640 640)')
    parser.add_argument('--crop-stride', type=int, nargs=2, metavar=('X', 'Y'),
                        help='Window stride; default: half of crop width/height')
    parser.add_argument('--max-pages', type=int, help='Limit source pages for crop statistics or a small export')
    parser.add_argument('--dry-run', action='store_true', help='Crop mode: report selection counts without writing files')
    args = parser.parse_args()
    if args.crop_size:
        if args.maximum_missing_ratio not in (None, 0.0):
            parser.error('Fixed-size crop mode requires exact counts; --maximum-missing-ratio must be 0.0')
        from prepare_tiled_data import prepare_tiles
        stride = args.crop_stride or [max(1, size//2) for size in args.crop_size]
        prepare_tiles(args.predictions, args.output, args.crop_size, stride, args.max_pages, args.dry_run)
    else:
        if args.crop_stride or args.max_pages is not None or args.dry_run:
            parser.error('--crop-stride, --max-pages and --dry-run require --crop-size')
        prepare(args.predictions, args.output,
                0.1 if args.maximum_missing_ratio is None else args.maximum_missing_ratio)


if __name__ == '__main__':
    main()
