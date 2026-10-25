from collections import Counter
import json
import math
from pathlib import Path
import sys


def axis_starts(length, size, stride):
    if type(size) is not int or type(stride) is not int or not 1 <= stride <= size:
        raise ValueError('Crop size and stride must satisfy 1 <= stride <= size')
    if length < size:
        return []
    return sorted(set([*range(0, length-size+1, stride), length-size]))


def intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def contains(outer, inner):
    return (outer[0] <= inner[0] and outer[1] <= inner[1]
            and inner[2] <= outer[2] and inner[3] <= outer[3])


def gt_units(text):
    # Reuse the prediction pipeline's punctuation, Unicode and combining-mark rules.
    root = Path(__file__).resolve().parents[2]
    directory = str(root / 'regionscore')
    if directory not in sys.path:
        sys.path.insert(0, directory)
    from geometry import transcription_units
    return transcription_units(text, '')


def checked_bounds(bounds, width, height):
    if (not isinstance(bounds, (list, tuple)) or len(bounds) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds)):
        raise ValueError('Invalid GT line bounds')
    left, top, right, bottom = bounds
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError('GT line outside page')
    return list(bounds)


def exact_line(line, gt, bounds):
    """Return GT-indexed observed boxes, or reject this entire line."""
    units = gt_units(gt['text'])
    expected = len(units)
    if (line.get('text') != gt['text'] or line.get('line_bbox') != gt['bbox']
            or line.get('is_vertical') != gt.get('is_vertical')
            or line.get('character_count') != expected
            or line.get('counted_text') != ''.join(u['text'] for u in units)):
        raise ValueError('GT and prediction metadata differ')
    boxes = line.get('boxes', [])
    independent = (line.get('watershed_detected_count') if line.get('box_decoder') == 'watershed'
                   else line.get('raw_candidate_count', -1)-line.get('merged_peak_count', 0))
    if (line.get('status') != 'accepted' or line.get('alignment_status') != 'gt_order'
            or not line.get('training_eligible', True) or line.get('quality') == 'low_confidence'
            or line.get('quality_warnings') or line.get('ignored_punctuation_count', 0)
            or line.get('inferred_count', 0) or line.get('raw_detected_count') != expected
            or line.get('candidate_count') != expected or independent != expected
            or len(boxes) != expected):
        raise ValueError('Line is not independently exact and trusted')
    checked, seen, previous = [], set(), -math.inf
    axis = 1 if gt['is_vertical'] else 0
    for index, (box, unit) in enumerate(zip(boxes, units)):
        if (box.get('source', 'observed') != 'observed' or box.get('quality_warnings')
                or box.get('index') != index or box.get('text') != unit['text']
                or str(box.get('line_id')) != str(gt['id']) or box.get('class_id') != 0):
            raise ValueError('Character is not aligned to GT')
        values = box.get('bbox')
        if (not isinstance(values, list) or len(values) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
            raise ValueError('Invalid character box')
        x, y, w, h = values
        rect = [x, y, x+w, y+h]
        if w <= 0 or h <= 0 or not contains(bounds, rect) or tuple(rect) in seen:
            raise ValueError('Invalid or duplicate character box')
        seen.add(tuple(rect))
        center = box.get('center')
        if (not isinstance(center, list) or len(center) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in center)
                or not (x <= center[0] <= x+w and y <= center[1] <= y+h)
                or center[axis] <= previous):
            raise ValueError('Character reading order is invalid')
        previous = center[axis]
        checked.append({'rect': rect, 'index': index, 'text': unit['text'],
                        'gt_start': unit['gt_start'], 'gt_end': unit['gt_end']})
    return checked


def checked_lines(page, source):
    if (page.get('format') != 'regionscore-page-v1'
            or page.get('bbox_format') != 'xywh' or source.get('bbox_format') != 'xyxy'
            or page.get('coordinate_system') != 'image_pixels'
            or source.get('coordinate_system') != 'image_pixels'
            or any(page.get(k) != source.get(k) for k in ('image', 'width', 'height'))):
        raise ValueError('GT and prediction page metadata differ')
    width, height = page['width'], page['height']
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError('Invalid page dimensions')
    predictions = {}
    for line in page.get('lines', []):
        predictions.setdefault(str(line['id']), []).append(line)
    result, identities = [], {}
    for source_index, gt in enumerate(source['lines']):
        if gt.get('is_textline') is False:
            continue
        if gt.get('is_textline') is not True:
            raise ValueError('Unknown GT text-line flag')
        bounds = checked_bounds(gt.get('bbox'), width, height)
        identity = (str(gt.get('id')), tuple(bounds), gt.get('text'), gt.get('is_vertical'))
        if identity in identities:
            continue
        identities[identity] = True
        entry = {'id': str(gt.get('id')), 'source_index': source_index, 'bounds': bounds,
                 'text': gt.get('text'), 'boxes': [], 'reason': None}
        matches = predictions.get(entry['id'], [])
        try:
            if len(matches) != 1 or type(gt.get('is_vertical')) is not bool:
                raise ValueError('Missing or ambiguous predicted line')
            entry['boxes'] = exact_line(matches[0], gt, bounds)
        except (ValueError, KeyError, TypeError) as error:
            entry['reason'] = str(error)
        result.append(entry)
    return result


def crop_record(lines, rectangle):
    """Every GT line touching the crop must have a verified character mapping."""
    selected, spans, seen = [], [], set()
    for line in lines:
        if not intersects(rectangle, line['bounds']):
            continue
        if line['reason']:
            return None, 'untrusted_or_unmatched_gt_line'
        inside = []
        for box in line['boxes']:
            if not intersects(rectangle, box['rect']):
                continue
            if not contains(rectangle, box['rect']):
                return None, 'character_cut_by_window'
            if tuple(box['rect']) in seen:
                return None, 'duplicate_character_box'
            seen.add(tuple(box['rect']))
            inside.append(box)
        if not inside:
            continue
        indices = [box['index'] for box in inside]
        if indices != list(range(indices[0], indices[-1]+1)):
            return None, 'noncontiguous_gt_characters'
        spans.append({'line_id': line['id'], 'source_index': line['source_index'],
                      'character_start': indices[0], 'character_end': indices[-1]+1,
                      'gt_start': inside[0]['gt_start'], 'gt_end': inside[-1]['gt_end'],
                      'raw_text': line['text'][inside[0]['gt_start']:inside[-1]['gt_end']],
                      'counted_text': ''.join(box['text'] for box in inside),
                      'gt_count': len(inside)})
        selected.extend(inside)
    if not selected:
        return None, 'empty_window'
    left, top, right, bottom = rectangle
    width, height = right-left, bottom-top
    boxes, rows = [], []
    for box in selected:
        x1, y1, x2, y2 = box['rect']
        x, y, w, h = x1-left, y1-top, x2-x1, y2-y1
        boxes.append({'bbox': [x, y, w, h], 'text': box['text']})
        rows.append(f'0 {(x+w/2)/width:.8f} {(y+h/2)/height:.8f} {w/width:.8f} {h/height:.8f}')
    gt_count = sum(span['gt_count'] for span in spans)
    if len(boxes) != gt_count:
        raise ValueError('Crop GT count does not equal pseudo-character count')
    return {'crop_xyxy': rectangle, 'width': width, 'height': height, 'gt_count': gt_count,
            'pseudo_count': len(boxes), 'gt_spans': spans, 'boxes': boxes, 'rows': rows}, None


def page_crops(page, source, crop_size=(640, 640), crop_stride=(320, 320)):
    lines = checked_lines(page, source)
    width, height = crop_size
    xs = axis_starts(page['width'], width, crop_stride[0])
    ys = axis_starts(page['height'], height, crop_stride[1])
    # Native-size crops only: no resizing or padding of small source pages.
    for y in ys:
        for x in xs:
            yield crop_record(lines, [x, y, x+width, y+height])


def prepare_tiles(predictions, output, crop_size=(640, 640), crop_stride=(320, 320),
                  max_pages=None, dry_run=False):
    for size, stride in zip(crop_size, crop_stride):
        axis_starts(0, size, stride)
    if max_pages is not None and max_pages < 1:
        raise ValueError('--max-pages must be positive')
    predictions, output = Path(predictions).expanduser().resolve(), Path(output).expanduser().resolve()
    run = json.loads((predictions/'run.json').read_text())
    images, labels = Path(run['images']).expanduser().resolve(), Path(run['labels']).expanduser().resolve()
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError('Original image and GT label directories from run.json are required')
    paths = sorted((predictions/'pages').glob('*.json'))
    if max_pages is not None:
        paths = paths[:max_pages]
    if not paths:
        raise ValueError('No prediction page JSON files')
    if not dry_run:
        # A fresh directory avoids stale labels, mixed modes and accidental replacement.
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError(f'Output directory must be empty: {output}')
        for folder in ('images', 'labels'):
            (output/folder).mkdir()
    counts, exclusions, invalid = Counter(), Counter(), []
    manifest = (output/'crops.jsonl').open('w', encoding='utf-8') if not dry_run else None
    entries = []
    try:
        for page_index, path in enumerate(paths, 1):
            page = json.loads(path.read_text())
            counts['source_pages'] += 1
            if page.get('page_status') != 'processed':
                exclusions['page_not_processed'] += 1
                continue
            image_name, label_name = page['image'], page['source_label']
            if (Path(image_name).name != image_name or Path(label_name).name != label_name
                    or image_name in ('', '.', '..') or label_name in ('', '.', '..')):
                raise ValueError('Image and source label must be filenames')
            source = json.loads((labels/label_name).read_text())
            image = None
            page_has_crop = False
            try:
                for record, reason in page_crops(page, source, crop_size, crop_stride):
                    counts['candidate_windows'] += 1
                    if reason:
                        exclusions[reason] += 1
                        continue
                    rectangle = record['crop_xyxy']
                    x, y, right, bottom = rectangle
                    name = f'{path.stem}__tile_x{x}_y{y}_w{right-x}_h{bottom-y}.png'
                    counts['training_crops'] += 1
                    counts['character_boxes'] += record['pseudo_count']
                    counts['gt_characters'] += record['gt_count']
                    page_has_crop = True
                    if dry_run:
                        continue
                    if image is None:
                        from PIL import Image
                        with Image.open(images/image_name) as original:
                            if original.size != (page['width'], page['height']):
                                raise ValueError('Source image dimensions differ from GT')
                            image = original.convert('RGB')
                    image.crop(rectangle).save(output/'images'/name)
                    (output/'labels'/f'{Path(name).stem}.txt').write_text('\n'.join(record.pop('rows'))+'\n')
                    record.update(image=name, source_image=str(images/image_name),
                                  source_prediction=str(path), source_label=str(labels/label_name))
                    manifest.write(json.dumps(record, ensure_ascii=False)+'\n')
                    entries.append('./images/'+name)
                if page['width'] < crop_size[0] or page['height'] < crop_size[1]:
                    exclusions['page_smaller_than_crop'] += 1
                if page_has_crop:
                    counts['pages_with_crops'] += 1
            except (ValueError, KeyError, TypeError) as error:
                # Bad GT/page metadata must not silently become background.
                if page_has_crop:
                    raise
                counts['invalid_pages'] += 1
                invalid.append({'page': str(path), 'reason': str(error)})
            finally:
                if image is not None:
                    image.close()
            if page_index % 500 == 0:
                print(f'Checked {page_index}/{len(paths)} pages; valid crops={counts["training_crops"]}', flush=True)
    finally:
        if manifest is not None:
            manifest.close()
    report = {'input_unit': 'fixed_size_original_page_crop', 'crop_size_wh': list(crop_size),
              'crop_stride_wh': list(crop_stride), 'edge_policy': 'anchor_last_window_without_padding',
              'selection': 'all_intersected_gt_lines_trusted_then_whole_observed_characters',
              'allow_partial_trusted_lines': True, 'allow_partial_unmatched_lines': False,
              'maximum_missing_ratio': 0.0, 'count_basis': 'GT transcription units aligned on independently exact-count lines',
              'annotation_scope': 'provided_text_lines_only', 'valid_masks_used': False,
              'predictions': str(predictions), 'source_images': str(images), 'source_labels': str(labels),
              'dry_run': dry_run, 'counts': dict(counts), 'exclusion_reasons': dict(exclusions),
              'invalid_pages': invalid}
    if not dry_run:
        (output/'train.txt').write_text('\n'.join(entries)+('\n' if entries else ''))
        (output/'dataset_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        if entries:
            (output/'data.yaml').write_text('# Fixed-size page crops, exact GT/pseudo counts; training only.\n'
                                            f'path: {json.dumps(str(output))}\ntrain: train.txt\nnames:\n  0: text\n')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not dry_run and not entries:
        raise ValueError('No valid fixed-size crops; inspect dataset_report.json or try a smaller crop/stride')
    return report
