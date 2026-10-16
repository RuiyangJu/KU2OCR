"""Apply the original ours reading-order algorithm to classification predictions."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote


ROOT = Path(__file__).resolve().parent
REFERENCE_PATH = ROOT.parents[1] / 'ordering/ours/ours.py'
_spec = importlib.util.spec_from_file_location('ku2_original_ours', REFERENCE_PATH)
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)
DEFAULT_PARAMETERS = {name: parameter.default for name, parameter in inspect.signature(reference.order_rows).parameters.items()
                      if name != 'rows'}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--input', '--input-dir', '--input_dir', type=Path,
                        default=ROOT.parent / 'classification/predictions.jsonl',
                        help='Classification predictions.jsonl, its parent directory, or one page JSON')
    parser.add_argument('--output-dir', '--output_dir', type=Path, default=ROOT / 'outputs')
    for name in ('column_factor', 'height_factor', 'mad_factor'):
        parser.add_argument('--' + name.replace('_', '-'), '--' + name, dest=name, type=float,
                            default=DEFAULT_PARAMETERS[name])
    for flag, name in (('no-block-validation', 'validate_blocks'),
                       ('no-inline-layout', 'inline_layout'), ('no-table-layout', 'table_layout')):
        parser.add_argument('--' + flag, dest=name, action='store_false', default=DEFAULT_PARAMETERS[name])
    args = parser.parse_args(argv)
    for name in ('column_factor', 'height_factor', 'mad_factor'):
        try:
            reference._check_factor(getattr(args, name), name)
        except ValueError as error:
            parser.error(str(error))
    return args


def input_pages(source):
    source = Path(source).resolve()
    if source.is_dir():
        source = source / 'predictions.jsonl'
    if not source.is_file():
        raise FileNotFoundError(f'Classification predictions not found: {source}. '
                                'Generate predictions.jsonl with end2end/predict.py; model weights and classes.json are not predictions.')
    with source.open(encoding='utf-8-sig') as stream:
        if source.suffix.lower() == '.json':
            yield str(source), json.load(stream), source.stem
        elif source.suffix.lower() in {'.jsonl', '.ndjson'}:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield f'{source}:{number}', json.loads(line), None
                    except json.JSONDecodeError as error:
                        raise ValueError(f'{source}:{number}: {error}') from error
        else:
            raise ValueError('Expected a classification .jsonl/.ndjson or one page .json')


def canonical_page(page, fallback_id=None):
    """Convert pipeline xyxy boxes to original-pixel xywh without scaling."""
    if isinstance(page, list):
        # Also support the original script's single-page [{bbox: xywh, char: ...}] format.
        return page, fallback_id, None
    if not isinstance(page, dict):
        raise ValueError('Expected a page object')
    page_id = page.get('page_id', page.get('image_id', fallback_id))
    if not isinstance(page_id, str) or not page_id:
        raise ValueError('Every page needs a nonempty page_id or image_id')
    if 'instances' in page:
        return page, page_id, None  # Already in the original canonical format.
    characters = page.get('characters')
    if not isinstance(characters, list):
        raise ValueError('Expected classification characters; classes.json and training metadata are not predictions')
    if page.get('coordinate_space', 'original_pixels') != 'original_pixels':
        raise ValueError('Classification boxes must use original pixel coordinates')
    if page.get('bbox_format', 'xyxy') != 'xyxy':
        raise ValueError('Classification bbox_xyxy must use xyxy format')
    if 'num_detections' in page and (type(page['num_detections']) is not int or page['num_detections'] != len(characters)):
        raise ValueError('num_detections disagrees with the number of characters')
    instances = []
    for index, item in enumerate(characters):
        if not isinstance(item, dict):
            raise ValueError(f'Character {index} must be an object')
        box = item.get('bbox_xyxy')
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in box)):
            raise ValueError(f'Character {index}: expected bbox_xyxy in original pixels')
        try:
            x1, y1, x2, y2 = map(float, box)
        except (ValueError, OverflowError) as error:
            raise ValueError(f'Character {index}: coordinates are not finite') from error
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            raise ValueError(f'Character {index}: empty, inverted or non-finite box')
        classification = item.get('classification')
        if not isinstance(classification, dict):
            raise ValueError(f'Character {index}: missing classification; use all/classify predictions, not detection-only output')
        label = classification.get('unicode', classification.get('character'))
        text = reference._text_label(label)
        if 'character' in classification and reference._text_label(classification['character']) != text:
            raise ValueError(f'Character {index}: unicode and character disagree')
        instances.append(dict(instance_id=item.get('character_id'), bbox=[x1, y1, x2 - x1, y2 - y1], unicode=label))
    canonical = dict(page_id=page_id, bbox_format='xywh', coordinate_space='original_pixels', instances=instances)
    return canonical, page_id, characters


def order_page(page, parameters=None, fallback_id=None):
    parameters = {**DEFAULT_PARAMETERS, **(parameters or {})}
    canonical, page_id, characters = canonical_page(page, fallback_id)
    if not isinstance(page_id, str) or not page_id:
        raise ValueError('Missing page ID')
    rows = reference._rows(canonical, page_id)
    ordered = reference.order_rows(rows, **parameters)
    order = [row['id'] for row in ordered]
    # Keep every prediction once, including duplicate boxes with distinct IDs.
    if len(order) != len(rows) or set(order) != {row['id'] for row in rows}:
        raise RuntimeError('Ordering did not preserve every input instance exactly once')
    text = ''.join(row['char'] for row in ordered)
    result = dict(page_id=page_id, method='layout_aware_adaptive_gap', predicted_order=order,
                  text=text, predicted_text=text, parameters=parameters, reading_order_applied=True)
    if isinstance(page, dict):
        for key in ('book_id', 'image_id', 'source_image', 'original_size_hw'):
            if key in page:
                result[key] = page[key]
    if characters is not None:
        by_id = {item['character_id']: item for item in characters}
        result['characters'] = [{**by_id[identifier], 'order_index': index} for index, identifier in enumerate(order)]
        result['num_detections'] = len(order)
    return result


def main(argv=None):
    args = parse_args(argv)
    parameters = {name: getattr(args, name) for name in DEFAULT_PARAMETERS}
    output = args.output_dir.resolve()
    for name in ('reading_order.jsonl', 'text', 'summary.json'):
        if (output / name).exists():
            raise FileExistsError(f'Ordering output already exists; choose a different --output-dir: {output / name}')
    output.mkdir(parents=True, exist_ok=True)
    # Stage everything before publishing, so a malformed later page cannot leave partial predictions.
    with TemporaryDirectory(prefix='.ours-', dir=output) as directory:
        temporary = Path(directory)
        (temporary / 'text').mkdir()
        seen, total, empty = set(), 0, 0
        with (temporary / 'reading_order.jsonl').open('w', encoding='utf-8') as stream:
            for location, page, fallback_id in input_pages(args.input):
                try:
                    result = order_page(page, parameters, fallback_id)
                    page_id = result['page_id']
                    if page_id in seen:
                        raise ValueError(f'Duplicate page_id: {page_id}')
                    seen.add(page_id)
                    stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
                    # Encode separators rather than treating a page ID as a filesystem path.
                    (temporary / 'text' / f'{quote(page_id, safe="")}.txt').write_text(result['text'], encoding='utf-8')
                    total += len(result['predicted_order'])
                    empty += not result['predicted_order']
                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError(f'{location}: {error}') from error
        if not seen:
            raise ValueError('No classification pages found')
        summary = dict(method='layout_aware_adaptive_gap', parameters=parameters,
                       reference_implementation=str(REFERENCE_PATH),
                       reference_sha256=hashlib.sha256(REFERENCE_PATH.read_bytes()).hexdigest(),
                       classification_input=str(args.input.resolve()), pages=len(seen), instances=total,
                       empty_pages=empty, confidence_filtering=False, reading_order_applied=True,
                       accuracy_evaluated=False)
        (temporary / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        for name in ('text', 'reading_order.jsonl', 'summary.json'):
            (temporary / name).replace(output / name)
    print(f'Saved {len(seen)} pages / {total} characters using {REFERENCE_PATH}', flush=True)
    print(f'Parameters: {json.dumps(parameters)}', flush=True)
    print(f'Ordered text: {output / "text"}; instance orders: {output / "reading_order.jsonl"}', flush=True)


if __name__ == '__main__':
    main()
