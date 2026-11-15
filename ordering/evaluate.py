from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator

# Support direct execution from any cwd and `python -m ordering.evaluate`.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = 'ordering'
from .lamb.utils.data import decode_page, gt_ids, load_pages
if __package__ == 'ordering':
    from end2end.evaluate import normalize_text, rate
else:
    from ..end2end.evaluate import normalize_text, rate


# ----- Input and alignment -----

def page_key(row: dict[str, Any]) -> tuple[str, str]:
    page = row.get('page_id')
    book = row.get('book_id')
    if isinstance(page, bool) or not isinstance(page, (str, int)) or not str(page).strip():
        raise ValueError('A record needs a nonempty string/integer page_id')
    if book is not None and (isinstance(book, bool) or not isinstance(book, (str, int))):
        raise ValueError('book_id must be a string/integer or null')
    return ('' if book is None else str(book), str(page))


def load_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open('r', encoding='utf-8-sig') as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(f'{path}:{line_no}: bad JSON: {err}') from err
            if not isinstance(data, dict):
                raise ValueError(f'{path}:{line_no}: expected a JSON object')
            yield data


def keyed_rows(rows: Iterator[dict[str, Any]], name: str) -> dict[tuple[str, str], dict[str, Any]]:
    result = {}
    for row in rows:
        key = page_key(row)
        if key in result:
            raise ValueError(f'{name}: duplicated book_id/page_id {key}')
        result[key] = row
    return result


def _as_unicode(value: Any, interpretation: str) -> str:
    """Convert CODH-style hexadecimal Unicode or literal characters to text."""
    if interpretation not in ('auto', 'text', 'codepoint'):
        raise ValueError(f'Invalid Unicode interpretation: {interpretation!r}')
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError('A Unicode label must not be an empty list')
        return ''.join(_as_unicode(v, interpretation) for v in value)
    if isinstance(value, bool) or value is None:
        raise ValueError(f'Invalid Unicode label: {value!r}')
    if isinstance(value, int):
        if not 0 <= value <= 0x10FFFF or 0xD800 <= value <= 0xDFFF:
            raise ValueError(f'Invalid Unicode code point: {value}')
        return chr(value)
    if not isinstance(value, str) or value == '':
        raise ValueError(f'Invalid Unicode label: {value!r}')
    if any(0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise ValueError('Unicode text must not contain surrogate code points')
    if interpretation == 'text':
        return value
    s = value.strip()
    if interpretation == 'auto':
        # Explicit prefixes must be parsed strictly, including malformed labels.
        prefixed = re.search(r'(?:U\+|0x)', s, re.IGNORECASE)
        bare_hex = re.fullmatch(r'[0-9a-fA-F]{4,6}(?:[\s,;]+[0-9a-fA-F]{4,6})*', s)
        if not prefixed and not bare_hex:
            return value
    # codepoint mode requires code-point tokens; auto reaches here only if matched.
    fields = re.split(r'[\s,;]+', s)
    out = []
    for token in fields:
        token = re.sub(r'^(?:U\+|0x)', '', token, flags=re.IGNORECASE)
        if not re.fullmatch(r'[0-9a-fA-F]{1,6}', token):
            raise ValueError(f'Invalid hexadecimal Unicode token {token!r}')
        number = int(token, 16)
        if number > 0x10FFFF or 0xD800 <= number <= 0xDFFF:
            raise ValueError(f'Invalid Unicode code point {token!r}')
        out.append(chr(number))
    return ''.join(out)


def unicode_for_page(row: dict, interpretation: str) -> dict[str, str]:
    """Use labels preserved by load_pages; GT literal fields stay literal in auto."""
    chars = {}
    for item in row['characters']:
        cid = item['character_id']
        for field in ('unicode', 'Unicode', 'gt_character', 'gt_char'):
            if field in item and item[field] is not None and item[field] != '':
                mode = 'text' if interpretation == 'auto' and field in ('gt_character', 'gt_char') else interpretation
                try:
                    chars[cid] = _as_unicode(item[field], mode)
                except ValueError as error:
                    raise ValueError(f'{page_key(row)}: character {cid}: {error}') from error
                break
    return chars


def read_text_file(path: str, field_candidates: tuple[str, ...]) -> dict:
    rows = keyed_rows(load_jsonl(Path(path)), str(path))
    result = {}
    for key, row in rows.items():
        matching = [row[name] for name in field_candidates if name in row]
        if not matching or not isinstance(matching[0], str):
            raise ValueError(f'{path}: {key} needs one string field from {field_candidates}')
        result[key] = matching[0]
    return result


def require_same_pages(expected: set, actual: set, description: str) -> None:
    if expected != actual:
        missing, extra = expected - actual, actual - expected
        raise ValueError(f'{description}: missing {len(missing)} pages, extra {len(extra)} pages; '
                         f'examples missing={list(sorted(missing))[:3]}, extra={list(sorted(extra))[:3]}')


# ----- Scoring -----

def levenshtein(a, b) -> int:
    """Unit-cost Levenshtein distance, using O(min(sequence lengths)) memory."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def query_counts(gt, pred, k: int) -> tuple[int, int]:
    """Count GT contiguous instance-ID windows recovered in the same order."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError('k must be a positive integer')
    if len(gt) < k:
        return 0, 0
    predicted_windows = Counter(tuple(pred[j:j + k]) for j in range(max(0, len(pred) - k + 1)))
    matched = 0
    for j in range(len(gt) - k + 1):
        window = tuple(gt[j:j + k])
        if predicted_windows[window]:
            matched += 1
            predicted_windows[window] -= 1
    return matched, len(gt) - k + 1


def score_page(gt: list[str], pred: list[str]) -> dict[str, Any]:
    gt, pred = list(gt), list(pred)
    if len(set(gt)) != len(gt) or len(set(pred)) != len(pred):
        raise ValueError('Character instance IDs must be unique per page')
    if Counter(gt) != Counter(pred):
        raise ValueError('The ordering evaluation requires a full permutation of GT instance IDs')
    denom = max(len(gt), len(pred))
    distance = 0 if gt == pred else levenshtein(gt, pred)
    r5, n5 = query_counts(gt, pred, 5)
    r10, n10 = query_counts(gt, pred, 10)
    return {
        'n_gt': len(gt), 'n_pred': len(pred), 'edit_distance': distance,
        'nes': 1.0 - distance / denom if denom else 1.0,
        'recall_at_5': r5 / n5 if n5 else None,
        'recall_at_10': r10 / n10 if n10 else None,
        'r5_correct': r5, 'r5_total': n5,
        'r10_correct': r10, 'r10_total': n10,
        'emr': int(gt == pred),
    }


def cer_parts(reference: str, predicted: str) -> dict[str, Any]:
    # Match end2end: remove whitespace, then compare Unicode code points.
    if not isinstance(reference, str) or not isinstance(predicted, str):
        raise ValueError('CER requires text strings, not character-instance IDs')
    if any(0xD800 <= ord(char) <= 0xDFFF for char in reference + predicted):
        raise ValueError('CER text must not contain surrogate code points')
    reference, predicted = normalize_text(reference), normalize_text(predicted)
    n = len(reference)
    errors = 0 if reference == predicted else levenshtein(reference, predicted)
    return {'cer_errors': errors, 'cer_gt_chars': n, 'cer': rate(errors, n)}


def summarise(pages: list[dict], *, has_order_cer: bool, has_e2e_cer: bool) -> dict:
    if not pages:
        raise ValueError('No pages to evaluate')
    n = len(pages)
    result = {
        'pages': n,
        'characters': sum(p['n_gt'] for p in pages),
        'macro_nes': statistics.fmean(p['nes'] for p in pages),
        'micro_nes': 1.0 - rate(sum(p['edit_distance'] for p in pages),
                                sum(max(p['n_gt'], p['n_pred']) for p in pages)),
        'recall_at_5_micro': (sum(p['r5_correct'] for p in pages) /
                              sum(p['r5_total'] for p in pages)) if sum(p['r5_total'] for p in pages) else None,
        'recall_at_10_micro': (sum(p['r10_correct'] for p in pages) /
                               sum(p['r10_total'] for p in pages)) if sum(p['r10_total'] for p in pages) else None,
        'emr': sum(p['emr'] for p in pages) / n,
        'exact_pages': sum(p['emr'] for p in pages),
    }
    for k in (5, 10):
        eligible = [p[f'recall_at_{k}'] for p in pages if p[f'r{k}_total']]
        result[f'recall_at_{k}_macro'] = statistics.fmean(eligible) if eligible else None
        result[f'r{k}_correct'] = sum(p[f'r{k}_correct'] for p in pages)
        result[f'r{k}_total'] = sum(p[f'r{k}_total'] for p in pages)
        result[f'r{k}_eligible_pages'] = len(eligible)
    for prefix, enabled in (('order', has_order_cer), ('e2e', has_e2e_cer)):
        eligible = [p[prefix + '_cer'] for p in pages if prefix + '_cer' in p]
        result[prefix + '_cer_pages'] = len(eligible)
        if not enabled or len(eligible) != n:
            result[prefix + '_cer_micro'] = None
            result[prefix + '_cer_macro'] = None
            result[prefix + '_cer_errors'] = None
            result[prefix + '_cer_gt_chars'] = None
        else:
            error_total = sum(p['cer_errors'] for p in eligible)
            char_total = sum(p['cer_gt_chars'] for p in eligible)
            result[prefix + '_cer_micro'] = rate(error_total, char_total)
            result[prefix + '_cer_errors'] = error_total
            result[prefix + '_cer_gt_chars'] = char_total
            result[prefix + '_cer_macro'] = statistics.fmean(p['cer'] for p in eligible)
    return result


# ----- CLI -----

def _check_outputs(outputs: list[Path], sources: list, roots: list[Path]) -> None:
    resolved = [path.resolve() for path in outputs]
    for index, path in enumerate(outputs):
        if path.exists() and not path.is_file():
            raise ValueError(f'Output must be a file: {path}')
        if any(parent.exists() and not parent.is_dir() for parent in path.parents):
            raise ValueError(f'Output parent must be a directory: {path}')
        for other in outputs[index + 1:]:
            target = other.resolve()
            if (resolved[index] == target or resolved[index] in target.parents or target in resolved[index].parents
                    or (path.exists() and other.exists() and path.samefile(other))):
                raise ValueError('Output paths must not overwrite each other')
        if path.exists() and any(resolved[index] == root or root in resolved[index].parents for root in roots):
            raise ValueError(f'Output must not overwrite dataset files: {path}')
        # Compare resolved paths AND inode identities (hardlink aliases).
        target_inode = (path.stat().st_dev, path.stat().st_ino) if path.exists() else None
        for source in sources:
            if not source:
                continue
            file = Path(source)
            if resolved[index] == file.resolve():
                raise ValueError(f'Output must not overwrite an input/annotation/image: {file}')
            if target_inode is not None and file.exists():
                metadata = file.stat()
                if target_inode == (metadata.st_dev, metadata.st_ino):
                    raise ValueError(f'Output must not overwrite an input/annotation/image: {file}')


def parser_for_eval() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Evaluate KU2OCR reading order and OCR impact.')
    p.add_argument('--input', default=str(Path(__file__).resolve().parent / 'dataset_codh'),
                   help='GT dataset directory, manifest CSV, fold TXT, annotation JSON or JSONL')
    p.add_argument('--dataset-root', default=None)
    p.add_argument('--predictions', required=True, help='Prediction JSONL from lamb/run.py or another ordering method')
    p.add_argument('--output', default='results/evaluation.json', help='Summary JSON')
    p.add_argument('--pages-csv', default=None, help='Default: <output stem>_pages.csv')
    p.add_argument('--unicode-format', choices=('auto', 'text', 'codepoint'), default='auto',
                   help='How to read Unicode in original character annotations')
    p.add_argument('--require-order-cer', action='store_true',
                   help='Fail rather than report null CER when a page lacks Unicode labels')
    p.add_argument('--gt-text', default=None,
                   help='Optional JSONL of {page_id,book_id,text} GT transcriptions for E2E CER')
    e2e = p.add_mutually_exclusive_group()
    e2e.add_argument('--e2e-predictions', default=None,
                     help='JSONL of actual OCR text: {page_id,book_id,predicted_text}; not GT labels re-ordered')
    e2e.add_argument('--e2e-from-predictions', action='store_true',
                     help='Use predicted_text in --predictions as actual OCR output, not GT labels re-ordered')
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser_for_eval().parse_args(argv)
    gt_rows = keyed_rows(iter(load_pages(args.input, dataset_root=args.dataset_root)), '--input')
    preds = keyed_rows(load_jsonl(Path(args.predictions)), '--predictions')
    require_same_pages(set(gt_rows), set(preds), '--predictions vs --input')
    if args.gt_text:
        refs = read_text_file(args.gt_text, ('text', 'gt_text', 'transcription'))
        require_same_pages(set(gt_rows), set(refs), '--gt-text')
    else:
        refs = None
    if args.e2e_predictions:
        texts = read_text_file(args.e2e_predictions, ('predicted_text', 'text', 'transcription'))
        require_same_pages(set(gt_rows), set(texts), '--e2e-predictions')
    elif args.e2e_from_predictions:
        if not all(isinstance(r.get('predicted_text'), str) for r in preds.values()):
            raise ValueError('Not every prediction has a string predicted_text')
        texts = {k: r['predicted_text'] for k, r in preds.items()}
    else:
        texts = None
    scored = []
    for key, row in gt_rows.items():
        gt = gt_ids(decode_page(row, labelled=True))
        prediction = preds[key]
        pred = prediction.get('predicted_order')
        if not isinstance(pred, list):
            raise ValueError(f'{key}: prediction must contain a predicted_order list')
        if any(isinstance(v, bool) or not isinstance(v, (str, int)) or not str(v).strip() for v in pred):
            raise ValueError(f'{key}: predicted_order requires nonempty string/integer IDs')
        pred = [str(v) for v in pred]
        try:
            metrics = score_page(gt, pred)
        except ValueError as error:
            raise ValueError(f'{key}: {error}') from error
        metrics.update({'book_id': key[0], 'page_id': key[1]})
        id_unicode = unicode_for_page(row, args.unicode_format)
        # Missing even one GT character Unicode makes order-CER unmeasurable.
        if all(identifier in id_unicode for identifier in gt):
            gt_chars = ''.join(id_unicode[i] for i in gt)
            reordered_chars = ''.join(id_unicode[i] for i in pred)
            metrics['order_cer'] = cer_parts(gt_chars, reordered_chars)
        elif args.require_order_cer:
            missing = [i for i in gt if i not in id_unicode]
            raise ValueError(f'{key}: {len(missing)} character(s) lack GT Unicode, e.g. {missing[:3]}')
        if texts is not None:
            if refs is not None:
                reference = refs[key]
            elif 'order_cer' in metrics:
                reference = gt_chars
            else:
                raise ValueError(f'{key}: E2E CER needs either --gt-text or complete GT Unicode')
            metrics['e2e_cer'] = cer_parts(reference, texts[key])
        scored.append(metrics)

    overall = summarise(scored,
                        has_order_cer=all('order_cer' in p for p in scored),
                        has_e2e_cer=texts is not None)
    by_book = {}
    for p in scored:
        by_book.setdefault(p['book_id'], []).append(p)
    report = {
        'method': (next(iter({r.get('method') for r in preds.values()}))
                   if len({r.get('method') for r in preds.values()}) == 1 else 'mixed'),
        'dataset': str(args.input),
        'predictions': str(args.predictions),
        'protocol': {
            'nes': 'Normalized Edit Similarity over instance IDs, higher is better; '
                   'per page: 1 - Levenshtein / max(sequence lengths); '
                   'macro averages page similarities; micro: 1 - summed distances / '
                   'summed maximum lengths',
            'substring_recall': 'micro over all GT contiguous instance-ID k-grams',
            'emr': 'fraction of pages with exactly equal instance-ID sequence',
            'order_cer': 'micro Levenshtein code-point error using GT character identities re-ordered',
            'e2e_cer': 'micro Levenshtein code-point error between GT and independently supplied OCR text',
            'empty_sequences': 'NES=1 and EMR=1 for two empty permutations; '
                               'zero-denominator CER=0; zero-denominator recall=null',
            'text_processing': 'Unicode code points; all whitespace removed using str.split(); '
                               'no Unicode normalization',
            'missing_unicode': 'overall order CER=null if any page lacks a GT label; no partial-set average',
            'e2e_text_source': (str(args.e2e_predictions) if args.e2e_predictions else
                                ('predicted_text in --predictions (explicit opt-in)' if args.e2e_from_predictions else None)),
            'gt_text_source': str(args.gt_text) if args.gt_text else 'GT character identities in GT order',
        },
        'overall': overall,
        'by_book': {book: summarise(group,
                                   has_order_cer=all('order_cer' in p for p in group),
                                   has_e2e_cer=all('e2e_cer' in p for p in group))
                    for book, group in sorted(by_book.items())},
    }
    out = Path(args.output)
    pages_csv = Path(args.pages_csv) if args.pages_csv else out.with_name(out.stem + '_pages.csv')
    fieldnames = ['book_id', 'page_id', 'n_gt', 'n_pred', 'edit_distance', 'nes',
                  'recall_at_5', 'recall_at_10', 'r5_correct', 'r5_total',
                  'r10_correct', 'r10_total', 'emr', 'order_cer', 'e2e_cer',
                  'order_cer_errors', 'order_cer_gt_chars', 'e2e_cer_errors', 'e2e_cer_gt_chars']
    sources = [args.input, args.predictions, args.gt_text, args.e2e_predictions]
    for row in gt_rows.values():
        sources.extend((row.get('_annotation_path'), row.get('image_path')))
    roots = []
    for source in (args.input, args.dataset_root):
        if source:
            resolved = Path(source).resolve()
            root = next((p for p in (resolved, *resolved.parents)
                         if (p / 'manifest.csv').is_file() and (p / 'annotations').is_dir()), None)
            if root and root not in roots:
                roots.append(root)
    _check_outputs([out, pages_csv], sources, roots)
    # Fully serialize both reports before replacing either destination. Stage
    # each in its destination filesystem so replacement stays atomic per file.
    with ExitStack() as stack:
        staged = []
        for output in (out, pages_csv):
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = stack.enter_context(TemporaryDirectory(prefix='.ordering-evaluation-', dir=output.parent))
            staged.append(Path(temporary) / output.name)
        staged[0].write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        with staged[1].open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for entry in scored:
                record = {field: entry.get(field) for field in fieldnames}
                for prefix in ('order', 'e2e'):
                    parts = entry.get(prefix + '_cer', {})
                    record[prefix + '_cer'] = parts.get('cer')
                    record[prefix + '_cer_errors'] = parts.get('cer_errors')
                    record[prefix + '_cer_gt_chars'] = parts.get('cer_gt_chars')
                writer.writerow(record)
        staged[0].replace(out)
        staged[1].replace(pages_csv)

    def fmt(v: Any) -> str:
        return f'{v * 100:.2f}%' if v is not None else 'N/A'
    print('\n--- KU2OCR reading-order evaluation ---')
    print(f'Pages: {overall["pages"]}, GT instances: {overall["characters"]}')
    print(f'Macro NES:   {fmt(overall["macro_nes"])} (higher is better)')
    print(f'Micro NES:   {fmt(overall["micro_nes"])} (higher is better)')
    print(f'Micro R@5:   {fmt(overall["recall_at_5_micro"])}')
    print(f'Micro R@10:  {fmt(overall["recall_at_10_micro"])}')
    print(f'EMR:         {fmt(overall["emr"])}')
    print(f'Order CER:   {fmt(overall["order_cer_micro"])} '
          f'({overall["order_cer_pages"]}/{overall["pages"]} pages labelled)')
    print(f'E2E CER:     {fmt(overall["e2e_cer_micro"])} '
          f'({overall["e2e_cer_pages"]}/{overall["pages"]} pages available)')
    print('Summary JSON:', out)
    print('Per-page CSV:', pages_csv)


if __name__ == '__main__':
    main()
