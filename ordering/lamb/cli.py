from __future__ import annotations
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from torch.utils.data import DataLoader
from .utils.data import decode_page, check_page, load_pages, PageDataset, collate_pages
from .methods.simple_rules import RuleConfig, normalize, simple_rules
from .methods.adaptive_rules import adaptive_rules
from .models.deep_ar import DeepAR, predict_batch


def add_common(p):
    p.add_argument('--input', required=True, help='Dataset directory, manifest CSV, fold TXT, page JSON, or legacy JSONL')
    p.add_argument('--dataset-root', help='Root for canonical annotation and image paths; inferred for the standard dataset layout')
    p.add_argument('--method', required=True, choices=('simple', 'adaptive', 'deep_ar'))
    p.add_argument('--output', required=True, help='JSONL output predictions; score with ordering/evaluate.py')
    p.add_argument('--checkpoint', help='Deep-AR .pt checkpoint')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--fixed-distance', type=float, default=42., help='units in normalized 672 reference coordinate')
    p.add_argument('--reference-size', type=int, default=672)
    p.add_argument('--adaptive-interpretation', choices=('literal','same-column'), default='same-column')
    p.add_argument('--warichu-overlap', type=float, default=.55)
    p.add_argument('--batch-size', type=int, default=1)


def _predict_rows(args):
    if args.method in ('simple', 'adaptive'):
        cfg = RuleConfig(fixed_distance=args.fixed_distance,
                         reference_size=args.reference_size,
                         literal_adaptive_condition=(args.adaptive_interpretation == 'literal'),
                         warichu_overlap=args.warichu_overlap)
        for row in load_pages(args.input, dataset_root=args.dataset_root):
            check_page(row)
            chars = decode_page(row)
            chars = normalize(chars, float(row['image_width']), float(row['image_height']), cfg.reference_size)
            pred = simple_rules(chars, cfg) if args.method == 'simple' else adaptive_rules(chars, cfg)
            yield row, pred
    else:
        if not args.checkpoint: raise ValueError('--checkpoint is required for --method deep_ar')
        if args.device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        if not Path(args.checkpoint).is_file():
            raise FileNotFoundError(f'Deep-AR checkpoint not found: {args.checkpoint}. Train Deep-AR first.')
        ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        cfg = ckpt['config']
        model = DeepAR(cfg['dim'], cfg['hidden'], cfg['heads'])
        model.load_state_dict(ckpt['model']); model.to(args.device).eval()
        ds = PageDataset(args.input, image_size=cfg['image_size'], shuffle=False,
                         labelled=False, dataset_root=args.dataset_root)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_pages)
        for batch in loader:
            pred = predict_batch(model, batch, torch.device(args.device))
            for sample, seq in zip(batch['samples'], pred):
                yield sample['row'], seq


def _same_file(left, right):
    left, right = Path(left), Path(right)
    return (left.resolve() == right.resolve()
            or (left.exists() and right.exists() and left.samefile(right)))


def _canonical_root(args):
    source = Path(getattr(args, 'dataset_root', None) or args.input).resolve()
    return next((parent for parent in (source, *source.parents)
                 if (parent / 'annotations').is_dir() and (parent / 'manifest.csv').is_file()), None)


def _check_output_sources(outputs, sources, canonical_root=None):
    for output in outputs:
        if output.is_dir():
            raise ValueError(f'Output must be a file: {output}')
        resolved = output.resolve()
        if (canonical_root is not None and output.exists()
                and (resolved == canonical_root or canonical_root in resolved.parents)):
            raise ValueError(f'Output must not overwrite dataset files: {output}')
        for source in sources:
            if source and _same_file(output, source):
                raise ValueError(f'Prediction output must not overwrite a source file: {source}')


def run_prediction(args):
    """Publish only complete, structurally valid predictions, without GT scoring."""
    seen_pages = set()
    out = Path(args.output)
    outputs = [out]
    root = _canonical_root(args)
    _check_output_sources(outputs, [args.input, getattr(args, 'checkpoint', None)], root)
    if getattr(args, 'batch_size', 1) < 1:
        raise ValueError('batch-size must be positive')
    out.parent.mkdir(parents=True, exist_ok=True)
    # Read/check every page into temporary results before publishing. A malformed
    # later page must not truncate old results or any source annotation/image.
    with TemporaryDirectory(prefix='.ordering-prediction-', dir=out.parent) as temporary:
        staged_out = Path(temporary) / 'predictions.jsonl'
        count = 0
        with staged_out.open('w', encoding='utf8') as stream:
            for row, seq in _predict_rows(args):
                _check_output_sources(outputs, [row.get('_annotation_path'), row.get('image_path')], root)
                page_id = row.get('page_id')
                book_id = row.get('book_id')
                if (isinstance(page_id, bool) or not isinstance(page_id, (str, int))
                        or not str(page_id).strip()):
                    raise ValueError('Prediction input needs a nonempty string/integer page_id')
                if book_id is not None and (isinstance(book_id, bool) or not isinstance(book_id, (str, int))):
                    raise ValueError('book_id must be a string/integer or null')
                key = ('' if book_id is None else str(book_id), str(page_id))
                if key in seen_pages:
                    raise ValueError(f'Duplicate book_id/page_id in prediction input: {key}')
                seen_pages.add(key)
                candidates = {char.id for char in decode_page(row)}
                if (not isinstance(seq, list) or any(not isinstance(cid, str) or not cid.strip() for cid in seq)
                        or len(seq) != len(candidates) or set(seq) != candidates):
                    raise ValueError(f'{key}: prediction must contain every candidate instance ID exactly once')
                result = {'book_id': row.get('book_id'), 'page_id': page_id,
                          'method': args.method, 'predicted_order': seq}
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                count += 1
        if not count:
            raise ValueError('Prediction input contains no pages')
        staged_out.replace(out)
    print(f'Wrote {count} pages: {out}')


def main(argv=None):
    # run.py imports this prediction engine without loading evaluation/training.
    from .utils.training import add_train_args, train_main
    p = argparse.ArgumentParser(description='Paper-constrained Kuzushiji character ordering reconstruction')
    sub = p.add_subparsers(dest='command', required=True)
    pt = sub.add_parser('train', help='Train Deep-AR (section 3.4)')
    add_train_args(pt)
    prediction = sub.add_parser('predict', help='Write predictions only; score with ordering/evaluate.py')
    add_common(prediction)
    val = sub.add_parser('validate', help='Validate canonical dataset/fold input or legacy JSONL')
    val.add_argument('--input', required=True)
    val.add_argument('--dataset-root')
    val.add_argument('--labelled', action='store_true')
    val.add_argument('--need-image', action='store_true')
    args = p.parse_args(argv)
    if args.command == 'train': train_main(args)
    elif args.command == 'predict': run_prediction(args)
    elif args.command == 'validate':
        num = 0
        for row in load_pages(args.input, dataset_root=args.dataset_root):
            check_page(row, labelled=args.labelled, need_image=args.need_image)
            num += 1
        print(f'VALID: {num} pages')

if __name__ == '__main__': main()
