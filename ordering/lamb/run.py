"""Run an ordering method and write predictions; use ordering/evaluate.py to score."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

# Resolve from this script, so direct execution also works outside the repo cwd.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "ordering.lamb"
import torch
from .cli import _predict_rows, run_prediction


def make_parser():
    parser = argparse.ArgumentParser(description='Predict character reading order; score with ordering/evaluate.py')
    parser.add_argument('--method', choices=('simple', 'adaptive', 'deep_ar'), required=True)
    parser.add_argument('--input', default=str(Path(__file__).resolve().parents[1] / 'dataset'),
                        help='JSONL, canonical dataset, manifest CSV, fold TXT, or annotation JSON; GT order is optional')
    parser.add_argument('--dataset-root', default=None)
    parser.add_argument('--output', default=None, help='Default: results/{method}_predictions.jsonl')
    parser.add_argument('--checkpoint', default='runs/deep_ar/best.pt')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--fixed-distance', type=float, default=42.0)
    parser.add_argument('--reference-size', type=int, default=672)
    parser.add_argument('--adaptive-interpretation', choices=('literal', 'same-column'), default='same-column')
    parser.add_argument('--warichu-overlap', type=float, default=0.55)
    return parser



def _prepare_args(args):
    args.command = 'predict'
    args.output = args.output or f'results/{args.method}_predictions.jsonl'
    return args


def prediction_rows(args):
    """Reference-script interface using the shared prediction engine."""
    yield from _predict_rows(_prepare_args(args))


def main(argv=None):
    parser = make_parser()
    args = _prepare_args(parser.parse_args(argv))
    if not Path(args.input).exists():
        parser.error(f'--input path does not exist: {args.input}. Supply --input PATH or prepare data first.')
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if Path(args.output).resolve() == Path(args.input).resolve():
        parser.error('Prediction output must not overwrite --input')
    run_prediction(args)


if __name__ == '__main__':
    main()
