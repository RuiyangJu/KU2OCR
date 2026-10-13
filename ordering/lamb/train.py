"""Standalone Deep-AR training entry point. Run: python train.py --model deep_ar"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

# Resolve from this script, so direct execution also works outside the repo cwd.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "ordering.lamb"
from .utils.training import add_train_args, train_main


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train KU2OCR paper-reconstructed Deep-AR reading order')
    parser.add_argument('--model', choices=('deep_ar',), default='deep_ar',
                        help='Only Deep-AR requires training; simple/adaptive are rule-based')
    add_train_args(parser, default_train='data/train.jsonl', default_val='data/valid.jsonl')
    parser.add_argument('--no-val', action='store_true', help='Train without a validation set')
    args = parser.parse_args(argv)
    if args.no_val:
        args.val = None
    for flag, path in (('--train', args.train), ('--val', args.val)):
        if path is not None and not Path(path).exists():
            parser.error(f"{flag} path does not exist: {path}. Supply {flag} PATH or prepare data first.")
    train_main(args)


if __name__ == '__main__':
    main()
