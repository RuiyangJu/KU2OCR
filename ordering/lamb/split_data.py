"""Reproducible page or book split; this is not the unpublished paper split."""
from pathlib import Path
import json
import random
import argparse
import tempfile
from .utils.data import load_pages


def _same_file(left, right):
    left, right = Path(left).resolve(), Path(right).resolve()
    return left == right or (left.exists() and right.exists() and left.samefile(right))


def _check_destination(destination):
    if destination.exists() and not destination.is_file():
        raise ValueError(f'Split output must be a regular file: {destination}')
    for parent in destination.parents:
        if parent.exists() and not parent.is_dir():
            raise ValueError(f'Split output parent must be a directory: {parent}')


def split_pages(source, out_dir, train_pages, seed=42, dataset_root=None, group_by='page'):
    """Write normalized JSONL, preserving source paths and character metadata.

    For book splits, train_pages is a target: the closest boundary in the
    shuffled list of whole books is selected. The resulting count is printed.
    """
    if group_by not in ('page', 'book_id', 'book_group_id'):
        raise ValueError('group_by must be page, book_id or book_group_id')
    rows = list(load_pages(source, dataset_root=dataset_root))
    if isinstance(train_pages, bool) or not isinstance(train_pages, int) or not 0 <= train_pages <= len(rows):
        raise ValueError('train-pages must lie between zero and number of pages')
    page_ids = ['' if row.get('page_id') is None else str(row['page_id']).strip() for row in rows]
    if any(not page for page in page_ids) or len(page_ids) != len(set(page_ids)):
        raise ValueError('Split input must contain unique, nonempty page IDs')
    images = [Path(row['image_path']).resolve() for row in rows if row.get('image_path')]
    if len(images) != len(set(images)):
        raise ValueError('Split input contains the same page image more than once')
    image_inodes = []
    for image in images:
        if image.exists():
            info = image.stat()
            image_inodes.append((info.st_dev, info.st_ino))
    if len(image_inodes) != len(set(image_inodes)):
        raise ValueError('Split input contains the same page image more than once')
    rng = random.Random(seed)
    if group_by == 'page':
        rng.shuffle(rows)
        train, val = rows[:train_pages], rows[train_pages:]
    else:
        groups = {}
        for row in rows:
            key = row.get(group_by)
            if key is None or not str(key).strip():
                raise ValueError(f'Missing {group_by} for page {row["page_id"]}')
            groups.setdefault(str(key), []).append(row)
        books = list(groups.values())
        rng.shuffle(books)
        boundaries = [0]
        for book in books:
            boundaries.append(boundaries[-1] + len(book))
        candidates = range(len(boundaries))
        if 0 < train_pages < len(rows):
            if len(books) < 2:
                raise ValueError('At least two book groups are required for nonempty train and val splits')
            candidates = range(1, len(books))
        boundary = min(candidates, key=lambda index: abs(boundaries[index] - train_pages))
        train = [row for book in books[:boundary] for row in book]
        val = [row for book in books[boundary:] for row in book]
    out = Path(out_dir)
    destinations = [out / 'train.jsonl', out / 'val.jsonl']
    sources = [Path(source)] + images + [Path(row['_annotation_path']) for row in rows
                                       if row.get('_annotation_path')]
    if Path(source).is_dir():
        sources.append(Path(source) / 'manifest.csv')
    for destination in destinations:
        _check_destination(destination)
        if any(_same_file(destination, original) for original in sources):
            raise ValueError('Split output must not overwrite input, source annotations or images')
    if _same_file(*destinations):
        raise ValueError('Train and validation outputs must be different files')
    out.mkdir(parents=True, exist_ok=True)
    temporary = []
    try:
        for name, collection in (('train', train), ('val', val)):
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=out,
                                             prefix=f'.{name}.', suffix='.tmp', delete=False) as stream:
                temporary.append(Path(stream.name))
                for row in collection:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        for staging, destination in zip(temporary, destinations):
            staging.replace(destination)
    finally:
        for staging in temporary:
            staging.unlink(missing_ok=True)
    print('train', len(train))
    print('val', len(val))
    if group_by == 'page':
        key = 'book_group_id' if all(row.get('book_group_id') for row in rows) else 'book_id'
        overlap = {str(row[key]) for row in train if row.get(key)} & {
            str(row[key]) for row in val if row.get(key)}
        if overlap:
            print(f'WARNING: {len(overlap)} {key} groups occur in both splits; '
                  f'use --group-by {key} for a book-disjoint split.')
    print('WARNING: This is NOT the undocumented original paper split.')
    return destinations


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True)
    ap.add_argument('--dataset-root')
    ap.add_argument('--train-pages',type=int,required=True,
                    help='Exact page count for page splits; target count for whole-book splits')
    ap.add_argument('--group-by',choices=('page', 'book_id', 'book_group_id'),default='page')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--out-dir',required=True)
    args=ap.parse_args()
    split_pages(args.input, args.out_dir, args.train_pages, args.seed, args.dataset_root, args.group_by)

if __name__=='__main__': main()
