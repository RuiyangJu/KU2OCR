"""Generic CODH-like coordinate CSV -> this repo's JSONL.

Use --order-column 'Char ID' for the verified CODH source of this project.
Both C-prefixed Char IDs and numeric order keys are converted to dense ranks.
For other sources, verify the column semantics before selecting it.
This script does not infer order from filenames or row order.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import re
import tempfile
from pathlib import Path
from PIL import Image


def _order_number(value):
    if not isinstance(value, str):
        raise ValueError(f'Invalid order key: {value!r}')
    value = value.strip()
    if re.fullmatch(r'C[0-9]+', value):
        return int(value[1:])
    if re.fullmatch(r'[+-]?[0-9]+', value):
        return int(value)
    raise ValueError(f'Order key {value!r} must be an integer or a C-prefixed Char ID')


def to_jsonl(csv_files, images_root, output, order_column=None, id_column='Char ID'):
    root=Path(images_root).resolve()
    csv_files = [Path(path).resolve() for path in csv_files]
    if len(csv_files) != len(set(csv_files)):
        raise ValueError('The same coordinate CSV was supplied more than once')
    out = Path(output).resolve()
    if out in csv_files or (out.exists() and any(out.samefile(path) for path in csv_files)):
        raise ValueError('Output must not overwrite a source CSV')
    img_index={}
    # CODH's characters directory contains a million crops, not page images.
    for directory, folders, filenames in os.walk(root):
        folders[:] = [name for name in folders if name != 'characters']
        for filename in filenames:
            path = Path(directory) / filename
            if path.suffix.lower() in ('.jpg','.jpeg','.png','.tiff','.tif'):
                if path.stem in img_index:
                    raise ValueError(f'Ambiguous page image {path.stem}: {img_index[path.stem]} and {path}')
                img_index[path.stem] = path
    if out in img_index.values() or (out.exists() and any(out.samefile(path) for path in img_index.values())):
        raise ValueError('Output must not overwrite a source image')
    rows={}
    page_books = {}
    for csv_file in csv_files:
        book=Path(csv_file).stem.removesuffix('_coordinate')
        with open(csv_file,encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            needed={'Image','X','Y','Width','Height'}
            if not needed.issubset(reader.fieldnames or []):
                raise ValueError(f'Missing headers {sorted(needed-set(reader.fieldnames or []))} in {csv_file}')
            if order_column and order_column not in reader.fieldnames:
                raise ValueError(f'No order column {order_column!r} in {csv_file}')
            for idx,r in enumerate(reader):
                image_id=(r['Image'] or '').strip()
                if not image_id: raise ValueError(f'Missing Image in {csv_file}:{idx + 2}')
                if image_id in page_books and page_books[image_id] != book:
                    raise ValueError(f'Page {image_id!r} occurs in multiple books')
                page_books[image_id] = book
                try:
                    x,y,w,h=[float(r[k]) for k in ('X','Y','Width','Height')]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'Invalid source xywh box in {csv_file}:{idx + 2}') from exc
                if not all(math.isfinite(v) for v in (x,y,w,h,x+w,y+h)) or w <= 0 or h <= 0:
                    raise ValueError(f'Invalid source xywh box in {csv_file}: {image_id}')
                cid=(r.get(id_column) or '').strip() or f'{book}:{image_id}:{idx}'
                data={'character_id':cid,'bbox':[x,y,x+w,y+h]}
                if r.get('Unicode'):
                    data['unicode'] = r['Unicode']
                if order_column:
                    # numeric with 1-based or 0-based arbitrary gaps accepted,
                    # converted to ranks within the same page below.
                    try: data['_raw_order'] = _order_number(r[order_column])
                    except ValueError as exc:
                        raise ValueError(f"Invalid order column {order_column!r}: {r[order_column]!r}") from exc
                key=(book,image_id)
                rows.setdefault(key,[]).append(data)
    output_rows = []
    for (book, page), chars in rows.items():
        if len({c['character_id'] for c in chars}) != len(chars):
            raise ValueError(f'Duplicate character IDs in {page}')
        if page not in img_index:
            raise FileNotFoundError(f'Missing page image {page} under {images_root}')
        path=img_index[page]
        with Image.open(path) as im: width,height=im.size
        if order_column:
            raw=[c.pop('_raw_order') for c in chars]
            if len(set(raw))!=len(raw): raise ValueError(f'non-unique order keys in {page}')
            index={v:i for i,v in enumerate(sorted(raw))}
            for c,v in zip(chars,raw): c['order_index']=index[v]
        output_rows.append({'book_id':book,'page_id':page,'image_path':str(path.resolve()),
                            'image_width':width,'image_height':height,'characters':chars})
    out.parent.mkdir(parents=True,exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=out.parent,
                                         prefix=f'.{out.name}.', suffix='.tmp', delete=False) as fp:
            temporary = Path(fp.name)
            for row in output_rows:
                fp.write(json.dumps(row,ensure_ascii=False)+'\n')
        temporary.replace(out)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f'Wrote {len(rows)} pages to {out}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',nargs='+',required=True,help='One or more CODH-style CSV')
    p.add_argument('--images-root',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--order-column',default=None,help='Use only after verifying column represents character reading rank')
    p.add_argument('--id-column',default='Char ID')
    a=p.parse_args()
    to_jsonl(a.csv,a.images_root,a.output,a.order_column,a.id_column)

if __name__=='__main__': main()
