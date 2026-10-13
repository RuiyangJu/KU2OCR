"""Create artificial pages to verify plumbing. NOT benchmark data."""
from pathlib import Path
import json
from PIL import Image, ImageDraw
import random


def make_demo(directory, pages=4, seed=42):
    if isinstance(pages, bool) or not isinstance(pages, int) or pages <= 0:
        raise ValueError('pages must be a positive integer')
    rng = random.Random(seed)
    root = Path(directory)
    destinations = [root / 'demo.jsonl'] + [root / f'page_{page:03d}.png' for page in range(pages)]
    if any(path.exists() or path.is_symlink() for path in destinations):
        raise ValueError('Demo output already exists; choose a fresh directory')
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for page in range(pages):
        w,h = 192,192
        im = Image.new('RGB',(w,h),(250,249,243))
        draw = ImageDraw.Draw(im)
        chars = []
        order = 0
        for col in range(3):
            for j in range(4):
                x = 154-col*48 + rng.uniform(-2,2)
                y = 15+j*41+rng.uniform(-2,2)
                box = [x-9,y-9,x+9,y+9]
                draw.rectangle(box, outline=(20,20,20),width=2)
                chars.append({'character_id':f'{page}-{order}', 'bbox':box,'order_index':order})
                order += 1
        rng.shuffle(chars)
        im.save(root/f'page_{page:03d}.png')
        rows.append({'book_id':'synthetic_book', 'page_id':f'page_{page:03d}',
                     'image_path':f'page_{page:03d}.png',
                     'image_width':w,'image_height':h,'characters':chars})
    with (root/'demo.jsonl').open('w',encoding='utf8') as f:
        for r in rows: f.write(json.dumps(r)+'\n')
    return root/'demo.jsonl'

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output', default='examples/demo');p.add_argument('--pages',type=int,default=4)
    a=p.parse_args();print(make_demo(a.output,a.pages))
