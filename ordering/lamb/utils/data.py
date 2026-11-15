from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Character:
    id: str
    bbox: tuple[float, float, float, float]
    order: int | None = None

    @property
    def cx(self): return self.bbox[0] / 2 + self.bbox[2] / 2
    @property
    def cy(self): return self.bbox[1] / 2 + self.bbox[3] / 2
    @property
    def width(self): return self.bbox[2] - self.bbox[0]
    @property
    def height(self): return self.bbox[3] - self.bbox[1]


def _identifier(value: Any) -> str:
    if value is None or not str(value).strip():
        raise ValueError('Missing character instance ID')
    return str(value)


def _order_index(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError('order_index must be an integer')
    try:
        number = int(value)
        if float(value) != number:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f'Invalid order_index: {value!r}') from error
    return number


def decode_page(row: dict[str, Any], labelled: bool = False) -> list[Character]:
    """Decode xyxy characters or xywh instances; reading_order defines dense GT."""
    if not isinstance(row, dict):
        raise ValueError('Each page must be an object')
    if 'characters' in row and 'instances' in row:
        raise ValueError('A page must use one character representation')
    canonical = 'characters' not in row and 'instances' in row
    items = row.get('instances' if canonical else 'characters')
    if not isinstance(items, list):
        raise ValueError('page requires a characters or instances list')
    if canonical and row.get('bbox_format', 'xywh') != 'xywh':
        raise ValueError('Canonical instances require bbox_format="xywh"')
    if canonical and row.get('coordinate_space', 'original_pixels') != 'original_pixels':
        raise ValueError('Canonical instances require original pixel coordinates')
    if not canonical and row.get('bbox_format', 'xyxy') != 'xyxy':
        raise ValueError('Legacy characters require bbox_format="xyxy"')
    if not canonical and row.get('coordinate_space', 'original_pixels') != 'original_pixels':
        raise ValueError('Legacy characters require original pixel coordinates')
    chars = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('Each character must be an object')
        try:
            box = tuple(float(value) for value in item['bbox'])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid bbox: {item.get('bbox')!r}") from error
        if len(box) != 4 or not all(np.isfinite(box)):
            raise ValueError(f"Invalid bbox: {item.get('bbox')!r}")
        if canonical:
            x, y, width, height = box
            box = (x, y, x + width, y + height)
        if (not all(np.isfinite(box)) or box[2] <= box[0] or box[3] <= box[1]
                or not np.isfinite(box[2] - box[0]) or not np.isfinite(box[3] - box[1])):
            raise ValueError(f"Invalid bbox: {item.get('bbox')!r}")
        identifier = _identifier(item.get('instance_id' if canonical else 'character_id'))
        order = None if canonical else _order_index(item.get('order_index'))
        chars.append(Character(identifier, box, order))
    if len({char.id for char in chars}) != len(chars):
        raise ValueError('duplicate character instance ID')
    if canonical and 'reading_order' in row:
        sequence = row['reading_order']
        if not isinstance(sequence, list):
            raise ValueError('reading_order must be a list')
        sequence = [_identifier(value) for value in sequence]
        if len(sequence) != len(chars) or set(sequence) != {char.id for char in chars}:
            raise ValueError('reading_order must contain every instance exactly once')
        rank = {identifier: index for index, identifier in enumerate(sequence)}
        chars = [Character(char.id, char.bbox, rank[char.id]) for char in chars]
    if labelled:
        if any(char.order is None for char in chars):
            raise ValueError('missing ground-truth order')
        if sorted(char.order for char in chars) != list(range(len(chars))):
            raise ValueError('Ground-truth order must be a full 0-based permutation')
    return chars


def gt_ids(chars: list[Character]) -> list[str]:
    if any(char.order is None for char in chars):
        raise ValueError('GT order required')
    if sorted(char.order for char in chars) != list(range(len(chars))):
        raise ValueError('GT order must be a full 0-based permutation')
    return [char.id for char in sorted(chars, key=lambda char: char.order)]


def _dimensions(row: dict) -> tuple[float, float]:
    values = []
    for legacy, canonical in (('image_width', 'width'), ('image_height', 'height')):
        try:
            value = float(row.get(legacy, row.get(canonical, 0)))
            other = float(row.get(canonical, value))
        except (TypeError, ValueError) as error:
            raise ValueError('Image dimensions must be finite positive numbers') from error
        if not np.isfinite(value) or value <= 0 or other != value:
            raise ValueError('Image dimensions must be finite, positive and consistent')
        values.append(value)
    return values[0], values[1]


def _resolve_image_path(path: Path) -> Path:
    """Read legacy detection/dataset paths after its move to dataset_codh.

    Resolve at runtime so existing annotation files and their hashes stay intact.
    """
    path = path.resolve()
    if (not path.is_file() and path.parent.name == 'images'
            and path.parent.parent.name == 'dataset'
            and path.parent.parent.parent.name == 'detection'):
        relocated = path.parent.parent.with_name('dataset_codh') / 'images' / path.name
        if relocated.is_file():
            return relocated
    return path


def _normalise_row(row: dict, image_root: Path) -> dict:
    if not isinstance(row, dict):
        raise ValueError('Each page must be an object')
    chars = decode_page(row)
    # Keep one representation per character rather than duplicating a whole fold.
    normalised = {key: value for key, value in row.items() if key not in ('instances', 'characters')}
    original_items = row['instances' if 'instances' in row else 'characters']
    normalised['characters'] = [
        {**{key: value for key, value in item.items()
            if key not in ('instance_id', 'character_id', 'bbox', 'order_index')},
         'character_id': char.id, 'bbox': list(char.bbox),
         **({'order_index': char.order} if char.order is not None else {})}
        for item, char in zip(original_items, chars)
    ]
    if 'width' in row or 'image_width' in row:
        width, height = _dimensions(row)
        normalised['image_width'], normalised['image_height'] = width, height
    image = row.get('image_path')
    if image:
        normalised['image_path'] = str(_resolve_image_path(image_root / str(image)))
    normalised['bbox_format'] = 'xyxy'
    return normalised


def load_jsonl(path: str | Path) -> Iterator[dict]:
    """Preserve legacy JSONL paths relative to the file's own directory."""
    file = Path(path).resolve()
    with file.open(encoding='utf-8-sig') as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield _normalise_row(json.loads(line), file.parent)
                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError(f'{file}:{line_number}: {error}') from error


def _dataset_root(path: Path, explicit: str | Path | None) -> Path:
    if explicit is not None:
        return Path(explicit).resolve()
    if path.is_dir():
        return path
    for parent in path.parents:
        if (parent / 'manifest.csv').is_file() and (parent / 'annotations').is_dir():
            return parent
    if path.parent.name == 'annotations':
        return path.parent.parent
    if path.parent.parent.name == 'folds':
        return path.parent.parent.parent
    return path.parent


def _read_annotation(path: Path, dataset_root: Path) -> dict:
    with path.open(encoding='utf-8-sig') as stream:
        row = json.load(stream)
    normalised = _normalise_row(row, dataset_root)
    normalised['_annotation_path'] = str(path.resolve())
    return normalised


def load_pages(path: str | Path, dataset_root: str | Path | None = None) -> Iterator[dict]:
    """Read a dataset directory, manifest CSV, fold TXT, page JSON or JSONL.

    Returned rows use characters with xyxy/order_index, image_width/height and
    absolute image_path. Canonical page/book metadata are retained.
    """
    file = Path(path).resolve()
    if file.suffix.lower() in ('.jsonl', '.ndjson'):
        yield from load_jsonl(file)
        return
    root = _dataset_root(file, dataset_root)
    if file.is_dir():
        manifest = file / 'manifest.csv'
        if not manifest.is_file():
            raise ValueError(f'Dataset directory has no manifest.csv: {file}')
        file = manifest
    if file.suffix.lower() == '.json':
        yield _read_annotation(file, root)
    elif file.suffix.lower() == '.csv':
        seen = set()
        with file.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if 'annotation_path' not in (reader.fieldnames or []):
                raise ValueError('Manifest requires an annotation_path column')
            for entry in reader:
                annotation_path = entry['annotation_path']
                if not annotation_path:
                    raise ValueError('Empty annotation_path in manifest')
                annotation = (root / annotation_path).resolve()
                if annotation in seen:
                    raise ValueError(f'Duplicate annotation in manifest: {annotation_path}')
                seen.add(annotation)
                row = _read_annotation(annotation, root)
                for key in ('page_id', 'book_id', 'book_group_id'):
                    if entry.get(key) and entry[key] != str(row.get(key)):
                        raise ValueError(f'Manifest/annotation {key} mismatch: {annotation_path}')
                if entry.get('num_instances') and int(entry['num_instances']) != len(row['characters']):
                    raise ValueError(f'Manifest/annotation candidate count mismatch: {annotation_path}')
                if entry.get('image_path') and _resolve_image_path(root / entry['image_path']) != Path(row['image_path']):
                    raise ValueError(f'Manifest/annotation image path mismatch: {annotation_path}')
                yield row
    elif file.suffix.lower() == '.txt':
        seen = set()
        with file.open(encoding='utf-8-sig') as stream:
            for line_number, line in enumerate(stream, 1):
                entry = line.strip()
                if not entry:
                    continue
                annotation = (root / entry).resolve()
                if annotation in seen:
                    raise ValueError(f'{file}:{line_number}: duplicate annotation')
                seen.add(annotation)
                yield _read_annotation(annotation, root)
    else:
        # Legacy callers did not have to use a .jsonl filename.
        yield from load_jsonl(file)


def check_page(row: dict, labelled: bool = False, need_image: bool = False):
    decode_page(row, labelled=labelled)
    if need_image:
        if not row.get('image_path') or not Path(row['image_path']).is_file():
            raise FileNotFoundError(f"Missing image for {row.get('page_id')}: {row.get('image_path')}")
        _dimensions(row)


class PageDataset(Dataset):
    def __init__(self, jsonl: str | Path, image_size: int = 672, seed: int = 123,
                 shuffle: bool = True, labelled: bool = True,
                 dataset_root: str | Path | None = None):
        if isinstance(image_size, bool) or int(image_size) != image_size or image_size <= 0:
            raise ValueError('image_size must be a positive integer')
        self.rows = list(load_pages(jsonl, dataset_root=dataset_root))
        self.image_size, self.seed = int(image_size), int(seed)
        self.shuffle, self.labelled, self.epoch = shuffle, labelled, 0
        for row in self.rows:
            check_page(row, labelled=labelled, need_image=True)

    def __len__(self): return len(self.rows)

    def set_epoch(self, epoch: int) -> None:
        """Allow deterministic per-epoch candidate reshuffling in training."""
        self.epoch = int(epoch)

    def __getitem__(self, ix):
        row = self.rows[ix]
        chars = decode_page(row, labelled=self.labelled)
        if self.shuffle:
            key = f"{self.seed}:{self.epoch}:{row.get('page_id', ix)}"
            page_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
            random.Random(page_seed).shuffle(chars)
        id_to_pos = {char.id: index for index, char in enumerate(chars)}
        target = ([id_to_pos[identifier] for identifier in gt_ids(chars)]
                  if self.labelled else [-1] * len(chars))
        width, height = _dimensions(row)
        with Image.open(row['image_path']) as original:
            if original.size != (width, height):
                raise ValueError(f"Image dimensions disagree with page metadata: {row.get('page_id')}")
            resized = original.convert('RGB').resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR)
            image = torch.from_numpy(np.asarray(resized, dtype=np.float32).copy()).permute(2, 0, 1) / 255.0
        pixel_xy = torch.tensor([(char.cx, char.cy) for char in chars], dtype=torch.float32).reshape(-1, 2)
        # W,H -> S,S maps centres to cx*S/W,cy*S/H. Normalising by S is
        # equivalent to this division; keep out-of-bounds source centres.
        xy = pixel_xy / torch.tensor([width, height], dtype=torch.float32)
        return {'image': image, 'xy': xy, 'pixel_xy': pixel_xy,
                'target': torch.tensor(target, dtype=torch.long),
                'ids': [char.id for char in chars], 'row': row}


def collate_pages(samples):
    """Pad candidates with mask=False and targets=-1; EOS is model-owned."""
    if not samples:
        raise ValueError('Cannot collate an empty batch')
    nmax = max(1, max(len(sample['ids']) for sample in samples))
    batch_size = len(samples)
    xy = torch.zeros((batch_size, nmax, 2), dtype=torch.float32)
    pixel_xy = torch.zeros_like(xy)
    targets = torch.full((batch_size, nmax), -1, dtype=torch.long)
    mask = torch.zeros((batch_size, nmax), dtype=torch.bool)
    for index, sample in enumerate(samples):
        n = len(sample['ids'])
        if sample['xy'].shape != (n, 2) or sample['target'].shape != (n,):
            raise ValueError('Candidate coordinates and targets must match the ID count')
        if 'pixel_xy' in sample and sample['pixel_xy'].shape != (n, 2):
            raise ValueError('Pixel coordinates must match the ID count')
        if n:
            xy[index, :n] = sample['xy']
            if 'pixel_xy' in sample:
                pixel_xy[index, :n] = sample['pixel_xy']
            targets[index, :n] = sample['target']
            mask[index, :n] = True
    return {'images': torch.stack([sample['image'] for sample in samples]),
            'xy': xy, 'pixel_xy': pixel_xy, 'targets': targets,
            'mask': mask, 'samples': samples}
