import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from torch.utils.data import Sampler
import yaml

FORMAT = 'detection-replay-v1'
MANIFEST = 'replay_manifest.json'
IMAGE_SUFFIXES = {'.bmp', '.dng', '.jpeg', '.jpg', '.mpo', '.png', '.tif', '.tiff', '.webp', '.pfm', '.heic'}


def resolve_data_yaml(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        direct = path/'data.yaml'
        candidates = [direct] if direct.is_file() else sorted(path.rglob('data.yaml'))
        if len(candidates) != 1:
            raise ValueError(f'Expected one data.yaml below {path}, found {len(candidates)}; select one with --data')
        path = candidates[0]
    if not path.is_file() or path.suffix.lower() not in ('.yaml', '.yml'):
        raise FileNotFoundError(f'Dataset YAML does not exist: {path}')
    return path


def absolute_image(path):
    # Keep the final symlink: YOLO maps images/foo.jpg to sibling labels/foo.txt.
    return str(Path(os.path.abspath(Path(path).expanduser())))


def image_files(entry):
    path = Path(entry)
    if path.is_dir():
        return sorted(absolute_image(p) for p in path.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if path.is_file() and path.suffix.lower() == '.txt':
        files = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if line:
                image = path.parent/line[2:] if line.startswith('./') else Path(line)
                if not image.is_absolute():
                    raise ValueError(f'Image list entries must be absolute or start with ./ in {path}: {line}')
                if image.suffix.lower() in IMAGE_SUFFIXES:
                    files.append(absolute_image(image))
        return sorted(files)
    raise FileNotFoundError(f'Expected an image directory or image-list TXT: {path}')


def pseudo_files(data_yaml):
    data = yaml.safe_load(Path(data_yaml).read_text())
    names = data.get('names')
    if names not in ({0: 'text'}, {'0': 'text'}, ['text']):
        raise ValueError('Replay supports the single detection class 0: text')
    root = Path(data.get('path') or Path(data_yaml).parent).expanduser()
    if not root.is_absolute():
        root = Path(data_yaml).parent/root
    train = data.get('train')
    if not train:
        raise ValueError('NDL data YAML requires a nonempty train entry')
    files = []
    for entry in train if isinstance(train, list) else [train]:
        files.extend(image_files(root/entry))
    if len(set(files)) != len(files):
        raise ValueError('NDL train selection contains duplicate image paths')
    if not files:
        raise ValueError('No NDL training images found')
    return sorted(files)


def inventory_hash(files):
    from ultralytics.data.utils import img2label_paths
    digest = hashlib.sha256()
    for filename, label_path in zip(files, img2label_paths(files)):
        image, label = Path(filename), Path(label_path)
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f'Missing training image or YOLO label: {image}, {label}')
        content = label.read_bytes()
        for number, row in enumerate(content.decode('utf-8').splitlines(), 1):
            if not row.strip():
                continue
            try:
                values = [float(v) for v in row.split()]
            except ValueError as error:
                raise ValueError(f'Invalid YOLO label: {label}:{number}') from error
            if (len(values) != 5 or not all(math.isfinite(v) for v in values)
                    or values[0] != 0 or not all(0 <= v <= 1 for v in values[1:])
                    or values[3] <= 0 or values[4] <= 0):
                raise ValueError(f'Expected class-0 normalized detection label: {label}:{number}')
        stat = image.stat()
        digest.update(json.dumps([filename, stat.st_size, stat.st_mtime_ns], ensure_ascii=False).encode())
        digest.update(hashlib.sha256(content).digest())
    return digest.hexdigest()


def fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def make_plan(data_yaml, replay_root, ratio, seed):
    if not math.isfinite(ratio) or not 0 <= ratio < 1:
        raise ValueError('--replay-ratio must be finite and in [0, 1)')
    data_yaml = resolve_data_yaml(data_yaml)
    pseudo = pseudo_files(data_yaml)
    replay_root = Path(replay_root).expanduser().resolve() if ratio else None
    replay = image_files(replay_root/'images') if replay_root else []
    if ratio and not replay:
        raise ValueError('No replay images found under replay-root/images')
    if set(pseudo) & set(replay):
        raise ValueError('NDL and CODH replay pools overlap')
    payload = {'format': FORMAT, 'pseudo_yaml': str(data_yaml), 'replay_root': str(replay_root) if replay_root else None,
               'ratio': ratio, 'seed': seed, 'pseudo_files': pseudo, 'replay_files': replay,
               'inventory_hash': inventory_hash(pseudo+replay)}
    return {**payload, 'fingerprint': fingerprint(payload)}


def plan_report(plan):
    pseudo = len(plan['pseudo_files'])
    replay = int(math.floor(pseudo*plan['ratio']/(1-plan['ratio'])+.5))
    return {'replay_ratio_requested': plan['ratio'], 'pseudo_samples_per_epoch': pseudo,
            'replay_pool_size': len(plan['replay_files']), 'replay_samples_per_epoch': replay,
            'total_samples_per_epoch': pseudo+replay, 'replay_ratio_actual': replay/(pseudo+replay),
            'replay_root': plan['replay_root'], 'pseudo_yaml': plan['pseudo_yaml'],
            'sampling': 'one full NDL pass; CODH resampled each epoch; replacement only if requested count exceeds pool',
            'seed': plan['seed'], 'fingerprint': plan['fingerprint']}


def restore_plan(checkpoint, marker, data_override=None):
    if marker.get('format') != FORMAT:
        raise ValueError('Unsupported detection replay checkpoint')
    checkpoint = Path(checkpoint)
    candidates = (checkpoint.parent/MANIFEST, checkpoint.parent.parent/MANIFEST)
    manifest = next((p for p in candidates if p.is_file()), None)
    if manifest is None:
        raise FileNotFoundError(f'Replay resume requires {MANIFEST} beside the checkpoint or in its run directory')
    saved = json.loads(manifest.read_text())
    payload = {k: v for k, v in saved.items() if k != 'fingerprint'}
    if fingerprint(payload) != marker.get('fingerprint') or saved.get('fingerprint') != marker.get('fingerprint'):
        raise ValueError('Replay manifest differs from checkpoint')
    current = make_plan(data_override or saved['pseudo_yaml'], saved['replay_root'], saved['ratio'], saved['seed'])
    if current['fingerprint'] != saved['fingerprint']:
        raise ValueError('Replay data, labels or selection changed; use --model for a new run')
    return current


class ReplaySampler(Sampler):
    """Same rounding and epoch-seeding policy as classification ReplaySampler."""
    def __init__(self, pseudo_indices, replay_indices, ratio, seed):
        if not math.isfinite(ratio) or not 0 <= ratio < 1:
            raise ValueError('Replay ratio must be in [0, 1)')
        self.pseudo = np.asarray(pseudo_indices, dtype=np.int64)
        self.replay = np.asarray(replay_indices, dtype=np.int64)
        if not len(self.pseudo):
            raise ValueError('NDL pool is empty')
        if len(set(self.pseudo.tolist()+self.replay.tolist())) != len(self.pseudo)+len(self.replay):
            raise ValueError('Replay sampler pools must be disjoint and unique')
        self.count = int(math.floor(len(self.pseudo)*ratio/(1-ratio)+.5))
        if self.count and not len(self.replay):
            raise ValueError('Replay requested with an empty CODH pool')
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return len(self.pseudo)+self.count

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed+self.epoch)
        replay = rng.choice(self.replay, self.count, replace=self.count > len(self.replay))
        indices = np.concatenate((self.pseudo, replay))
        rng.shuffle(indices)
        return iter(indices.tolist())
