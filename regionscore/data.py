from pathlib import Path
import hashlib
import random

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FILL = tuple(int(x * 255) for x in MEAN)


def normalize(image):
    image = (image.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def tile_starts(length, size, overlap):
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < tile size")
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, size - overlap))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def read_all(root):
    root = Path(root)
    images, labels = root / "images", root / "labels"
    if not images.is_dir() or not labels.is_dir():
        raise FileNotFoundError(f"Expected images/ and labels/ inside {root}")
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    paths = sorted(path for path in images.iterdir()
                   if path.suffix.lower() in extensions and path.is_file())
    if not paths:
        raise ValueError(f"No supported images in {images}")
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError("Image stems must be unique so each image has its own YOLO label")
    result = []
    for path in paths:
        label = labels / f"{path.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(f"Missing YOLO label for {path.name}: {label}")
        result.append((path, label))
    orphan_labels = {path.stem for path in labels.glob("*.txt")} - {p.stem for p in paths}
    if orphan_labels:
        examples = ", ".join(sorted(orphan_labels)[:5])
        raise ValueError(f"Labels without a matching supported image: {examples}")
    return result


def read_yolo(path, width, height):
    boxes = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{number}: expected class cx cy w h")
        values = np.asarray([float(x) for x in parts], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"{path}:{number}: non-finite annotation")
        _, cx, cy, bw, bh = values
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f"{path}:{number}: invalid normalized box")
        x1, x2 = np.clip([(cx - bw / 2) * width, (cx + bw / 2) * width], 0, width)
        y1, y2 = np.clip([(cy - bh / 2) * height, (cy + bh / 2) * height], 0, height)
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def box_quads(boxes):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return boxes[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)


def region_target(boxes, valid_pixels, sigma=0.25, expansion=0.0, stride=2):
    height, width = valid_pixels.shape
    if (stride < 1 or height % stride or width % stride
            or not np.isfinite(sigma) or sigma <= 0
            or not np.isfinite(expansion) or expansion < 0):
        raise ValueError("Invalid target dimensions or Gaussian parameters")
    geometry = np.asarray(boxes, dtype=np.float64)
    if geometry.size == 0:
        quads = np.empty((0, 4, 2), dtype=np.float64)
    elif geometry.ndim == 2 and geometry.shape[1] == 4:
        quads = box_quads(geometry)
    elif geometry.ndim == 3 and geometry.shape[1:] == (4, 2):
        quads = geometry
    else:
        raise ValueError("Expected xyxy boxes [N,4] or quadrilaterals [N,4,2]")
    if not np.isfinite(quads).all():
        raise ValueError("Non-finite character coordinates")
    oh, ow = height // stride, width // stride
    target = np.zeros((oh, ow), dtype=np.float32)
    valid = valid_pixels.reshape(oh, stride, ow, stride).min(axis=(1, 3)).astype(np.float32)
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    tolerance = 1e-5
    for quad in quads:
        if abs(cv2.contourArea(quad.astype(np.float32))) < 1e-6:
            continue
        inverse = cv2.getPerspectiveTransform(quad.astype(np.float32), unit)
        clipped = (np.any(quad < -tolerance)
                   or np.any(quad[:, 0] > width + tolerance)
                   or np.any(quad[:, 1] > height + tolerance))
        if clipped:
            support_quad = quad
            margin = 0.0
        else:
            margin = expansion
            if expansion:
                extended = np.array([[-margin, -margin], [1 + margin, -margin],
                                     [1 + margin, 1 + margin], [-margin, 1 + margin]],
                                    dtype=np.float32)
                forward = cv2.getPerspectiveTransform(unit, quad.astype(np.float32))
                support_quad = cv2.perspectiveTransform(extended[None], forward)[0]
            else:
                support_quad = quad
        minimum, maximum = support_quad.min(axis=0), support_quad.max(axis=0)
        left = max(0, int(np.floor(minimum[0] / stride)))
        right = min(ow, int(np.ceil(maximum[0] / stride)))
        top = max(0, int(np.floor(minimum[1] / stride)))
        bottom = min(oh, int(np.ceil(maximum[1] / stride)))
        if left >= right or top >= bottom:
            continue
        # Expand ignored bounds so partially covered stride cells do not
        # become false background examples.
        if clipped:
            left, right = max(0, left - 1), min(ow, right + 1)
            top, bottom = max(0, top - 1), min(oh, bottom + 1)
        xx = (np.arange(left, right, dtype=np.float64) + 0.5) * stride
        yy = (np.arange(top, bottom, dtype=np.float64) + 0.5) * stride
        denominator = inverse[2, 0] * xx[None] + inverse[2, 1] * yy[:, None] + inverse[2, 2]
        if np.any(np.abs(denominator) < 1e-12):
            raise ValueError("Degenerate character homography")
        u = (inverse[0, 0] * xx[None] + inverse[0, 1] * yy[:, None] + inverse[0, 2]) / denominator
        v = (inverse[1, 0] * xx[None] + inverse[1, 1] * yy[:, None] + inverse[1, 2]) / denominator
        if clipped:
            # A conservative AABB of the visible polygon also masks edge cells;
            # it never teaches cut-off character pixels as negative examples.
            valid[top:bottom, left:right] = 0
            continue
        support = ((u >= -margin - tolerance) & (u < 1 + margin + tolerance)
                   & (v >= -margin - tolerance) & (v < 1 + margin + tolerance))
        gaussian = np.exp(-0.5 * (((u - 0.5) / sigma) ** 2 + ((v - 0.5) / sigma) ** 2))
        region = target[top:bottom, left:right]
        np.maximum(region, (gaussian * support).astype(np.float32), out=region)
    return torch.from_numpy(target[None]), torch.from_numpy(valid[None])


def supervised_characters(boxes, width, height, x, y, size, sigma):
    relative = boxes.astype(np.float64) - [x, y, x, y]
    full = ((relative[:, 0] >= -1e-5) & (relative[:, 1] >= -1e-5)
            & (relative[:, 2] <= size + 1e-5) & (relative[:, 3] <= size + 1e-5))
    indices = np.flatnonzero(full)
    result = np.zeros(len(boxes), dtype=bool)
    if not len(indices):
        return result
    selected = relative[indices]
    cells = np.floor((selected[:, :2] + selected[:, 2:]) / 4).astype(np.int64)
    valid = ((cells[:, 0] >= 0) & (cells[:, 1] >= 0)
             & (cells[:, 0] < min(size, width - x) // 2)
             & (cells[:, 1] < min(size, height - y) // 2))
    clipped = relative[~full]
    left = np.maximum(0, np.floor(clipped[:, 0] / 2)).astype(np.int64)
    right = np.minimum(size // 2, np.ceil(clipped[:, 2] / 2)).astype(np.int64)
    top = np.maximum(0, np.floor(clipped[:, 1] / 2)).astype(np.int64)
    bottom = np.minimum(size // 2, np.ceil(clipped[:, 3] / 2)).astype(np.int64)
    intersects = (left < right) & (top < bottom)
    left, right = np.maximum(0, left[intersects] - 1), np.minimum(size // 2, right[intersects] + 1)
    top, bottom = np.maximum(0, top[intersects] - 1), np.minimum(size // 2, bottom[intersects] + 1)
    ignored = ((cells[:, None, 0] >= left) & (cells[:, None, 0] < right)
               & (cells[:, None, 1] >= top) & (cells[:, None, 1] < bottom)).any(axis=1)
    unit = ((cells + 0.5) * 2 - selected[:, :2]) / (selected[:, 2:] - selected[:, :2])
    positive = (np.exp(-0.5 * np.square((unit - 0.5) / sigma).sum(axis=1)) >= 0.1)
    valid &= ~ignored & positive & ((unit >= 0) & (unit <= 1)).all(axis=1)
    result[indices[valid]] = True
    return result


def plan_tiles(boxes, width, height, size, overlap, sigma=0.25):
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("gaussian_sigma must be positive")
    positions = [(x, y) for y in tile_starts(height, size, overlap)
                 for x in tile_starts(width, size, overlap)]
    base_count = len(positions)
    covered = np.zeros(len(boxes), dtype=bool)
    for x, y in positions:
        covered |= supervised_characters(boxes, width, height, x, y, size, sigma)
    for index in np.flatnonzero(~covered):
        if covered[index]:
            continue
        box = boxes[index]
        choices = []
        for first, last, length in ((box[0], box[2], width), (box[1], box[3], height)):
            lower = max(0, int(np.ceil(float(last) - size - 1e-5)))
            upper = min(max(0, length - size), int(np.floor(float(first) + 1e-5)))
            if lower > upper:
                raise ValueError(f"Character {index} cannot fit an integer {size}px crop; "
                                 "increase input_size")
            center = int(round((float(first) + float(last) - size) / 2))
            choices.append(list(dict.fromkeys((max(lower, min(upper, center)), lower, upper))))
        for y in choices[1]:
            for x in choices[0]:
                visible = supervised_characters(boxes, width, height, x, y, size, sigma)
                if visible[index]:
                    positions.append((x, y))
                    covered |= visible
                    break
            else:
                continue
            break
        else:
            raise ValueError(f"Character {index} has no valid positive center in a complete crop; "
                             "increase input_size or inspect overlapping/tiny annotations")
    if not covered.all():
        raise RuntimeError("Incomplete character supervision coverage")
    positions = sorted(set(positions), key=lambda p: (p[1], p[0]))
    return positions, len(positions) - base_count


class CharacterDataset(Dataset):
    def __init__(self, records, settings):
        if settings.get("target_geometry") != "quadrilateral-v1":
            raise ValueError("Unsupported target geometry; use quadrilateral-v1")
        if settings.get("sampling") != "sequential-tiles-v1":
            raise ValueError("Use sequential-tiles-v1; random-crop checkpoints require a new run")
        self.settings = settings
        self.size = int(settings["input_size"])
        if self.size < 64 or self.size % 32:
            raise ValueError("input_size must be a multiple of 32 and >= 64")
        overlap = int(settings["tile_overlap"])
        if not 0 <= overlap < self.size:
            raise ValueError("Require 0 <= tile_overlap < input_size")
        self.records, self.tiles = [], []
        self.coverage = dict(images=0, characters=0, covered_characters=0,
                             supervised_character_centers=0,
                             base_tiles=0, supplemental_tiles=0, total_tiles=0)
        digest = hashlib.sha256()
        for record_index, (path, label) in enumerate(records):
            with Image.open(path) as image:
                width, height = image.size
            boxes = read_yolo(label, width, height)
            try:
                positions, extra = plan_tiles(boxes, width, height, self.size, overlap,
                                               settings["gaussian_sigma"])
            except ValueError as error:
                raise ValueError(f"{path}: {error}") from error
            self.records.append((path, width, height, boxes))
            self.tiles.extend((record_index, x, y) for x, y in positions)
            self.coverage["images"] += 1
            self.coverage["characters"] += len(boxes)
            self.coverage["covered_characters"] += len(boxes)
            self.coverage["supervised_character_centers"] += len(boxes)
            self.coverage["base_tiles"] += len(positions) - extra
            self.coverage["supplemental_tiles"] += extra
            digest.update(f"{path.name}\0{width},{height}\0".encode())
            digest.update(np.asarray(positions, dtype="<i8").tobytes())
        self.coverage["total_tiles"] = len(self.tiles)
        self.plan_fingerprint = digest.hexdigest()

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, index):
        record_index, x, y = self.tiles[index]
        path, width, height, boxes = self.records[record_index]
        image = read_rgb(path)
        if image.shape[:2] != (height, width):
            raise ValueError(f"Image dimensions changed: {path}")
        size = self.size
        ph, pw = min(size, height - y), min(size, width - x)
        patch = np.full((size, size, 3), FILL, dtype=np.uint8)
        patch[:ph, :pw] = image[y:y + ph, x:x + pw]
        valid = np.zeros((size, size), dtype=np.uint8)
        valid[:ph, :pw] = 1
        quads = box_quads(boxes) - [x, y]
        amount = self.settings["color_jitter"]
        patch = patch.astype(np.float32)
        gray = patch.mean(axis=2, keepdims=True)
        patch = gray + random.uniform(1 - amount, 1 + amount) * (patch - gray)
        patch = ((patch - 127.5) * random.uniform(1 - amount, 1 + amount)
                 + 127.5 + random.uniform(-amount, amount) * 255)
        patch = np.clip(patch, 0, 255).astype(np.uint8)
        patch[valid == 0] = FILL
        target, mask = region_target(quads, valid, self.settings["gaussian_sigma"],
                                     self.settings["box_expansion"])
        return normalize(patch), target, mask


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(0)
