import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

IMG_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"]


@dataclass(frozen=True)
class Preprocessing:
    image_size: int = 64
    square_pad: bool = True
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)
    padding_fill: int = 255

    def __post_init__(self):
        if type(self.image_size) is not int or self.image_size < 1:
            raise ValueError('image_size must be a positive integer')
        if type(self.square_pad) is not bool:
            raise ValueError('square_pad must be boolean')
        if not 0 <= self.padding_fill <= 255:
            raise ValueError('padding_fill must be in [0, 255]')
        if (len(self.mean) != 3 or len(self.std) != 3
                or not all(np.isfinite(v) for v in (*self.mean, *self.std))
                or not all(v > 0 for v in self.std)):
            raise ValueError('Expected three finite means and positive standard deviations')


def resolve_preprocessing(args):
    """Use classifier config/checkpoint metadata; reject conflicting overrides."""
    config = Preprocessing()
    if args.checkpoint:
        path = Path(args.checkpoint)
        if path.suffix == '.json':
            import json
            training_config = json.loads(path.read_text(encoding='utf-8'))
            training = training_config.get('args', training_config)
            if 'model' not in training and 'model_name' not in training_config:
                raise ValueError('Expected a CE/KD training config.json, not a METOM processor/model config')
            checkpoint = {**training_config, 'args': training}
        else:
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        training = checkpoint.get('args', {})
        metadata = checkpoint.get('preprocessing', {})
        if not metadata and 'image_size' not in training:
            raise ValueError('Expected a CE/KD student config or checkpoint with preprocessing/image_size')
        if metadata.get('color_mode', 'RGB') != 'RGB':
            raise ValueError('Only RGB classifier inputs are supported')
        if metadata.get('resize_interpolation', 'bilinear') != 'bilinear':
            raise ValueError('ROIAlign only supports bilinear sampling; incompatible checkpoint')
        config = Preprocessing(
            image_size=metadata.get('image_size', training.get('image_size', 64)),
            square_pad=metadata.get('square_pad', not training.get('stretch', False)),
            mean=tuple(metadata.get('mean', config.mean)),
            std=tuple(metadata.get('std', config.std)),
            padding_fill=metadata.get('padding_fill', 255),
        )
    size = config.image_size if args.image_size is None else args.image_size
    pad = config.square_pad if args.stretch is None else not args.stretch
    if args.checkpoint and (size != config.image_size or pad != config.square_pad):
        raise ValueError('--image_size/--stretch conflicts with classifier checkpoint')
    return Preprocessing(size, pad, config.mean, config.std, config.padding_fill)


def find_image_by_stem(image_folder: str, stem: str):
    for ext in IMG_EXTS:
        for suffix in (ext, ext.upper()):
            path = os.path.join(image_folder, stem + suffix)
            if os.path.isfile(path):
                return path
    # Also accept mixed-case extensions such as .JpG, matching predict.py.
    matches = [path for path in Path(image_folder).iterdir()
               if path.is_file() and path.stem == stem and path.suffix.lower() in IMG_EXTS]
    if len(matches) > 1:
        raise ValueError(f'Ambiguous image stem: {stem}')
    if matches:
        return str(matches[0])
    return None


def yolo_xywh_to_xyxy(xc, yc, w, h, W, H, round_coordinates=True):
    """Convert original-image normalized boxes to exclusive pixel bounds."""
    if not round_coordinates:
        # Recover detector FP32 coordinates before floor/ceil, avoiding one-pixel
        # drift when a normalized text round trip lands just below an integer.
        box = np.asarray([(xc - w / 2) * W, (yc - h / 2) * H,
                          (xc + w / 2) * W, (yc + h / 2) * H], dtype=np.float32)
        box[0::2] = box[0::2].clip(0, W)
        box[1::2] = box[1::2].clip(0, H)
        return box.tolist()
    x1 = max(0, min(W, math.floor((xc - w / 2.0) * W)))
    y1 = max(0, min(H, math.floor((yc - h / 2.0) * H)))
    x2 = max(0, min(W, math.ceil((xc + w / 2.0) * W)))
    y2 = max(0, min(H, math.ceil((yc + h / 2.0) * H)))
    return x1, y1, x2, y2


def parse_yolo_line(line: str):
    """Accept detection labels with optional confidence, rejecting bad boxes."""
    parts = line.strip().split()
    if len(parts) not in (5, 6):
        return None
    try:
        values = [float(value) for value in parts]
    except ValueError:
        return None
    if not all(math.isfinite(value) for value in values):
        return None

    cls, xc, yc, bw, bh = values[:5]
    conf = values[5] if len(values) == 6 else None
    if (cls < 0 or not cls.is_integer()
            or not (0 <= xc <= 1 and 0 <= yc <= 1)
            or not (0 < bw <= 1 and 0 < bh <= 1)
            or (conf is not None and not 0 <= conf <= 1)):
        return None
    return int(cls), xc, yc, bw, bh, conf


def characters_to_tensor(crops, image_size=64, mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225)):
    """Batch RGB uint8 crops into normalized CPU FP32 NCHW classifier inputs.

    Accept PIL crops or an OpenCV NHWC batch. Keep the classifier's operation
    order (uint8 -> FP32 -> /255 -> subtract mean -> divide std) before casting
    or uploading. Imports stay local so the PIL crop CLI needs no PyTorch.
    """
    import numpy as np
    import torch

    if not len(crops):
        return torch.empty((0, 3, image_size, image_size), dtype=torch.float32)
    array = crops if isinstance(crops, np.ndarray) else np.stack([
        np.asarray(crop) for crop in crops])
    if array.dtype != np.uint8 or array.shape != (len(crops), image_size, image_size, 3):
        raise ValueError('Expected RGB uint8 crops with shape (N,image_size,image_size,3)')
    pixels = torch.from_numpy(array).permute(0, 3, 1, 2).contiguous().float().div_(255.)
    mean = torch.as_tensor(mean, dtype=torch.float32, device='cpu').reshape(1, 3, 1, 1)
    std = torch.as_tensor(std, dtype=torch.float32, device='cpu').reshape(1, 3, 1, 1)
    return pixels.sub_(mean).div_(std)

