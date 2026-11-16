from pathlib import Path
import hashlib
import json
import math
import re
import unicodedata

import torch
from PIL import ImageOps
from torchvision import transforms
from torchvision.models import efficientnet_b0, resnet18


class SquarePad:
    def __init__(self, fill=255):
        self.fill = fill

    def __call__(self, image):
        width, height = image.size
        side = max(width, height)
        left, top = (side - width) // 2, (side - height) // 2
        return ImageOps.expand(image, (left, top, side - width - left, side - height - top),
                               fill=(self.fill, self.fill, self.fill))


class RGB:
    def __call__(self, image):
        return image.convert("RGB")


def unicode_label_to_text(label):
    """Decode one class unit, preserving attached marks and variation selectors."""
    if not isinstance(label, str) or not re.fullmatch(r'U\+[0-9A-F]{4,6}(?:_U\+[0-9A-F]{4,6})*', label):
        raise ValueError(f'Expected canonical Unicode class label: {label!r}')
    codepoints = [int(part[2:], 16) for part in label.split('_')]
    if any(number > 0x10FFFF or 0xD800 <= number <= 0xDFFF for number in codepoints):
        raise ValueError(f'Invalid Unicode scalar class: {label!r}')
    if any(unicodedata.category(chr(number)) not in {'Mn', 'Mc', 'Me'}
           and not 0xFE00 <= number <= 0xFE0F and not 0xE0100 <= number <= 0xE01EF
           for number in codepoints[1:]):
        raise ValueError(f'Expected one character unit in class label: {label!r}')
    return ''.join(chr(number) for number in codepoints)


def load_classifier(checkpoint_path, device="cpu"):
    """Return the FP32 eval model, PIL preprocessing transform, and ordered Unicode labels.

    Cropper output is already normalized; pass it directly to the model without
    applying this PIL transform again. Use the same device for both stages."""
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    model_name = checkpoint.get("model_name")
    if model_name not in {"resnet18", "efficientnet_b0"}:
        raise ValueError(f"Unsupported classifier architecture: {model_name!r}")
    classes = checkpoint["classes"]
    if (not isinstance(classes, dict) or not classes
            or any(type(index) is not int for index in classes.values())
            or sorted(classes.values()) != list(range(len(classes)))
            or checkpoint["num_classes"] != len(classes)):
        raise ValueError("Invalid Unicode mapping in the checkpoint.")
    labels = sorted(classes, key=classes.__getitem__)
    for label in labels:
        unicode_label_to_text(label)
    if 'classes_sha256' in checkpoint:
        digest = hashlib.sha256(json.dumps(classes, sort_keys=True).encode()).hexdigest()
        if checkpoint['classes_sha256'] != digest:
            raise ValueError('Checkpoint Unicode mapping checksum is inconsistent.')
    if checkpoint.get("index_to_unicode", labels) != labels:
        raise ValueError("The forward and reverse mappings in the checkpoint are inconsistent.")
    config = checkpoint["preprocessing"]
    if (config.get('color_mode') != 'RGB' or config.get('resize_interpolation') != 'bilinear'
            or type(config.get('image_size')) is not int or config['image_size'] <= 0
            or type(config.get('square_pad')) is not bool
            or type(config.get('padding_fill')) is not int or not 0 <= config['padding_fill'] <= 255):
        raise ValueError('Unsupported classifier preprocessing metadata.')
    for name in ('mean', 'std'):
        values = config.get(name)
        if (not isinstance(values, (list, tuple)) or len(values) != 3
                or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values)
                or name == 'std' and any(v <= 0 for v in values)):
            raise ValueError(f'Invalid classifier normalization {name}.')
    steps = [RGB()]
    if config["square_pad"]:
        steps.append(SquarePad(config["padding_fill"]))
    steps.extend([
        transforms.Resize((config["image_size"], config["image_size"]),
                          interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(), transforms.Normalize(config["mean"], config["std"]),
    ])
    if model_name == "resnet18":
        model = resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    else:
        model = efficientnet_b0(weights=None)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device=device, dtype=torch.float32).eval()
    return model, transforms.Compose(steps), labels
