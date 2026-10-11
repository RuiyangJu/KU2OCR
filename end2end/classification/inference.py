"""app 加载最终分类学生；只依赖 PyTorch、torchvision 和 Pillow。

model, transform, labels = load_classifier("final_model.pth", device="cpu")
with torch.inference_mode():
    index = model(transform(character_crop).unsqueeze(0)).argmax(1).item()
character = chr(int(labels[index][2:], 16))
"""

from pathlib import Path

import torch
from PIL import ImageOps
from torchvision import transforms
from torchvision.models import efficientnet_b0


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


def load_classifier(checkpoint_path, device="cpu"):
    """返回 eval 模式的模型、预处理器和按输出列排序的 U+XXXX 标签。"""
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    if checkpoint.get("model_name") != "efficientnet_b0":
        raise ValueError("预期 EfficientNet-B0 最终分类权重。")
    classes = checkpoint["classes"]
    if (not isinstance(classes, dict) or not classes
            or any(type(index) is not int for index in classes.values())
            or sorted(classes.values()) != list(range(len(classes)))
            or checkpoint["num_classes"] != len(classes)):
        raise ValueError("checkpoint 的 Unicode 映射无效。")
    labels = sorted(classes, key=classes.__getitem__)
    if checkpoint.get("index_to_unicode", labels) != labels:
        raise ValueError("checkpoint 的正向/反向映射不一致。")
    config = checkpoint["preprocessing"]
    steps = [RGB()]
    if config["square_pad"]:
        steps.append(SquarePad(config["padding_fill"]))
    steps.extend([
        transforms.Resize((config["image_size"], config["image_size"]),
                          interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(), transforms.Normalize(config["mean"], config["std"]),
    ])
    model = efficientnet_b0(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, transforms.Compose(steps), labels
