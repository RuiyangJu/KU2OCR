from pathlib import Path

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


def load_classifier(checkpoint_path, device="cpu"):
    """Return the model in eval mode, preprocessing transform, and U+XXXX labels in output-column order."""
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
    if checkpoint.get("index_to_unicode", labels) != labels:
        raise ValueError("The forward and reverse mappings in the checkpoint are inconsistent.")
    config = checkpoint["preprocessing"]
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
    model.to(device).eval()
    return model, transforms.Compose(steps), labels
