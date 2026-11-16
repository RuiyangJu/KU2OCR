import argparse
import math
import os
from pathlib import Path

from PIL import Image, ImageOps


IMG_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"]


def find_image_by_stem(image_folder: str, stem: str):
    for ext in IMG_EXTS:
        for suffix in (ext, ext.upper()):
            path = os.path.join(image_folder, stem + suffix)
            if os.path.isfile(path):
                return path
    return None


def yolo_xywh_to_xyxy(xc, yc, w, h, W, H):
    """Convert original-image normalized boxes to exclusive pixel bounds."""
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


def safe_crop(img, x1, y1, x2, y2):
    """Crop a PIL image; right/bottom bounds may equal its width/height."""
    W, H = img.size
    x1, x2 = max(0, min(W, x1)), max(0, min(W, x2))
    y1, y2 = max(0, min(H, y1)), max(0, min(H, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return img.crop((x1, y1, x2, y2))


def prepare_character(patch, image_size=64, square_pad=True, resample="bilinear"):
    """Match the classifier's PIL preprocessing, without tensor normalization."""
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    interpolation = {"bilinear": Image.Resampling.BILINEAR,
                     "bicubic": Image.Resampling.BICUBIC}[resample]
    image = patch if patch.mode == "RGB" else patch.convert("RGB")
    if square_pad and image.width != image.height:
        width, height = image.size
        side = max(width, height)
        left, top = (side - width) // 2, (side - height) // 2
        image = ImageOps.expand(image, (left, top, side - width - left,
                                       side - height - top), fill=(255, 255, 255))
    return image.resize((image_size, image_size), interpolation)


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


def main(args, crop_batch=None):
    """Run the crop CLI, optionally using an RGB NumPy batch crop function."""
    image_dir, label_dir = Path(args.image_dir), Path(args.labels_dir)
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Image directory not found: {image_dir}")
    if not label_dir.is_dir():
        raise NotADirectoryError(f"Label directory not found: {label_dir}")
    if args.image_size <= 0:
        raise ValueError("--image_size must be positive")
    if args.topk is not None and args.topk <= 0:
        raise ValueError("--topk must be positive")
    if args.conf_thres is not None and not 0 <= args.conf_thres <= 1:
        raise ValueError("--conf_thres must be between 0 and 1")

    txt_files = sorted(label_dir.glob("*.txt"))
    if not txt_files:
        raise RuntimeError(f"No .txt files found in: {label_dir}")

    crop_dir = Path(args.save_root) / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    print(f"Crop coordinates: original image (no 640x640 rescaling). "
          f"Output: RGB {args.image_size}x{args.image_size}, "
          f"square_pad={not args.stretch}, resample={args.resample}")
    missing_images = unreadable_images = processed = total_crops = invalid_boxes = 0

    for txt_path in txt_files:
        stem = txt_path.stem
        img_path = find_image_by_stem(str(image_dir), stem)
        if img_path is None:
            print(f"[WARN] Image not found for label: {stem} (searched in {image_dir})")
            missing_images += 1
            continue
        try:
            with Image.open(img_path) as source:
                # Match the detector's OpenCV decoder for EXIF-oriented photos.
                img = ImageOps.exif_transpose(source).convert("RGB")
        except OSError as error:
            print(f"[WARN] Failed to read image: {img_path}: {error}")
            unreadable_images += 1
            continue

        W, H = img.size
        dets = []
        with txt_path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                parsed = parse_yolo_line(line)
                if parsed is None:
                    print(f"[WARN] Invalid detection: {txt_path}:{line_number}")
                    invalid_boxes += 1
                    continue
                cls_id, xc, yc, bw, bh, conf = parsed
                if (args.conf_thres is not None and conf is not None
                        and conf < args.conf_thres):
                    continue
                bounds = yolo_xywh_to_xyxy(xc, yc, bw, bh, W, H)
                x1, y1, x2, y2 = bounds
                if x2 <= x1 or y2 <= y1:
                    invalid_boxes += 1
                    continue
                # cls_id is the DETECTION class, not a character classification ID.
                dets.append((cls_id, conf, *bounds))

        dets.sort(key=lambda det: -(det[1] if det[1] is not None else 0.0))
        if args.topk is not None:
            dets = dets[:args.topk]

        saved = 0
        if dets:
            per_img_crop_root = crop_dir / stem
            per_img_crop_root.mkdir(parents=True, exist_ok=True)
            # Detections have already been clipped and checked for empty boxes.
            if crop_batch is None:
                characters = (prepare_character(img.crop(det[2:]), args.image_size,
                                                not args.stretch, args.resample)
                              for det in dets)
            else:
                import numpy as np
                characters = map(Image.fromarray, crop_batch(
                    np.asarray(img), [det[2:] for det in dets],
                    args.image_size, not args.stretch))
            for (_, _, x1, y1, x2, y2), character in zip(dets, characters):
                crop_name = f"{stem}_X{x1}_Y{y1}_W{x2 - x1}_H{y2 - y1}"
                crop_path = per_img_crop_root / f"{crop_name}.png"
                k = 1
                while crop_path.exists():
                    crop_path = per_img_crop_root / f"{crop_name}_{k:04d}.png"
                    k += 1
                # PIL preserves RGB order, unlike OpenCV's BGR arrays.
                character.save(crop_path)
                character.close()
                saved += 1

        img.close()
        processed += 1
        total_crops += saved
        print(f"Saved {saved} crops for: {stem}")

    print(f"Finished! processed={processed}, missing_images={missing_images}, "
          f"unreadable_images={unreadable_images}, label_files={len(txt_files)}, "
          f"invalid_boxes={invalid_boxes}, total_crops={total_crops}")


def parse_args(description=__doc__, resample_choices=("bilinear", "bicubic")):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image_dir", required=True,
                        help="Original source images, NOT resized/letterboxed detector inputs")
    parser.add_argument("--labels_dir", required=True,
                        help="Ultralytics YOLO detection labels: class xc yc w h [confidence]")
    parser.add_argument("--save_root", required=True, help="Save RGB characters under crops/<image_stem>/")
    parser.add_argument("--conf_thres", type=float, default=None,
                        help="Minimum detection confidence; 5-column labels are kept")
    parser.add_argument("--topk", type=int, default=None, help="Keep top-k detections per image")
    parser.add_argument("--image_size", type=int, default=64,
                        help="Classifier image size (default: 64, independent of detector imgsz)")
    parser.add_argument("--stretch", action="store_true",
                        help="Disable square padding ONLY if the classifier was trained with --stretch")
    parser.add_argument("--resample", choices=resample_choices, default="bilinear",
                        help="Resize interpolation (default: bilinear)")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
