import argparse
from pathlib import Path

from PIL import Image, ImageDraw


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_boxes(label_path):
    """Read class cx cy w h [confidence] with normalized YOLO coordinates."""
    boxes = []
    with label_path.open("r", encoding="utf-8-sig") as labels:
        for line_number, line in enumerate(labels, 1):
            fields = line.split()
            if not fields:
                continue
            try:
                if len(fields) not in (5, 6):
                    raise ValueError("Expected 5 or 6 columns")
                cx, cy, width, height = map(float, fields[1:5])
                if not (0 <= cx <= 1 and 0 <= cy <= 1
                        and 0 < width <= 1 and 0 < height <= 1):
                    raise ValueError("Box coordinates must be normalized to [0, 1], with positive width and height")
            except ValueError as exc:
                raise ValueError(f"{label_path}:{line_number}: {exc}") from exc
            boxes.append((cx, cy, width, height))
    return boxes


def visualize_detections(images_dir, labels_dir, output_dir, line_width=4):
    images_dir = Path(images_dir).expanduser().resolve()
    labels_dir = Path(labels_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if not images_dir.is_dir():
        raise ValueError(f"Image directory does not exist: {images_dir}")
    if not labels_dir.is_dir():
        raise ValueError(f"TXT directory does not exist: {labels_dir}")
    if output_dir in (images_dir, labels_dir):
        raise ValueError("Output directory must differ from the image and TXT directories")
    if line_width < 1:
        raise ValueError("Line width must be positive")

    label_paths = sorted(labels_dir.glob("*.txt"))
    if not label_paths:
        raise ValueError(f"No .txt files found in: {labels_dir}")

    # Match images by filename stem, including images in subdirectories.
    images = {}
    for path in images_dir.rglob("*"):
        if (path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                and not (images_dir in output_dir.parents and output_dir in path.parents)):
            images.setdefault(path.stem, []).append(path)

    output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for label_path in label_paths:
        candidates = images.get(label_path.stem, [])
        if len(candidates) != 1:
            reason = "No matching image" if not candidates else "Multiple matching images"
            print(f"Skipped {label_path.name}: {reason}")
            continue

        try:
            boxes = read_boxes(label_path)
            with Image.open(candidates[0]) as source:
                image = source.convert("RGB")
            draw = ImageDraw.Draw(image)
            image_width, image_height = image.size
            for cx, cy, width, height in boxes:
                left = max(0, min(image_width - 1, (cx - width / 2) * image_width))
                top = max(0, min(image_height - 1, (cy - height / 2) * image_height))
                right = max(0, min(image_width - 1, (cx + width / 2) * image_width))
                bottom = max(0, min(image_height - 1, (cy + height / 2) * image_height))
                draw.rectangle((left, top, right, bottom), outline=(0, 255, 0), width=line_width)

            out_path = output_dir / f"{label_path.stem}.png"
            if out_path.resolve() == candidates[0].resolve():
                raise ValueError("Output path matches the source image")
            image.save(out_path)
            saved += 1
            print(f"Saved: {out_path}")
        except (OSError, ValueError) as exc:
            print(f"Skipped {label_path.name}: {exc}")

    skipped = len(label_paths) - saved
    print(f"Done: {saved} saved, {skipped} skipped. Output directory: {output_dir}")
    return saved, skipped


def main():
    parser = argparse.ArgumentParser(description="Draw YOLO detection boxes without text")
    parser.add_argument("--images", "--image", dest="images", help="Source image directory, including subdirectories")
    parser.add_argument("--labels", "--txt", dest="labels", help="YOLO prediction TXT directory")
    parser.add_argument("--out", "--output", dest="out", help="Visualization output directory")
    parser.add_argument("--line-width", type=int, default=6, help="Box line width (default: 6)")
    args = parser.parse_args()

    def get_path(value, prompt):
        value = value if value is not None else input(prompt)
        value = value.strip().strip("\"'")
        if not value:
            parser.error("Path cannot be empty")
        return value

    images_dir = get_path(args.images, "Enter source image directory: ")
    labels_dir = get_path(args.labels, "Enter prediction TXT directory: ")
    output_dir = get_path(args.out, "Enter output directory: ")
    try:
        saved, skipped = visualize_detections(images_dir, labels_dir, output_dir, args.line_width)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not saved and skipped:
        parser.exit(1)


if __name__ == "__main__":
    main()
