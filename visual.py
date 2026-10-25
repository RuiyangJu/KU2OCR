import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parent
FONT_FILENAME = "NotoSansCJKjp-Regular.otf"
FONT_URL = (
    "https://raw.githubusercontent.com/notofonts/noto-cjk/"
    "Sans2.004/Sans/OTF/Japanese/" + FONT_FILENAME
)


def download_font(destination, font_size):
    """Cache a Japanese font, validating it before replacing the cached file."""
    temporary_path = None
    print(f"No usable Japanese font found; downloading to {destination}", file=sys.stderr)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".otf",
                                         delete=False) as temporary:
            temporary_path = Path(temporary.name)
            with urlopen(FONT_URL, timeout=30) as response:
                shutil.copyfileobj(response, temporary)
        font = ImageFont.truetype(str(temporary_path), font_size)
        temporary_path.replace(destination)
        return font
    except OSError as error:
        raise OSError(
            f"Could not download Japanese font from {FONT_URL}: {error}. "
            "Check your network connection or specify a font file with --font."
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_font(font_path, font_size):
    if font_path is not None:
        return ImageFont.truetype(str(Path(font_path).expanduser()), font_size)
    cached_font = ROOT / "fonts" / FONT_FILENAME
    for candidate in (
        ROOT / "NotoSansCJK-Regular.ttc",
        cached_font,
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf"),
    ):
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), font_size)
            except OSError:
                continue
    return download_font(cached_font, font_size)


def draw_items(image_path, items, out_path, font, draw_bbox=True, expected_size=None):
    with Image.open(image_path) as original:
        img = ImageOps.exif_transpose(original).convert("RGB")
    if expected_size is not None and list(expected_size) != [img.height, img.width]:
        raise ValueError(f"Image size does not match prediction original_size_hw: {image_path}")
    draw = ImageDraw.Draw(img)
    for text, bbox in items:
        x1, y1, x2, y2 = bbox
        if draw_bbox:
            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
        if text:
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            tx = (x1 + x2 - (right - left)) / 2 - left
            ty = (y1 + y2 - (bottom - top)) / 2 - top
            draw.text((tx, ty), text, font=font, fill=(0, 255, 0))
    out_path = Path(out_path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print("Saved:", out_path)


def draw_first_char_pillow(image_path, json_path, out_path, font_path=None,
                           font_size=64, draw_bbox=True):
    """Keep support for the original annotation JSON: char + bbox [x, y, w, h]."""
    with open(json_path, "r", encoding="utf-8") as handle:
        annotations = json.load(handle)
    items = []
    for item in annotations:
        chars, bbox = item.get("char", []), item.get("bbox")
        if not chars or bbox is None or len(bbox) != 4:
            continue
        x, y, w, h = bbox
        items.append((str(chars[0]), (x, y, x + w, y + h)))
    draw_items(image_path, items, out_path, load_font(font_path, font_size), draw_bbox)


def prediction_pages(path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                page = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(page, dict) or not isinstance(page.get("characters"), list):
                raise ValueError(f"Expected a predict.py page record at {path}:{line_number}")
            yield page


def resolve_image(page, predictions_path, image_override=None):
    source = image_override or page.get("source_image")
    if not source:
        raise ValueError("Prediction has no source_image; specify the original image with --image")
    source = Path(source).expanduser()
    if image_override is None:
        # Older predictions still refer to dataset/ after it was renamed.
        source = Path(*("dataset_ndl" if part == "dataset" else part
                        for part in source.parts))
    # predict.py normally records an absolute path. Also accept relative paths
    # from the caller, the predictions directory, or the project directory.
    candidates = [source] if source.is_absolute() else [
        source, predictions_path.parent / source, ROOT / source,
    ]
    if image_override is None:
        candidates.append(ROOT / "end2end" / "dataset_ndl" / "img" / source.name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Original image not found: {source}; use --image for a single page")


def visualize_predictions(input_path, output_dir, font_path=None, font_size=64,
                          draw_bbox=True, image_path=None):
    input_path = Path(input_path).expanduser()
    if input_path.is_dir():
        input_path = input_path / "predictions.jsonl"
    if not input_path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {input_path}")
    output_dir = Path(output_dir).expanduser()
    font = load_font(font_path, font_size)
    pages = prediction_pages(input_path)
    if image_path is not None:
        # An explicit image can only correspond to one page.
        pages = list(pages)
        if len(pages) != 1:
            raise ValueError("--image requires a predictions file containing exactly one page")
    count = 0
    used_names = set()
    for page in pages:
        image = resolve_image(page, input_path, image_path)
        name = str(page.get("image_id") or image.stem)
        if name in {".", ".."} or "/" in name or "\\" in name:
            raise ValueError(f"Invalid image_id for output filename: {name!r}")
        if name in used_names:
            raise ValueError(f"Duplicate output image_id: {name}")
        used_names.add(name)
        items = []
        for item in page["characters"]:
            bbox = item.get("bbox_xyxy")
            if bbox is None or len(bbox) != 4:
                raise ValueError(f"Invalid bbox_xyxy in page {name}")
            classification = item.get("classification") or {}
            text = classification.get("character", "")
            if not text and classification.get("unicode"):
                text = chr(int(classification["unicode"].removeprefix("U+"), 16))
            items.append((str(text or ""), bbox))
        draw_items(image, items, output_dir / f"{name}.png", font, draw_bbox,
                   expected_size=page.get("original_size_hw"))
        count += 1
    if not count:
        raise ValueError(f"No prediction pages found: {input_path}")
    print(f"Saved {count} page(s) to {output_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--source", type=Path,
                        help="predict.py output directory or predictions.jsonl")
    parser.add_argument("--output", "--out", dest="output", required=True, type=Path,
                        help="Output directory for predictions; output image file for legacy --json")
    parser.add_argument("--image", type=Path, help="Original image override (single page), or legacy input image")
    parser.add_argument("--json", type=Path, help="Legacy annotation JSON containing char and bbox")
    parser.add_argument("--font", type=Path,
                        help="Font file (default: auto-detect Japanese font, download if missing)")
    parser.add_argument("--font-size", "--font_size", type=int, default=16, help="Font size (default: 16)")
    parser.add_argument("--no-bbox", "--no_bbox", action="store_true", help="Disable bounding boxes")
    args = parser.parse_args(argv)
    if args.font_size <= 0:
        parser.error("--font-size must be positive")
    if (args.input is None) == (args.json is None):
        parser.error("Specify either --input or --json")
    if args.json is not None and args.image is None:
        parser.error("--json requires --image")
    try:
        if args.input is not None:
            visualize_predictions(args.input, args.output, args.font, args.font_size,
                                  not args.no_bbox, args.image)
        else:
            draw_first_char_pillow(args.image, args.json, args.output, args.font,
                                   args.font_size, not args.no_bbox)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
