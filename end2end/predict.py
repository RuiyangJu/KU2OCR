import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.parse import quote


ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--stage', choices=('all', 'detect', 'classify'), default='all')
    parser.add_argument('--source', type=Path, default=ROOT / 'dataset/img')
    parser.add_argument('--detector', type=Path, default=ROOT / 'detection/final_model.pt')
    parser.add_argument('--classifier', type=Path, default=ROOT / 'classification/final_model.pth')
    parser.add_argument('--crops-dir', type=Path, help='Required for classify: tensors/ from crop/run.py')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='auto', help='auto, cpu, 0, or cuda:0')
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--conf', type=float, default=0.1)
    parser.add_argument('--iou', type=float, default=0.7)
    parser.add_argument('--max-det', type=int, default=1000)
    parser.add_argument('--batch-size', '--batch_size', '--batch', type=int, default=1,
                        help='Images per detector call; folders are processed in bounded batches')
    parser.add_argument('--recursive', action='store_true', help='Include subfolders; image stems must remain unique')
    parser.add_argument('--classification-batch-size', type=int, default=512)
    parser.add_argument('--roi-batch-size', type=int, default=256)
    parser.add_argument('--cpu-threads', type=int, default=1)
    parser.add_argument('--max-images', type=int, help='Limit pages for a smoke test')
    parser.add_argument('--save-crops', action='store_true', help='all: also save normalized FP32 tensors')
    parser.add_argument('--save-preview', action='store_true', help='Save box overlays and first 64 classified crops per page')
    args = parser.parse_args(argv)
    for key in ('imgsz', 'max_det', 'batch_size', 'classification_batch_size', 'roi_batch_size', 'cpu_threads', 'max_images'):
        if getattr(args, key) is not None and getattr(args, key) <= 0:
            parser.error(f'{key} must be positive')
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (args.conf, args.iou)):
        parser.error('conf and iou must be finite and in [0,1]')
    if args.stage == 'classify' and args.crops_dir is None:
        parser.error('--stage classify requires --crops-dir')
    args.output = args.output or ROOT / 'outputs' / args.stage
    if args.save_crops and args.stage != 'all':
        parser.error('--save-crops applies to --stage all')
    return args


def collect_inputs(args):
    source = (args.crops_dir if args.stage == 'classify' else args.source).resolve()
    if args.stage == 'classify':
        paths = sorted(source.glob('*.pt')) if source.is_dir() else [source] if source.is_file() and source.suffix == '.pt' else []
    elif source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
        paths = [source]
    elif source.is_dir():
        entries = source.rglob('*') if args.recursive else source.iterdir()
        paths = sorted(p for p in entries if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    else:
        paths = []
    if not paths:
        raise FileNotFoundError(f'No supported inputs: {source}')
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError('Input filenames must have distinct stems')
    return paths


def detection_pages(detector, paths, args, device):
    import numpy as np
    from end2end.image_io import read_bgr

    for start in range(0, len(paths), args.batch_size):
        selected = paths[start:start + args.batch_size]
        # OpenCV supplies oriented BGR directly for both single images and batches.
        originals = [read_bgr(path) for path in selected]
        results = iter(detector.predict(source=originals, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                       max_det=args.max_det, device=str(device), batch=len(selected), rect=True,
                                       half=False, save=False, save_txt=False, verbose=False, stream=True))
        for path, original in zip(selected, originals):
            try:
                result = next(results)
            except StopIteration as error:
                raise RuntimeError('Detector returned fewer pages than the input batch') from error
            if result.boxes is None or result.orig_img.shape != original.shape:
                raise ValueError(f'Invalid original-image detection result: {path}')
            if result.orig_img is not original and not np.array_equal(result.orig_img, original):
                raise ValueError(f'Detector result does not match its source image: {path}')
            yield path, result
        if next(results, None) is not None:
            raise RuntimeError('Detector returned more pages than the input batch')


def classify_pixels(model, pixels, labels, device, batch_size):
    import torch

    predictions = []
    with torch.inference_mode():
        for batch in pixels.split(batch_size):
            if not len(batch):
                continue
            logits = model(batch.to(device=device, dtype=torch.float32))
            if logits.shape != (len(batch), len(labels)) or not torch.isfinite(logits).all():
                raise ValueError('Classifier returned invalid logits')
            scores, indices = logits.softmax(dim=1).topk(min(5, len(labels)), dim=1)
            for row_scores, row_indices in zip(scores.cpu().tolist(), indices.cpu().tolist()):
                top = [dict(class_id=i, unicode=labels[i], character=chr(int(labels[i][2:], 16)),
                            confidence=score) for i, score in zip(row_indices, row_scores)]
                predictions.append({**top[0], 'top5': top})
    return predictions


def load_crops(path, config):
    import torch

    artifact = torch.load(path, map_location='cpu', weights_only=True)
    metadata = artifact['metadata']
    preprocessing = metadata['preprocessing']
    expected = asdict(config)
    for key, value in expected.items():
        actual = preprocessing.get(key)
        if key in {'mean', 'std'} and actual is not None:
            actual = tuple(actual)
        if actual != value:
            raise ValueError(f'Crop preprocessing disagrees with classifier: {path}: {key}')
    pixels = artifact['pixel_values']
    boxes = artifact['boxes_xyxy']
    size = metadata.get('original_size_hw')
    if (metadata.get('normalized') is not True or pixels.dtype != torch.float32
            or boxes.ndim != 2 or boxes.shape[1] != 4
            or pixels.shape != (len(boxes), 3, config.image_size, config.image_size)
            or not torch.isfinite(boxes).all() or not torch.isfinite(pixels).all()
            or not (boxes[:, 2:] > boxes[:, :2]).all()
            or not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(v) is not int or v <= 0 for v in size)
            or artifact['confidences'].shape != (len(boxes),)
            or artifact['detection_classes'].shape != (len(boxes),)):
        raise ValueError(f'Invalid normalized crop artifact: {path}')
    if 'crop_bounds_xyxy' in artifact:
        from end2end.crop.api import original_bounds
        if not torch.equal(artifact['crop_bounds_xyxy'], original_bounds(boxes, size[1], size[0])):
            raise ValueError(f'Crop boundaries disagree with detection boxes: {path}')
    return artifact


def page_record(stem, source, size_hw, boxes, confidences, detection_classes, predictions=None):
    count = len(boxes)
    if len(confidences) != count or len(detection_classes) != count or predictions is not None and len(predictions) != count:
        raise ValueError('Box, confidence, class and classification row counts must match')
    characters = []
    for i, (box, score, category) in enumerate(zip(boxes, confidences, detection_classes)):
        item = dict(character_id=str(i), bbox_xyxy=box, detection_class_id=int(category),
                    detection_confidence=float(score) if math.isfinite(float(score)) else None)
        if predictions is not None:
            item['classification'] = predictions[i]
        characters.append(item)
    return dict(image_id=stem, source_image=str(source), original_size_hw=size_hw,
                bbox_format='xyxy', coordinate_space='original_pixels',
                num_detections=len(characters), reading_order_applied=False, characters=characters)


def write_labels(path, boxes, confidences, categories, width, height):
    with path.open('w', encoding='utf-8') as handle:
        for (x1, y1, x2, y2), score, category in zip(boxes, confidences, categories):
            values = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                      (x2 - x1) / width, (y2 - y1) / height, score)
            handle.write(f'{int(category)} ' + ' '.join(f'{v:.17g}' for v in values) + '\n')


def save_preview(output, stem, boxes=None, bgr_image=None, pixels=None, predictions=None, config=None):
    import cv2
    import numpy as np
    import torch
    from end2end.image_io import write_preview

    directory = output / 'previews'
    directory.mkdir(exist_ok=True)
    if bgr_image is not None:
        image = bgr_image.copy()
        for index, box in enumerate(boxes):
            x1, y1 = math.floor(box[0]), math.floor(box[1])
            x2, y2 = math.ceil(box[2]), math.ceil(box[3])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 1)
            cv2.putText(image, str(index), (x1, y1 + 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (255, 0, 0), 1, cv2.LINE_AA)
        write_preview(directory / f'{stem}_boxes.jpg', image)
    if pixels is not None and len(pixels):
        # Visualization only: invert normalization once, retaining row IDs.
        values = pixels[:64].detach().cpu()
        mean = torch.tensor(config.mean).reshape(1, 3, 1, 1)
        std = torch.tensor(config.std).reshape(1, 3, 1, 1)
        values = ((values * std + mean).clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
        cell_w, cell_h = max(config.image_size, 110), config.image_size + 30
        sheet = np.full((math.ceil(len(values) / 8) * cell_h, 8 * cell_w, 3), 255, dtype=np.uint8)
        for index, array in enumerate(values):
            x, y = (index % 8) * cell_w, (index // 8) * cell_h
            sheet[y:y + config.image_size, x:x + config.image_size] = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
            text = f'{index}: {predictions[index]["unicode"]}'
            cv2.putText(sheet, text, (x, y + config.image_size + 11), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(sheet, f'{predictions[index]["confidence"]:.3f}',
                        (x, y + config.image_size + 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (0, 0, 0), 1, cv2.LINE_AA)
        write_preview(directory / f'{stem}_characters.jpg', sheet)


def main(argv=None):
    args = parse_args(argv)
    all_paths = collect_inputs(args)
    paths = all_paths[:args.max_images] if args.max_images else all_paths
    output = args.output.resolve()
    for name in ('predictions.jsonl', 'reading_order.jsonl', 'summary.json', 'text', 'labels', 'tensors', 'previews'):
        if (output / name).exists():
            raise FileExistsError(f'Predictions already exist; choose another --output: {output / name}')
    for checkpoint in ([args.detector] if args.stage == 'detect' else
                       [args.classifier] if args.stage == 'classify' else [args.detector, args.classifier]):
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Training must finish before loading final weights: {checkpoint}')

    # Use the same checked-out detector implementation as training.
    sys.path.insert(0, str(ROOT.parent))
    sys.path.insert(0, str(ROOT.parent / 'detection'))
    import torch
    from end2end.crop import Cropper
    from end2end.crop.api import resolve_device
    from end2end.crop.common import resolve_preprocessing
    from end2end.ordering.ours import order_page, DEFAULT_PARAMETERS, REFERENCE_PATH

    torch.set_num_threads(args.cpu_threads)
    device = resolve_device(args.device)
    model = labels = config = cropper = detector = None
    if args.stage != 'detect':
        from end2end.classification.inference import load_classifier
        model, _, labels = load_classifier(args.classifier, device)
        config = resolve_preprocessing(SimpleNamespace(checkpoint=args.classifier, image_size=None, stretch=None))
        if args.stage == 'all':
            cropper = Cropper(config, device, roi_batch_size=args.roi_batch_size)
    output.mkdir(parents=True, exist_ok=True)
    if args.stage != 'classify':
        os.environ.setdefault('YOLO_CONFIG_DIR', str(output / '.ultralytics'))
        os.environ.setdefault('MPLCONFIGDIR', str(output / '.matplotlib'))
        from ultralytics import YOLO
        detector = YOLO(str(args.detector))
    total = 0
    import hashlib
    from contextlib import ExitStack
    with TemporaryDirectory(prefix='.predict-', dir=output) as directory:
        destination = Path(directory)
        if args.stage != 'classify':
            (destination / 'labels').mkdir()
        if args.save_crops:
            (destination / 'tensors').mkdir()
        if args.stage != 'detect':
            (destination / 'text').mkdir()
        with ExitStack() as stack:
            stream = stack.enter_context((destination / 'predictions.jsonl').open('w', encoding='utf-8'))
            order_stream = (stack.enter_context((destination / 'reading_order.jsonl').open('w', encoding='utf-8'))
                            if args.stage != 'detect' else None)
            pages = ((path, None) for path in paths) if args.stage == 'classify' else detection_pages(detector, paths, args, device)
            for index, (path, result) in enumerate(pages, 1):
                record = process_page(args, path, result, model, labels, config, cropper, device, destination)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                if order_stream is not None:
                    ordered = order_page(record)
                    order_stream.write(json.dumps(ordered, ensure_ascii=False, allow_nan=False) + '\n')
                    (destination / 'text' / f'{quote(ordered["page_id"], safe="")}.txt').write_text(ordered['text'], encoding='utf-8')
                total += record['num_detections']
                print(f'[{index}/{len(paths)}] {path.stem}: {record["num_detections"]} characters', flush=True)
        summary = dict(stage=args.stage, input_pages=len(all_paths), processed_pages=len(paths),
                       detections=total, smoke_test=len(paths) < len(all_paths), device=str(device),
                       detector=str(args.detector.resolve()), classifier=str(args.classifier.resolve()), imgsz=args.imgsz,
                       conf=args.conf, iou=args.iou, max_det=args.max_det, image_batch_size=args.batch_size,
                       classification_batch_size=args.classification_batch_size,
                       crop_method=cropper.method if cropper else None,
                       preprocessing=asdict(config) if config else None,
                       reading_order_applied=args.stage != 'detect', accuracy_evaluated=False,
                       ordering_parameters=DEFAULT_PARAMETERS if args.stage != 'detect' else None,
                       ordering_reference_sha256=hashlib.sha256(REFERENCE_PATH.read_bytes()).hexdigest(),
                       classification_output='predictions.jsonl',
                       ordering_output='reading_order.jsonl' if args.stage != 'detect' else None)
        (destination / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        for path in destination.iterdir():
            path.replace(output / path.name)
    print(f'Saved {len(paths)} pages / {total} detections to {output}; reading_order={args.stage != "detect"}.', flush=True)


def process_page(args, path, result, model, labels, config, cropper, device, output):
    import torch
    from end2end.crop.api import original_bounds

    if args.stage == 'classify':
        artifact = load_crops(path, config)
        metadata = artifact['metadata']
        predictions = classify_pixels(model, artifact['pixel_values'], labels, device, args.classification_batch_size)
        record = page_record(path.stem, metadata['source_image'], metadata['original_size_hw'],
                             artifact['boxes_xyxy'].tolist(), artifact['confidences'].tolist(),
                             artifact['detection_classes'].tolist(), predictions)
        if args.save_preview:
            save_preview(output, path.stem, pixels=artifact['pixel_values'], predictions=predictions, config=config)
        return record
    boxes = result.boxes.xyxy.detach().cpu()
    confidences = result.boxes.conf.detach().cpu()
    categories = result.boxes.cls.detach().cpu().to(torch.int64)
    height, width = result.orig_img.shape[:2]
    predictions = None
    if args.stage == 'all':
        pixels = cropper.crop_detection(result)
        predictions = classify_pixels(model, pixels, labels, device, args.classification_batch_size)
        if args.save_crops:
            metadata = dict(format_version=2, source_image=str(path), original_size_hw=[height, width],
                            preprocessing=asdict(config), normalized=True, method=cropper.method,
                            precision='fp32', device=str(device))
            torch.save(dict(pixel_values=pixels.cpu(), boxes_xyxy=boxes,
                            crop_bounds_xyxy=original_bounds(boxes, width, height),
                            confidences=confidences, detection_classes=categories, metadata=metadata),
                       output / 'tensors' / f'{path.stem}.pt')
        if args.save_preview:
            save_preview(output, path.stem, boxes.tolist(), result.orig_img, pixels, predictions, config)
    elif args.save_preview:
        save_preview(output, path.stem, boxes.tolist(), result.orig_img)
    record = page_record(path.stem, path, [height, width], boxes.tolist(),
                         confidences.tolist(), categories.tolist(), predictions)
    write_labels(output / 'labels' / f'{path.stem}.txt', boxes.tolist(), confidences.tolist(),
                 categories.tolist(), width, height)
    return record


if __name__ == '__main__':
    main()
