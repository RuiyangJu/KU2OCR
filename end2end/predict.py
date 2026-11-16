import argparse
from dataclasses import asdict, replace
import json
import math
from itertools import groupby
import os
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from urllib.parse import quote


ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def parse_detection_imgsz(value):
    if value == 'auto':
        return value
    try:
        size = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("imgsz must be 'auto' or a positive integer") from error
    if size <= 0:
        raise argparse.ArgumentTypeError("imgsz must be 'auto' or a positive integer")
    return size


def aligned_detection_shape(shape_hw, stride):
    return tuple((size + stride - 1) // stride * stride for size in shape_hw)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--stage', choices=('all', 'detect', 'classify'), default='all')
    parser.add_argument('--source', type=Path, default=ROOT / 'dataset/img')
    parser.add_argument('--detector', type=Path, default=ROOT / 'detection/yolo11l_final_177epochs/final_model.pt')
    parser.add_argument('--classifier', type=Path, default=ROOT / 'classification/resnet18_kd_final_97epochs/final_model.pth')
    parser.add_argument('--crops-dir', type=Path, help='Required for classify: tensors/ from crop/run.py')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='auto', help='auto, cpu, 0, or cuda:0')
    parser.add_argument('--imgsz', type=parse_detection_imgsz, default=1280,
                        help='Detector size (default: 1280), or auto for near-original H/W '
                             'rounded up to model stride; auto batches consecutive matching shapes')
    parser.add_argument('--detection-conf', dest='conf', type=float, default=0.1,
                        help='Detector confidence threshold; default: 0.1; applies to all/detect stages')
    parser.add_argument('--classification-conf', type=float, default=0.5,
                        help='Keep classification confidence >= this value; default: 0.5, '
                             '0 disables filtering; applies to all/classify stages')
    parser.add_argument('--iou', type=float, default=0.6, help='Detector NMS IoU threshold; default: 0.6; applies to all/detect stages')
    parser.add_argument('--max-det', type=int, default=3000)
    parser.add_argument('--batch-size', '--batch_size', '--batch', type=int, default=1,
                        help='Images per detector call; folders are processed in bounded batches')
    parser.add_argument('--recursive', action='store_true', help='Include subfolders; image stems must remain unique')
    parser.add_argument('--classification-imgsz', type=int,
                        help='Override character crop size; default: classifier checkpoint size. '
                             'For classify, saved crops must already have this size')
    parser.add_argument('--classification-batch-size', type=int, default=512)
    parser.add_argument('--roi-batch-size', type=int, default=256)
    parser.add_argument('--cpu-threads', type=int, default=1)
    parser.add_argument('--max-images', type=int, help='Limit pages for a smoke test')
    parser.add_argument('--save-crops', action='store_true', help='all: also save normalized FP32 tensors')
    parser.add_argument('--save-preview', action='store_true', help='Save box overlays and first 64 classified crops per page')
    args = parser.parse_args(argv)
    for key in ('max_det', 'batch_size', 'classification_imgsz', 'classification_batch_size',
                'roi_batch_size', 'cpu_threads', 'max_images'):
        if getattr(args, key) is not None and getattr(args, key) <= 0:
            parser.error(f'{key} must be positive')
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (args.conf, args.iou, args.classification_conf)):
        parser.error('detection-conf, iou and classification-conf must be finite and in [0,1]')
    if args.stage == 'detect' and args.classification_imgsz is not None:
        parser.error('--classification-imgsz requires --stage all or classify')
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

    stride = int(detector.model.stride.max().item()) if args.imgsz == 'auto' else None
    for start in range(0, len(paths), args.batch_size):
        selected = paths[start:start + args.batch_size]
        # OpenCV supplies oriented BGR directly for both single images and batches.
        originals = [read_bgr(path) for path in selected]

        def target_shape(item):
            return aligned_detection_shape(item[1].shape[:2], stride) if stride else args.imgsz

        # Keep input order and batch only consecutive pages with the same target.
        for imgsz, group in groupby(zip(selected, originals), key=target_shape):
            items = list(group)
            batch_paths = [path for path, _ in items]
            batch_originals = [original for _, original in items]
            if stride:
                for path, original in items:
                    height, width = original.shape[:2]
                    print(f'Auto detector input: {path.name}: {width}x{height} -> '
                          f'{imgsz[1]}x{imgsz[0]} (stride={stride})', flush=True)
            results = iter(detector.predict(source=batch_originals, imgsz=imgsz, conf=args.conf, iou=args.iou,
                                           max_det=args.max_det, device=str(device), batch=len(items), rect=True,
                                           half=False, save=False, save_txt=False, verbose=False, stream=True))
            for path, original in zip(batch_paths, batch_originals):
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
    from end2end.classification.inference import unicode_label_to_text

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
                top = [dict(class_id=i, unicode=labels[i], character=unicode_label_to_text(labels[i]),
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
            hint = (f'; regenerate crops from original images with --stage all '
                    f'--classification-imgsz {config.image_size}' if key == 'image_size' else '')
            raise ValueError(f'Crop preprocessing disagrees with classifier: {path}: '
                             f'{key}: expected {value!r}, got {actual!r}{hint}')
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
    classifier_checkpoint_image_size = None
    detection_stride = None
    if args.stage != 'detect':
        from end2end.classification.inference import load_classifier
        model, _, labels = load_classifier(args.classifier, device)
        config = resolve_preprocessing(SimpleNamespace(checkpoint=args.classifier, image_size=None, stretch=None))
        classifier_checkpoint_image_size = config.image_size
        if args.classification_imgsz is not None:
            config = replace(config, image_size=args.classification_imgsz)
        if config.image_size != classifier_checkpoint_image_size:
            print(f'Classifier input size: {config.image_size}x{config.image_size} '
                  f'(checkpoint: {classifier_checkpoint_image_size}x{classifier_checkpoint_image_size}; '
                  'accuracy at the override size has not been evaluated).', flush=True)
        if args.stage == 'all':
            cropper = Cropper(config, device, roi_batch_size=args.roi_batch_size)
    output.mkdir(parents=True, exist_ok=True)
    if args.stage != 'classify':
        os.environ.setdefault('YOLO_CONFIG_DIR', str(output / '.ultralytics'))
        os.environ.setdefault('MPLCONFIGDIR', str(output / '.matplotlib'))
        from ultralytics import YOLO
        detector = YOLO(str(args.detector))
        detection_stride = int(detector.model.stride.max().item())
    total = total_before_classification_filter = total_invalid_boxes = 0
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
            # Exclude model loading; include input loading, inference, ordering and page output.
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            processing_started = perf_counter()
            pages = ((path, None) for path in paths) if args.stage == 'classify' else detection_pages(detector, paths, args, device)
            for index, (path, result) in enumerate(pages, 1):
                record = process_page(args, path, result, model, labels, config, cropper, device, destination)
                if args.imgsz == 'auto' and args.stage != 'classify':
                    record['detection_input_size_hw'] = list(
                        aligned_detection_shape(result.orig_img.shape[:2], detection_stride))
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                if order_stream is not None:
                    ordered = order_page(record)
                    order_stream.write(json.dumps(ordered, ensure_ascii=False, allow_nan=False) + '\n')
                    (destination / 'text' / f'{quote(ordered["page_id"], safe="")}.txt').write_text(ordered['text'], encoding='utf-8')
                total += record['num_detections']
                before = record.get('num_detections_before_classification_filter', record['num_detections'])
                total_before_classification_filter += before
                invalid = record.get('num_invalid_detection_boxes_removed', 0)
                total_invalid_boxes += invalid
                invalid_note = f', {invalid} invalid detection boxes removed' if invalid else ''
                print(f'[{index}/{len(paths)}] {path.stem}: {record["num_detections"]} characters '
                      f'({before - record["num_detections"]} removed by classification filter{invalid_note})', flush=True)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        processing_time_seconds = perf_counter() - processing_started
        average_page_time_seconds = processing_time_seconds / len(paths)
        # Linux reports peak RSS in KiB for the entire process, including model loading.
        peak_process_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
        summary = dict(stage=args.stage, input_pages=len(all_paths), processed_pages=len(paths),
                       processing_time_seconds=processing_time_seconds,
                       average_page_time_seconds=average_page_time_seconds,
                       peak_process_rss_GiB=peak_process_rss_gib,
                       detections=total, smoke_test=len(paths) < len(all_paths), device=str(device),
                       detector=str(args.detector.resolve()), classifier=str(args.classifier.resolve()), imgsz=args.imgsz,
                       detector_stride=detection_stride,
                       conf=args.conf, iou=args.iou, max_det=args.max_det, image_batch_size=args.batch_size,
                       classification_conf=args.classification_conf if args.stage != 'detect' else None,
                       detections_before_classification_filter=total_before_classification_filter,
                       filtered_by_classification_confidence=total_before_classification_filter - total,
                       invalid_detection_boxes_removed=total_invalid_boxes,
                       detections_before_box_validation=total_before_classification_filter + total_invalid_boxes,
                       classification_batch_size=args.classification_batch_size,
                       classification_image_size_override=args.classification_imgsz,
                       classifier_checkpoint_image_size=classifier_checkpoint_image_size,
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
    print(f'Total processing time: {processing_time_seconds:.3f} s; '
          f'average per page: {average_page_time_seconds:.3f} s.', flush=True)
    print(f'Peak Process RSS: {peak_process_rss_gib:.4f} GiB', flush=True)


def process_page(args, path, result, model, labels, config, cropper, device, output):
    import torch
    from end2end.crop.api import original_bounds

    predictions = pixels = None
    if args.stage == 'classify':
        artifact = load_crops(path, config)
        metadata = artifact['metadata']
        source = metadata['source_image']
        height, width = metadata['original_size_hw']
        boxes = artifact['boxes_xyxy']
        confidences = artifact['confidences']
        categories = artifact['detection_classes']
        pixels = artifact['pixel_values']
    else:
        source = path
        boxes = result.boxes.xyxy.detach().cpu()
        confidences = result.boxes.conf.detach().cpu()
        categories = result.boxes.cls.detach().cpu().to(torch.int64)
        height, width = result.orig_img.shape[:2]
        count_before_box_validation = len(boxes)
        # Boundary clipping can collapse low-confidence detector boxes to zero
        # area. Filter all row-aligned fields before cropping; Cropper stays
        # strict for caller-supplied boxes and saved classification artifacts.
        clipped = boxes.clone()
        clipped[:, 0::2].clamp_(0, width)
        clipped[:, 1::2].clamp_(0, height)
        valid = torch.isfinite(boxes).all(dim=1) & (clipped[:, 2:] > clipped[:, :2]).all(dim=1)
        keep = valid.nonzero(as_tuple=True)[0]
        boxes = boxes.index_select(0, keep)
        confidences = confidences.index_select(0, keep)
        categories = categories.index_select(0, keep)
        invalid_boxes_removed = count_before_box_validation - len(boxes)

    count_before_filter = len(boxes)
    if args.stage != 'detect':
        if args.stage == 'all':
            pixels = cropper(result.orig_img, boxes, color_order='BGR')
        predictions = classify_pixels(model, pixels, labels, device, args.classification_batch_size)
        # Use one index selection for every row-aligned output. Equality is kept.
        indices = [i for i, prediction in enumerate(predictions)
                   if prediction['confidence'] >= args.classification_conf]
        keep = torch.tensor(indices, dtype=torch.int64)
        boxes = boxes.index_select(0, keep)
        confidences = confidences.index_select(0, keep)
        categories = categories.index_select(0, keep)
        pixels = pixels.index_select(0, keep.to(device=pixels.device))
        predictions = [predictions[i] for i in indices]
        if args.save_crops:
            metadata = dict(format_version=2, source_image=str(source), original_size_hw=[height, width],
                            preprocessing=asdict(config), normalized=True, method=cropper.method,
                            precision='fp32', device=str(device), classification_conf=args.classification_conf)
            torch.save(dict(pixel_values=pixels.cpu(), boxes_xyxy=boxes,
                            crop_bounds_xyxy=original_bounds(boxes, width, height),
                            confidences=confidences, detection_classes=categories, metadata=metadata),
                       output / 'tensors' / f'{path.stem}.pt')

    if args.save_preview:
        save_preview(output, path.stem, boxes=boxes.tolist(),
                     bgr_image=result.orig_img if args.stage != 'classify' else None,
                     pixels=pixels, predictions=predictions, config=config)
    record = page_record(path.stem, source, [height, width], boxes.tolist(),
                         confidences.tolist(), categories.tolist(), predictions)
    if predictions is not None:
        record['num_detections_before_classification_filter'] = count_before_filter
        record['num_filtered_by_classification_confidence'] = count_before_filter - len(boxes)
    if args.stage != 'classify':
        record['num_detections_before_box_validation'] = count_before_box_validation
        record['num_invalid_detection_boxes_removed'] = invalid_boxes_removed
        write_labels(output / 'labels' / f'{path.stem}.txt', boxes.tolist(), confidences.tolist(),
                     categories.tolist(), width, height)
    return record


if __name__ == '__main__':
    main()
