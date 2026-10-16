import argparse
from dataclasses import asdict
from pathlib import Path
import sys

from PIL import Image, ImageOps
import torch

if __package__ in {None, ''}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from end2end.crop import Cropper
    from end2end.crop.api import original_bounds
    from end2end.crop.common import (find_image_by_stem, parse_yolo_line,
                                     resolve_preprocessing, yolo_xywh_to_xyxy)
else:
    from . import Cropper
    from .api import original_bounds
    from .common import (find_image_by_stem, parse_yolo_line,
                         resolve_preprocessing, yolo_xywh_to_xyxy)


def read_detections(path, width, height, conf_thres, topk):
    detections = []
    with path.open(encoding='utf-8-sig') as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            parsed = parse_yolo_line(line)
            if parsed is None:
                raise ValueError(f'Invalid YOLO detection: {path}:{number}')
            cls, xc, yc, w, h, conf = parsed
            if conf_thres is not None and conf is not None and conf < conf_thres:
                continue
            bounds = yolo_xywh_to_xyxy(xc, yc, w, h, width, height, round_coordinates=False)
            if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
                raise ValueError(f'Empty box after clipping: {path}:{number}')
            detections.append((cls, conf, *bounds))
    # Keep file/instance order unless the caller explicitly requests top-k.
    if topk is not None:
        detections.sort(key=lambda row: -(row[1] if row[1] is not None else 0.))
    return detections if topk is None else detections[:topk]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--image_dir', '--image-dir', type=Path, required=True)
    parser.add_argument('--labels_dir', '--labels-dir', type=Path, required=True,
                        help='YOLO cls xc yc w h [confidence], normalized to ORIGINAL image dimensions')
    parser.add_argument('--save_root', '--save-root', type=Path, required=True)
    parser.add_argument('--device', default='auto', help='auto: CUDA -> ROIAlign, CPU -> OpenCV; or cpu/cuda:N/N')
    parser.add_argument('--precision', choices=('auto', 'fp32'), default='fp32',
                        help='FP32 on CUDA and CPU; auto also resolves to FP32')
    parser.add_argument('--checkpoint', type=Path, help='Optional classifier checkpoint or training config.json; validate preprocessing')
    parser.add_argument('--image_size', '--image-size', type=int, default=None)
    parser.add_argument('--stretch', action='store_true', default=None)
    parser.add_argument('--roi-batch-size', '--batch_size', type=int, default=256)
    parser.add_argument('--sampling-ratio', '--sampling_ratio', type=int, default=-1)
    parser.add_argument('--max-canvas-pixels', '--max_canvas_pixels', type=int, default=4_000_000)
    parser.add_argument('--conf-thres', '--conf_thres', type=float)
    parser.add_argument('--topk', type=int)
    args = parser.parse_args(argv)
    for name in ('image_size', 'roi_batch_size', 'max_canvas_pixels', 'topk'):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f'{name} must be positive')
    if args.sampling_ratio < -1:
        parser.error('sampling_ratio must be >= -1')
    if args.conf_thres is not None and not 0 <= args.conf_thres <= 1:
        parser.error('conf_thres must be in [0,1]')
    return args


def main(argv=None):
    args = parse_args(argv)
    for path in (args.image_dir, args.labels_dir):
        if not path.is_dir():
            raise NotADirectoryError(path)
    labels = sorted(args.labels_dir.glob('*.txt'))
    if not labels:
        raise RuntimeError(f'No YOLO label files: {args.labels_dir}')
    config = resolve_preprocessing(args)
    cropper = Cropper(config, args.device, args.precision, args.roi_batch_size,
                      args.sampling_ratio, args.max_canvas_pixels)
    output = args.save_root / 'tensors'
    output.mkdir(parents=True, exist_ok=True)
    print(f'method={cropper.method}, device={cropper.device}, precision={cropper.precision}; '
          f'RGB {config.image_size}x{config.image_size}, square_pad={config.square_pad}', flush=True)
    for label in labels:
        source = find_image_by_stem(str(args.image_dir), label.stem)
        if source is None:
            raise FileNotFoundError(f'Original document not found: {label.stem}')
        with Image.open(source) as original:
            image = ImageOps.exif_transpose(original).convert('RGB')
        try:
            width, height = image.size
            detections = read_detections(label, width, height, args.conf_thres, args.topk)
            boxes = torch.tensor([row[2:] for row in detections], dtype=torch.float32).reshape(-1, 4)
            pixels = cropper(image, boxes)
        finally:
            image.close()
        metadata = dict(format_version=2, source_image=str(Path(source).resolve()), original_size_hw=[height, width],
                        preprocessing=asdict(config), normalized=True, method=cropper.method,
                        device=str(cropper.device), precision=cropper.precision,
                        roi_batch_size=cropper.roi_batch_size, sampling_ratio=cropper.sampling_ratio,
                        max_canvas_pixels=cropper.max_canvas_pixels,
                        aligned=True, spatial_scale=1., sampling_precision='fp32',
                        checkpoint=str(args.checkpoint) if args.checkpoint else None)
        path = output / f'{label.stem}.pt'
        torch.save(dict(pixel_values=pixels.cpu(), boxes_xyxy=boxes,
                        crop_bounds_xyxy=original_bounds(boxes, width, height),
                        detection_classes=torch.tensor([row[0] for row in detections], dtype=torch.int64),
                        confidences=torch.tensor([float('nan') if row[1] is None else row[1] for row in detections]),
                        metadata=metadata), path)
        print(f'{label.stem}: {len(boxes)} characters -> {path}', flush=True)
        del pixels


if __name__ == '__main__':
    main()
