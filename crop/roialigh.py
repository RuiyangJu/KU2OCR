import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.ops import roi_align

try:
    from .pil import find_image_by_stem, parse_yolo_line, yolo_xywh_to_xyxy
except ImportError:
    from pil import find_image_by_stem, parse_yolo_line, yolo_xywh_to_xyxy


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
            if 'model' not in training_config:
                raise ValueError('Expected a CE/KD training config.json, not a METOM processor/model config')
            checkpoint = {'args': training_config}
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


def _canvas_batches(bounds, square_pad, batch_size, max_canvas_pixels):
    """Bound temporary canvas size; a single large box can exceed the target."""
    start, max_h, max_w = 0, 0, 0
    for index, (x1, y1, x2, y2) in enumerate(bounds):
        w, h = x2 - x1, y2 - y1
        if square_pad:
            w = h = max(w, h)
        next_h, next_w = max(max_h, h), max(max_w, w)
        if index > start and (index - start >= batch_size
                             or (index - start + 1) * next_h * next_w > max_canvas_pixels):
            yield start, index, max_h, max_w
            start, max_h, max_w = index, h, w
        else:
            max_h, max_w = next_h, next_w
    if len(bounds) > start:
        yield start, len(bounds), max_h, max_w


def _isolated_canvases(image, boxes, canvas_h, canvas_w, square_pad, fill):
    """Gather integer crops and white-pad on device, excluding all neighbors.

    Extend each crop's outermost padded pixel to the batch canvas boundary.
    This keeps ROIAlign edge sampling independent of other crops' sizes.
    """
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    if square_pad:
        sides = torch.maximum(widths, heights)
        left, top = (sides - widths) // 2, (sides - heights) // 2
        padded_w = padded_h = sides
    else:
        left = top = torch.zeros_like(widths)
        padded_w, padded_h = widths, heights
    gx = torch.arange(canvas_w, device=image.device)[None, :]
    gy = torch.arange(canvas_h, device=image.device)[None, :]
    xs = torch.minimum(gx, padded_w[:, None] - 1) - left[:, None]
    ys = torch.minimum(gy, padded_h[:, None] - 1) - top[:, None]
    valid = ((ys[:, :, None] >= 0) & (ys[:, :, None] < heights[:, None, None])
             & (xs[:, None, :] >= 0) & (xs[:, None, :] < widths[:, None, None]))
    # Clamp within each box even for masked positions, so indexing is always safe.
    px = boxes[:, 0, None] + xs.clamp_min(0).minimum(widths[:, None] - 1)
    py = boxes[:, 1, None] + ys.clamp_min(0).minimum(heights[:, None] - 1)
    pixels = image[0, :, py[:, :, None], px[:, None, :]].permute(1, 0, 2, 3)
    canvases = torch.where(valid[:, None], pixels, fill).contiguous()
    count = len(boxes)
    rois = torch.zeros((count, 5), device=image.device, dtype=torch.float32)
    rois[:, 0] = torch.arange(count, device=image.device)
    rois[:, 3] = padded_w
    rois[:, 4] = padded_h
    return canvases, rois


@torch.inference_mode()
def roi_align_characters(image, boxes, config=None, precision='fp16', batch_size=256,
                         sampling_ratio=-1, max_canvas_pixels=4_000_000, normalize=True):
    """Return normalized (N,3,S,S) on image.device in FP16 or FP32.

    image: uint8 RGB (1,3,H,W) in [0,255], or float32 RGB in [0,1], on
        the chosen device. uint8 avoids uploading/expanding a full FP32 page;
        only gathered crop canvases are converted to FP32 before ROIAlign.
    ROIs are grouped by size internally and restored to the original box order.
    boxes: (N,4) xyxy in ORIGINAL image pixels, on CPU or GPU. Bounds use the
        existing pil.py contract: floor left/top, ceil right/bottom, clip to page.
    FP32 sampling/normalization preserves large-page coordinate precision before
    final dtype conversion, matching the classifier's preprocessing/cast order.
    CPU is supported explicitly with precision='fp32' for checks and debugging.
    normalize=False returns RGB [0,1], allowing separate crop/normalization timing.
    """
    config = config or Preprocessing()
    if precision not in {'fp16', 'fp32'}:
        raise ValueError('precision must be fp16 or fp32')
    if image.device.type not in {'cpu', 'cuda'}:
        raise ValueError('Expected a CPU or CUDA image')
    if image.device.type == 'cpu' and precision != 'fp32':
        raise ValueError('CPU requires precision=fp32')
    if (image.ndim != 4 or image.shape[:2] != (1, 3)
            or min(image.shape[2:]) < 1 or image.dtype not in {torch.uint8, torch.float32}):
        raise ValueError('Expected RGB (1,3,H,W): uint8 [0,255] or float32 [0,1]')
    if batch_size < 1 or max_canvas_pixels < 1:
        raise ValueError('batch_size and max_canvas_pixels must be positive')
    if not isinstance(sampling_ratio, int) or sampling_ratio < -1:
        raise ValueError('sampling_ratio must be -1, 0 (adaptive), or a positive integer')
    bounds = torch.as_tensor(boxes).detach().to(device='cpu', dtype=torch.float64).clone()
    if bounds.ndim != 2 or bounds.shape[1] != 4 or not torch.isfinite(bounds).all():
        raise ValueError('Expected finite boxes with shape (N,4)')
    height, width = image.shape[2:]
    bounds[:, :2] = bounds[:, :2].floor()
    bounds[:, 2:] = bounds[:, 2:].ceil()
    bounds[:, 0::2].clamp_(0, width)
    bounds[:, 1::2].clamp_(0, height)
    if not (bounds[:, 2:] > bounds[:, :2]).all():
        raise ValueError('Empty or inverted bounding box after clipping')
    bounds = bounds.to(torch.int64)
    output_dtype = torch.float16 if precision == 'fp16' else torch.float32
    result = torch.empty((len(bounds), 3, config.image_size, config.image_size),
                         device=image.device, dtype=output_dtype)
    # Similar sizes share smaller canvases; index_copy restores GT label order.
    order = torch.argsort((bounds[:, 2:] - bounds[:, :2]).amax(dim=1), stable=True)
    bounds = bounds[order]
    output_indices = order.to(image.device)
    gpu_bounds = bounds.to(image.device)
    # Preserve support for noninteger padding fills supplied through the API.
    if image.dtype == torch.uint8 and config.padding_fill != int(config.padding_fill):
        image = image.float().div_(255.)
    uint8_page = image.dtype == torch.uint8
    fill = int(config.padding_fill) if uint8_page else config.padding_fill / 255.
    if normalize:
        mean = torch.tensor(config.mean, device=image.device, dtype=torch.float32)[None, :, None, None]
        std = torch.tensor(config.std, device=image.device, dtype=torch.float32)[None, :, None, None]
    # Disable outer autocast too: no FP16 page coordinates or normalization.
    with torch.autocast(device_type=image.device.type, enabled=False):
        for start, end, h, w in _canvas_batches(bounds.tolist(), config.square_pad,
                                               batch_size, max_canvas_pixels):
            canvas, rois = _isolated_canvases(image, gpu_bounds[start:end], h, w,
                                             config.square_pad, fill)
            if uint8_page:
                canvas = canvas.float().div_(255.)
            crops = roi_align(canvas, rois, (config.image_size, config.image_size),
                              spatial_scale=1., sampling_ratio=sampling_ratio, aligned=True)
            if normalize:
                crops = (crops - mean) / std
            result.index_copy_(0, output_indices[start:end], crops.to(output_dtype))
    return result


def resolve_device(value, precision):
    value = f'cuda:{value}' if value.isdigit() else value
    device = torch.device(value)
    if device.type not in {'cpu', 'cuda'}:
        raise ValueError('--device must be a CUDA index, cuda:N, cuda, or cpu')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; activate DKDS or use --device cpu --precision fp32')
        torch.cuda.set_device(device)
    elif precision != 'fp32':
        raise ValueError('--device cpu requires --precision fp32')
    return device


def read_detections(path, width, height, conf_thres, topk):
    detections, invalid = [], 0
    with path.open(encoding='utf-8-sig') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            parsed = parse_yolo_line(line)
            if parsed is None:
                print(f'[WARN] Invalid detection: {path}:{line_number}')
                invalid += 1
                continue
            cls, xc, yc, w, h, conf = parsed
            if conf_thres is not None and conf is not None and conf < conf_thres:
                continue
            box = yolo_xywh_to_xyxy(xc, yc, w, h, width, height)
            if box[2] <= box[0] or box[3] <= box[1]:
                invalid += 1
                continue
            detections.append((cls, conf, *box))
    detections.sort(key=lambda d: -(d[1] if d[1] is not None else 0.))
    return detections if topk is None else detections[:topk], invalid


def save_page(root, stem, pixels, detections, config, metadata, save_format):
    # File artifacts live on CPU for portable loading; the in-memory API stays on GPU.
    cpu = pixels.cpu()
    if save_format in {'pt', 'both'}:
        folder = root / 'tensors'
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'{stem}.pt'
        torch.save({'pixel_values': cpu,
                    'boxes_xyxy': torch.tensor([d[2:] for d in detections], dtype=torch.int64).reshape(-1, 4),
                    'detection_classes': torch.tensor([d[0] for d in detections], dtype=torch.int64),
                    'confidences': torch.tensor([float('nan') if d[1] is None else d[1] for d in detections]),
                    'metadata': metadata}, path)
    if save_format in {'png', 'both'} and len(detections):
        folder = root / 'crops' / stem
        folder.mkdir(parents=True, exist_ok=True)
        mean = cpu.new_tensor(config.mean, dtype=torch.float32)[None, :, None, None]
        std = cpu.new_tensor(config.std, dtype=torch.float32)[None, :, None, None]
        arrays = ((cpu.float() * std + mean).clamp(0, 1) * 255).round().byte()
        arrays = arrays.permute(0, 2, 3, 1).numpy()
        for array, (_, _, x1, y1, x2, y2) in zip(arrays, detections):
            name = f'{stem}_X{x1}_Y{y1}_W{x2-x1}_H{y2-y1}'
            path = folder / f'{name}.png'
            suffix = 1
            while path.exists():
                path = folder / f'{name}_{suffix:04d}.png'
                suffix += 1
            Image.fromarray(array).save(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--image_dir', required=True, type=Path)
    parser.add_argument('--labels_dir', required=True, type=Path)
    parser.add_argument('--save_root', required=True, type=Path,
                        help='Output root; existing per-page .pt files are replaced')
    parser.add_argument('--checkpoint', type=Path,
                        help='Optional CE/KD .pt/.pth checkpoint or training config.json; validates preprocessing')
    parser.add_argument('--device', default='cuda:0', help='CUDA index/cuda:N, or cpu for FP32 checks')
    parser.add_argument('--precision', choices=['fp16', 'fp32'], default='fp16',
                        help='Output tensor dtype; matches classification/latency.py default fp16')
    parser.add_argument('--image_size', '--imgsz', type=int, default=None,
                        help='Default 64, or checkpoint image_size')
    parser.add_argument('--stretch', action='store_true', default=None,
                        help='Disable white square padding; default from checkpoint, otherwise square pad')
    parser.add_argument('--batch_size', '--batch-size', type=int, default=256,
                        help='Maximum ROIs per GPU crop batch, independent of classifier forward batch size')
    parser.add_argument('--sampling_ratio', type=int, default=-1,
                        help='ROIAlign samples per bin axis; -1 adaptive (default), positive=fixed')
    parser.add_argument('--max_canvas_pixels', type=int, default=4_000_000,
                        help='Temporary canvas pixel target per batch; one large ROI may exceed this')
    parser.add_argument('--conf_thres', type=float)
    parser.add_argument('--topk', type=int)
    parser.add_argument('--save_format', choices=['pt', 'png', 'both'], default='pt')
    args = parser.parse_args()
    for key in ['image_size', 'batch_size', 'max_canvas_pixels', 'topk']:
        if getattr(args, key) is not None and getattr(args, key) < 1:
            parser.error(f'--{key} must be positive')
    if args.sampling_ratio < -1:
        parser.error('--sampling_ratio must be >= -1')
    if args.conf_thres is not None and not 0 <= args.conf_thres <= 1:
        parser.error('--conf_thres must be in [0,1]')
    return args


def main(args):
    for path in [args.image_dir, args.labels_dir]:
        if not path.is_dir():
            raise NotADirectoryError(path)
    labels = sorted(args.labels_dir.glob('*.txt'))
    if not labels:
        raise RuntimeError(f'No .txt labels in {args.labels_dir}')
    config = resolve_preprocessing(args)
    device = resolve_device(args.device, args.precision)
    print(f'ROIAlign: device={device}, output={args.precision}, sampling=fp32, '
          f'RGB {config.image_size}x{config.image_size}, square_pad={config.square_pad}, '
          f'aligned=True, sampling_ratio={args.sampling_ratio}', flush=True)
    print('ROIAlign differs from PIL resize; validate classification accuracy before replacing PIL crops.')
    totals = dict(processed=0, missing_images=0, unreadable_images=0, invalid_boxes=0, total_crops=0)
    for path in labels:
        source = find_image_by_stem(str(args.image_dir), path.stem)
        if source is None:
            print(f'[WARN] Image not found for {path.stem}')
            totals['missing_images'] += 1
            continue
        try:
            with Image.open(source) as original:
                image = ImageOps.exif_transpose(original).convert('RGB')
        except OSError as error:
            print(f'[WARN] Cannot read {source}: {error}')
            totals['unreadable_images'] += 1
            continue
        width, height = image.size
        detections, invalid = read_detections(path, width, height, args.conf_thres, args.topk)
        totals['invalid_boxes'] += invalid
        boxes = torch.tensor([d[2:] for d in detections], dtype=torch.float32).reshape(-1, 4)
        page = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0)
        image.close()
        page = page.to(device=device)
        pixels = roi_align_characters(page, boxes, config, args.precision, args.batch_size,
                                      args.sampling_ratio, args.max_canvas_pixels)
        metadata = {'format_version': 2, 'page_dtype': 'uint8',
                    'roi_grouping': 'stable_max_side_then_restore_input_order', 'source_image': str(source), 'original_size_hw': [height, width],
                    'preprocessing': asdict(config), 'normalized': True, 'precision': args.precision,
                    'operator': 'torchvision.ops.roi_align', 'sampling_precision': 'fp32',
                    'aligned': True, 'spatial_scale': 1., 'sampling_ratio': args.sampling_ratio,
                    'checkpoint': str(args.checkpoint) if args.checkpoint else None,
                    'torch_version': str(torch.__version__)}
        save_page(args.save_root, path.stem, pixels, detections, config, metadata, args.save_format)
        totals['processed'] += 1
        totals['total_crops'] += len(detections)
        print(f'Saved {len(detections)} crops for {path.stem}: {tuple(pixels.shape)}, {pixels.dtype}', flush=True)
        del page, pixels
    print('Finished! ' + ', '.join(f'{k}={v}' for k, v in totals.items()))


if __name__ == '__main__':
    main(parse_args())
