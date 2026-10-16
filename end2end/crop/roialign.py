import torch
from torchvision.ops import roi_align

from .common import Preprocessing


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

