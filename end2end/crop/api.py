import numpy as np
from PIL import Image
import torch

from .common import Preprocessing, characters_to_tensor


def resolve_device(device='auto'):
    value = str(device)
    if value == 'auto':
        value = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    elif value.isdigit():
        value = f'cuda:{value}'
    resolved = torch.device(value)
    if resolved.type not in {'cpu', 'cuda'}:
        raise ValueError('device must be auto, cpu, a CUDA index, or cuda:N')
    if resolved.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable; use device="auto" or "cpu"')
        index = resolved.index if resolved.index is not None else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            raise ValueError(f'CUDA device index does not exist: {index}')
        resolved = torch.device('cuda', index)
    return resolved


def original_bounds(boxes, width, height):
    """Floor left/top, ceil right/bottom and clip; preserve order and duplicates."""
    bounds = torch.as_tensor(boxes).detach().to(device='cpu', dtype=torch.float64).clone()
    if bounds.ndim == 1 and bounds.numel() == 0:
        bounds = bounds.reshape(0, 4)
    if bounds.ndim != 2 or bounds.shape[1] != 4 or not torch.isfinite(bounds).all():
        raise ValueError('Expected finite original-image xyxy boxes with shape (N,4)')
    bounds[:, :2] = bounds[:, :2].floor()
    bounds[:, 2:] = bounds[:, 2:].ceil()
    bounds[:, 0::2].clamp_(0, width)
    bounds[:, 1::2].clamp_(0, height)
    if not (bounds[:, 2:] > bounds[:, :2]).all():
        raise ValueError('Empty or inverted bounding box after clipping')
    return bounds.to(torch.int64)


class Cropper:
    """Prepare normalized (N,3,S,S) tensors ready for a classifier.

    auto: CUDA available -> ROIAlign, FP16 output; otherwise OpenCV, CPU FP32.
    Both paths perform /255 and ImageNet normalization in FP32 before casting.
    Input is an original PIL image or RGB uint8 NumPy HWC array. For OpenCV
    BGR arrays, set color_order='BGR', or use crop_detection(result).
    Detector network tensors (e.g. a letterboxed 1280 page) are not accepted.
    """
    def __init__(self, config=None, device='auto', precision='auto',
                 roi_batch_size=256, sampling_ratio=-1, max_canvas_pixels=4_000_000):
        self.config = config if config is not None else Preprocessing()
        self.device = resolve_device(device)
        if precision not in {'auto', 'fp16', 'fp32'}:
            raise ValueError('precision must be auto, fp16, or fp32')
        self.precision = ('fp16' if self.device.type == 'cuda' else 'fp32') if precision == 'auto' else precision
        if self.device.type == 'cpu' and self.precision != 'fp32':
            raise ValueError('CPU requires FP32; choose precision="auto" or "fp32"')
        if type(roi_batch_size) is not int or roi_batch_size < 1:
            raise ValueError('roi_batch_size must be a positive integer')
        if type(max_canvas_pixels) is not int or max_canvas_pixels < 1:
            raise ValueError('max_canvas_pixels must be a positive integer')
        if type(sampling_ratio) is not int or sampling_ratio < -1:
            raise ValueError('sampling_ratio must be -1, 0, or a positive integer')
        self.dtype = torch.float16 if self.precision == 'fp16' else torch.float32
        self.roi_batch_size = roi_batch_size
        self.sampling_ratio = sampling_ratio
        self.max_canvas_pixels = max_canvas_pixels
        self.method = 'roi_align' if self.device.type == 'cuda' else 'opencv'
        if self.method == 'roi_align':
            from .roialign import roi_align_characters
            self._crop = roi_align_characters
        else:
            from .opencv import crop_character_batch
            self._crop = crop_character_batch
        self._mean = torch.tensor(self.config.mean, dtype=torch.float32)
        self._std = torch.tensor(self.config.std, dtype=torch.float32)

    @torch.inference_mode()
    def __call__(self, image, boxes, color_order='RGB'):
        if color_order not in {'RGB', 'BGR'}:
            raise ValueError('color_order must be RGB or BGR')
        if isinstance(image, Image.Image):
            if color_order != 'RGB':
                raise ValueError('PIL input uses RGB, not BGR')
            array = np.asarray(image if image.mode == 'RGB' else image.convert('RGB'))
        else:
            array = image
        if (not isinstance(array, np.ndarray) or array.dtype != np.uint8
                or array.ndim != 3 or array.shape[2] != 3 or min(array.shape[:2]) < 1):
            raise ValueError('Expected an original PIL image or uint8 array (H,W,3)')
        if color_order == 'BGR':
            array = array[:, :, ::-1]
        height, width = array.shape[:2]
        bounds = original_bounds(boxes, width, height)
        config = self.config
        if not len(bounds):
            return torch.empty((0, 3, config.image_size, config.image_size),
                               device=self.device, dtype=self.dtype)
        if self.method == 'roi_align':
            # A writable copy also handles read-only PIL views and negative BGR strides.
            page = torch.from_numpy(np.array(array, copy=True)).permute(2, 0, 1).unsqueeze(0).to(self.device)
            return self._crop(page, bounds, config, precision=self.precision,
                              batch_size=self.roi_batch_size, sampling_ratio=self.sampling_ratio,
                              max_canvas_pixels=self.max_canvas_pixels, normalize=True)
        crops = self._crop(array, bounds.numpy(), config.image_size,
                           config.square_pad, config.padding_fill)
        return characters_to_tensor(crops, config.image_size, self._mean, self._std)

    def crop_detection(self, result):
        """Use an Ultralytics detection Results object (orig_img is OpenCV BGR).

        result.boxes.xyxy is already mapped to original image coordinates.
        Every output row retains the same order as result.boxes; no filtering.
        """
        if result.boxes is None:
            raise ValueError('Expected detection results containing result.boxes')
        return self(result.orig_img, result.boxes.xyxy, color_order='BGR')
