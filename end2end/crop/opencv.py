import operator

import cv2
import numpy as np


def prepare_character(patch, image_size=64, square_pad=True, padding_fill=255):
    """White square padding followed by OpenCV INTER_LINEAR resize, on CPU."""
    if (not isinstance(patch, np.ndarray) or patch.dtype != np.uint8
            or patch.ndim != 3 or patch.shape[2] != 3 or min(patch.shape[:2]) < 1):
        raise ValueError('Expected a nonempty RGB uint8 array with shape (H,W,3)')
    image_size = operator.index(image_size)
    if image_size < 1:
        raise ValueError('image_size must be positive')
    height, width = patch.shape[:2]
    if square_pad and width != height:
        side = max(width, height)
        left, top = (side - width) // 2, (side - height) // 2
        patch = cv2.copyMakeBorder(
            patch, top, side - height - top, left, side - width - left,
            borderType=cv2.BORDER_CONSTANT, value=(padding_fill, padding_fill, padding_fill))
    return cv2.resize(patch, (image_size, image_size), interpolation=cv2.INTER_LINEAR)


def crop_characters(image, boxes, image_size=64, square_pad=True, padding_fill=255):
    """Crop integer, exclusive xyxy boxes in order; clip to the original page.

    Each crop is sliced with NumPy, then padded/resized with OpenCV. Invalid
    boxes raise rather than silently dropping a character and shifting GT labels.
    """
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1):
        raise ValueError('Expected a nonempty RGB uint8 page with shape (H,W,3)')
    return list(crop_character_batch(image, boxes, image_size, square_pad, padding_fill))


def crop_character_batch(image, boxes, image_size=64, square_pad=True, padding_fill=255):
    """CPU NumPy slicing/OpenCV resize into a preallocated RGB uint8 NHWC batch.

    Preserve input box order, clipping, white padding and INTER_LINEAR pixels.
    The returned batch can be normalized without a second stack allocation.
    """
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1):
        raise ValueError('Expected a nonempty RGB uint8 page with shape (H,W,3)')
    image_size = operator.index(image_size)
    if image_size < 1:
        raise ValueError('image_size must be positive')
    boxes = list(boxes)
    height, width = image.shape[:2]
    crops = np.empty((len(boxes), image_size, image_size, 3), dtype=np.uint8)
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = (operator.index(value) for value in box)
        x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
        y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f'Empty or inverted bounding box after clipping: {box}')
        patch = image[y1:y2, x1:x2]
        h, w = patch.shape[:2]
        if square_pad and w != h:
            side = max(w, h)
            left, top = (side - w) // 2, (side - h) // 2
            patch = cv2.copyMakeBorder(
                patch, top, side - h - top, left, side - w - left,
                borderType=cv2.BORDER_CONSTANT, value=(padding_fill, padding_fill, padding_fill))
        cv2.resize(patch, (image_size, image_size), dst=crops[index],
                   interpolation=cv2.INTER_LINEAR)
    return crops
