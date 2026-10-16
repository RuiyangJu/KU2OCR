import cv2

def read_bgr(path):
    try:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    except cv2.error:
        image = None
    if image is None:
        import numpy as np
        from PIL import Image, ImageOps

        try:
            with Image.open(path) as original:
                rgb = np.asarray(ImageOps.exif_transpose(original).convert('RGB'))
                image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except (OSError, ValueError) as error:
            raise ValueError(f'Cannot decode image: {path}') from error
    return image


def write_preview(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 75]):
        raise OSError(f'Cannot save preview: {path}')
