"""Utility functions for image processing."""

import io
import numpy as np
from PIL import Image
import cv2


def pil_to_cv2(pil_image):
    """Convert PIL Image to OpenCV format (BGR)."""
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv2_image):
    """Convert OpenCV image (BGR) to PIL Image (RGB)."""
    return Image.fromarray(cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB))


def resize_if_needed(image, max_size=1024):
    """Resize image if larger than max_size while maintaining aspect ratio."""
    if isinstance(image, np.ndarray):
        h, w = image.shape[:2]
    else:
        w, h = image.size

    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)

        if isinstance(image, np.ndarray):
            return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            return image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    return image


def image_to_bytes(image, format="PNG"):
    """Convert PIL Image to bytes."""
    buf = io.BytesIO()
    image.save(buf, format=format)
    buf.seek(0)
    return buf.getvalue()


def bytes_to_image(image_bytes):
    """Convert bytes to PIL Image."""
    return Image.open(io.BytesIO(image_bytes))
