"""
JPEG/PNG decode helpers (OpenCV only — no TensorFlow).

Used by the API before loading the heavy inference stack.
"""

from __future__ import annotations

import cv2
import numpy as np


def decode_upload_bytes(data: bytes) -> np.ndarray | None:
    """Decode raw bytes (JPEG/PNG) to BGR ndarray; returns None if decode fails."""
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img
