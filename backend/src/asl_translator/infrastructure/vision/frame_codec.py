"""Encoded-image frame decoding using OpenCV.

The only module besides mediapipe_hand_landmarker.py allowed to import
OpenCV directly - isolated here so the decoding step is independently
testable and reusable (e.g. by a future non-MediaPipe adapter) without
duplicating decode logic.
"""

from __future__ import annotations

import cv2
import numpy as np

from asl_translator.application.errors import FrameDecodingError


def decode_frame_to_rgb(frame_bytes: bytes) -> np.ndarray:
    """Decode an encoded image (e.g. JPEG/PNG bytes) into an RGB array.

    OpenCV decodes to BGR internally; this converts to RGB since
    that's what MediaPipe's Tasks Vision API expects.

    Raises:
        FrameDecodingError: `frame_bytes` is empty or not a decodable image.
    """

    if not frame_bytes:
        raise FrameDecodingError("frame payload is empty")

    buffer = np.frombuffer(frame_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    if image_bgr is None:
        raise FrameDecodingError("frame bytes could not be decoded as an image")

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
