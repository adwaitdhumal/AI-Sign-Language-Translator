"""Unit tests for infrastructure/vision/frame_codec.py.

These import real cv2/numpy - genuine image encode/decode, not mocked.
"""

import cv2
import numpy as np
import pytest

from asl_translator.application.errors import FrameDecodingError
from asl_translator.infrastructure.vision.frame_codec import decode_frame_to_rgb


def _encode_synthetic_jpeg(width: int = 150, height: int = 100) -> bytes:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :, 0] = 255  # pure blue in OpenCV's BGR order
    ok, buffer = cv2.imencode(".jpg", canvas)
    assert ok
    return buffer.tobytes()


def test_decodes_a_real_encoded_jpeg_to_the_expected_shape() -> None:
    jpeg_bytes = _encode_synthetic_jpeg(width=150, height=100)

    decoded = decode_frame_to_rgb(jpeg_bytes)

    assert decoded.shape == (100, 150, 3)
    assert decoded.dtype == np.uint8


def test_bgr_to_rgb_channel_order_is_correct() -> None:
    jpeg_bytes = _encode_synthetic_jpeg()

    decoded = decode_frame_to_rgb(jpeg_bytes)

    # Encoded pure blue in BGR -> after BGR2RGB conversion, the blue
    # channel (index 2 in RGB order) should be the bright one.
    pixel = decoded[50, 75]
    assert int(pixel[2]) > 200
    assert int(pixel[0]) < 50


def test_empty_bytes_raises_frame_decoding_error() -> None:
    with pytest.raises(FrameDecodingError):
        decode_frame_to_rgb(b"")


def test_garbage_bytes_raise_frame_decoding_error() -> None:
    with pytest.raises(FrameDecodingError):
        decode_frame_to_rgb(b"not an image, just garbage bytes")


def test_truncated_jpeg_raises_frame_decoding_error() -> None:
    jpeg_bytes = _encode_synthetic_jpeg()
    truncated = jpeg_bytes[: len(jpeg_bytes) // 4]

    with pytest.raises(FrameDecodingError):
        decode_frame_to_rgb(truncated)
