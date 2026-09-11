"""Performance sanity test for the landmark processing pipeline (Part 11).

This is a SANITY THRESHOLD, not a real-world accuracy or performance
guarantee. It only proves that decode -> normalize (the parts of the
pipeline that don't depend on a downloaded MediaPipe model file) stay
within a generous order-of-magnitude bound on ordinary hardware, so a
severe accidental regression (e.g. an O(n^2) bug) would be caught.
It is not a claim about real camera-frame latency, real MediaPipe
inference time, or any production performance target - those require
a real model file and real hardware, which this sandbox does not have
(see docs/PROJECT_MASTER.md's Known Limitations).
"""

import time

import cv2
import numpy as np

from asl_translator.domain.vision.models import DetectedHand, Handedness, Landmark
from asl_translator.domain.vision.normalization import normalize_hand
from asl_translator.infrastructure.vision.frame_codec import decode_frame_to_rgb

# Generous sanity ceiling - two orders of magnitude above what this
# pure-Python/OpenCV work should ever take on ordinary hardware. Not a
# production latency budget.
MAX_MEAN_PROCESSING_MS = 50.0
SAMPLE_COUNT = 100


def _synthetic_jpeg_bytes(width: int = 640, height: int = 480) -> bytes:
    canvas = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", canvas)
    assert ok
    return buffer.tobytes()


def _synthetic_hand() -> DetectedHand:
    landmarks = tuple(Landmark(x=0.01 * i, y=0.02 * i, z=0.001 * i) for i in range(21))
    return DetectedHand(landmarks=landmarks, handedness=Handedness.RIGHT, handedness_confidence=0.9)


def test_decode_and_normalize_stays_within_sanity_threshold() -> None:
    frame_bytes = _synthetic_jpeg_bytes()
    hand = _synthetic_hand()

    durations_ms = []
    for _ in range(SAMPLE_COUNT):
        start = time.perf_counter()
        decode_frame_to_rgb(frame_bytes)
        normalize_hand(hand)
        durations_ms.append((time.perf_counter() - start) * 1000)

    mean_ms = sum(durations_ms) / len(durations_ms)
    assert mean_ms < MAX_MEAN_PROCESSING_MS, (
        f"decode+normalize averaged {mean_ms:.3f}ms over {SAMPLE_COUNT} runs, "
        f"exceeding the {MAX_MEAN_PROCESSING_MS}ms sanity threshold - this does "
        "not mean the pipeline is production-fast, only that it didn't regress "
        "by an order of magnitude"
    )
