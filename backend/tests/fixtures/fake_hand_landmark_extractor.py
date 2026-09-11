"""Test double for HandLandmarkExtractorPort - no MediaPipe dependency.

Lets application-layer tests (extract_hand_landmarks use case) run
without a real model file or the mediapipe package, per the port's
contract: callers only depend on the Protocol, not the concrete
adapter.
"""

from __future__ import annotations

from asl_translator.application.errors import FrameDecodingError, HandDetectionFailedError
from asl_translator.domain.vision.models import HandDetectionResult


class FakeHandLandmarkExtractor:
    """Returns a pre-configured result or raises a pre-configured error."""

    def __init__(
        self,
        result: HandDetectionResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self._result = result
        self._error = error
        self.received_frames: list[bytes] = []

    def extract(self, frame_bytes: bytes) -> HandDetectionResult:
        self.received_frames.append(frame_bytes)
        if self._error is not None:
            raise self._error
        if self._result is None:
            raise AssertionError("FakeHandLandmarkExtractor was not configured with a result")
        return self._result


__all__ = ["FakeHandLandmarkExtractor", "FrameDecodingError", "HandDetectionFailedError"]
