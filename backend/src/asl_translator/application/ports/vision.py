"""Port (interface) for hand-landmark extraction.

Any concrete adapter (MediaPipe today; something else later, if ever
needed) must implement this and must translate its own library-specific
exceptions into the application errors declared in application/errors.py
(ModelLoadError, FrameDecodingError, HandDetectionFailedError) - callers
of this port must never need to know or catch a MediaPipe-specific
exception type.
"""

from __future__ import annotations

from typing import Protocol

from asl_translator.domain.vision.models import HandDetectionResult


class HandLandmarkExtractorPort(Protocol):
    """Detects hands and their landmarks in a single encoded image frame."""

    def extract(self, frame_bytes: bytes) -> HandDetectionResult:
        """Detect hands in one frame.

        Args:
            frame_bytes: A single encoded image (e.g. JPEG/PNG bytes) -
                not a raw pixel buffer. Decoding is the adapter's job.

        Returns:
            A HandDetectionResult. An empty `hands` tuple means no hand
            was detected - this is a valid result, not an error.

        Raises:
            FrameDecodingError: `frame_bytes` could not be decoded.
            HandDetectionFailedError: decoding succeeded but detection
                itself failed.
        """
        ...
