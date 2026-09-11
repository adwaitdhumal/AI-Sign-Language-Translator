"""Use case: extract and normalize hand landmarks from a single frame.

Orchestrates the extractor port and domain normalization. Contains no
MediaPipe/OpenCV imports - only the port abstraction and domain logic.
"""

from __future__ import annotations

from dataclasses import dataclass

from asl_translator.application.ports.vision import HandLandmarkExtractorPort
from asl_translator.domain.vision.errors import (
    DegenerateHandGeometryError,
    InvalidFrameError,
    InvalidLandmarkDataError,
)
from asl_translator.domain.vision.models import HandDetectionResult, NormalizedHand
from asl_translator.domain.vision.normalization import normalize_hand


@dataclass(frozen=True, slots=True)
class HandLandmarkExtractionResult:
    """The full outcome of the use case: raw detection plus normalized hands.

    `normalized_hands` may be shorter than `detection.hands` if a
    particular hand's geometry was degenerate (see
    DegenerateHandGeometryError) - such hands are dropped from the
    normalized output but do not fail the whole use case, since the
    raw detection for the frame is still meaningful (e.g. for the
    Stage 2 benchmark, which only needs detection latency and hand
    count, not normalized features).
    """

    detection: HandDetectionResult
    normalized_hands: tuple[NormalizedHand, ...]
    skipped_degenerate_hand_count: int


class ExtractHandLandmarksUseCase:
    """Detects hands in a frame and normalizes each detected hand."""

    def __init__(self, extractor: HandLandmarkExtractorPort) -> None:
        self._extractor = extractor

    def execute(self, frame_bytes: bytes) -> HandLandmarkExtractionResult:
        if not frame_bytes:
            raise InvalidFrameError("frame payload is empty")

        detection = self._extractor.extract(frame_bytes)

        normalized_hands = []
        skipped = 0
        for hand in detection.hands:
            try:
                normalized_hands.append(normalize_hand(hand))
            except (InvalidLandmarkDataError, DegenerateHandGeometryError):
                # Degenerate/invalid hands are dropped, not propagated,
                # so one bad hand in a two-hand frame doesn't fail
                # useful detection data.
                skipped += 1

        return HandLandmarkExtractionResult(
            detection=detection,
            normalized_hands=tuple(normalized_hands),
            skipped_degenerate_hand_count=skipped,
        )
