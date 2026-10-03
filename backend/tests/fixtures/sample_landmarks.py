"""Shared helpers for building synthetic hand-landmark test data."""

from __future__ import annotations

from asl_translator.domain.vision.models import (
    DetectedHand,
    FrameMetadata,
    HandDetectionResult,
    Handedness,
    Landmark,
    NormalizedHand,
    NormalizedLandmark,
)


def plausible_hand_points(
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0), scale: float = 1.0
) -> list[tuple[float, float, float]]:
    """21 distinct, non-degenerate points loosely shaped like a hand."""
    ox, oy, oz = origin
    base = [(0.0, 0.0, 0.0)] + [(0.02 * i, 0.05 + 0.03 * i, 0.01 * (i % 3)) for i in range(1, 21)]
    return [(ox + x * scale, oy + y * scale, oz + z * scale) for x, y, z in base]


def make_detected_hand(
    handedness: Handedness = Handedness.RIGHT, confidence: float = 0.95
) -> DetectedHand:
    landmarks = tuple(Landmark(x, y, z) for x, y, z in plausible_hand_points())
    return DetectedHand(
        landmarks=landmarks, handedness=handedness, handedness_confidence=confidence
    )


def make_detection_result(hand_count: int = 1) -> HandDetectionResult:
    hands = tuple(
        make_detected_hand(handedness=Handedness.RIGHT if i == 0 else Handedness.LEFT)
        for i in range(hand_count)
    )
    metadata = FrameMetadata(width=640, height=480, timestamp_ms=0)
    return HandDetectionResult(hands=hands, frame_metadata=metadata)


def make_normalized_hand(
    handedness: Handedness = Handedness.RIGHT,
    points: list[tuple[float, float, float]] | None = None,
) -> NormalizedHand:
    """Create a synthetic NormalizedHand for testing (labeled as synthetic test fixture)."""
    if points is None:
        from asl_translator.domain.vision.normalization import normalize_hand

        detected = make_detected_hand(handedness=handedness)
        return normalize_hand(detected)

    landmarks = tuple(NormalizedLandmark(x, y, z) for x, y, z in points)
    return NormalizedHand(landmarks=landmarks, handedness=handedness)


def make_canonical_right_hand_landmarks() -> tuple[Landmark, ...]:
    """Helper returning 21 synthetic right hand Landmark instances."""
    return make_detected_hand(handedness=Handedness.RIGHT).landmarks
