"""Unit tests for domain/vision/normalization.py."""

import math

import pytest

from asl_translator.domain.vision.errors import (
    DegenerateHandGeometryError,
    InvalidLandmarkDataError,
)
from asl_translator.domain.vision.models import DetectedHand, Handedness, Landmark
from asl_translator.domain.vision.normalization import normalize_hand


def _hand_from_points(points: list[tuple[float, float, float]]) -> DetectedHand:
    landmarks = tuple(Landmark(x=x, y=y, z=z) for x, y, z in points)
    return DetectedHand(landmarks=landmarks, handedness=Handedness.RIGHT, handedness_confidence=0.9)


def _plausible_hand_points(
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0), scale: float = 1.0
) -> list[tuple[float, float, float]]:
    """21 distinct, non-collinear points loosely shaped like a hand.

    Exact anatomical accuracy doesn't matter for these tests - only
    that points are distinct and landmark 9 (scale reference) is not
    coincident with landmark 0 (wrist).
    """

    ox, oy, oz = origin
    base = [(0.0, 0.0, 0.0)] + [(0.02 * i, 0.05 + 0.03 * i, 0.01 * (i % 3)) for i in range(1, 21)]
    return [(ox + x * scale, oy + y * scale, oz + z * scale) for x, y, z in base]


def test_normal_hand_wrist_maps_to_origin() -> None:
    hand = _hand_from_points(_plausible_hand_points())
    normalized = normalize_hand(hand)
    wrist = normalized.landmarks[0]
    assert wrist.x == pytest.approx(0.0, abs=1e-9)
    assert wrist.y == pytest.approx(0.0, abs=1e-9)
    assert wrist.z == pytest.approx(0.0, abs=1e-9)


def test_normal_hand_scale_reference_has_unit_distance_from_origin() -> None:
    hand = _hand_from_points(_plausible_hand_points())
    normalized = normalize_hand(hand)
    ref = normalized.landmarks[9]
    distance = math.sqrt(ref.x**2 + ref.y**2 + ref.z**2)
    assert distance == pytest.approx(1.0, rel=1e-9)


def test_translated_hand_normalizes_identically_to_original() -> None:
    original = _hand_from_points(_plausible_hand_points())
    translated = _hand_from_points(_plausible_hand_points(origin=(5.0, -3.0, 2.0)))

    normalized_original = normalize_hand(original)
    normalized_translated = normalize_hand(translated)

    for a, b in zip(normalized_original.landmarks, normalized_translated.landmarks, strict=True):
        assert a.x == pytest.approx(b.x, abs=1e-9)
        assert a.y == pytest.approx(b.y, abs=1e-9)
        assert a.z == pytest.approx(b.z, abs=1e-9)


def test_scaled_hand_normalizes_identically_to_original() -> None:
    original = _hand_from_points(_plausible_hand_points())
    scaled = _hand_from_points(_plausible_hand_points(scale=17.5))

    normalized_original = normalize_hand(original)
    normalized_scaled = normalize_hand(scaled)

    for a, b in zip(normalized_original.landmarks, normalized_scaled.landmarks, strict=True):
        assert a.x == pytest.approx(b.x, abs=1e-9)
        assert a.y == pytest.approx(b.y, abs=1e-9)
        assert a.z == pytest.approx(b.z, abs=1e-9)


def test_translated_and_scaled_hand_normalizes_identically_to_original() -> None:
    original = _hand_from_points(_plausible_hand_points())
    transformed = _hand_from_points(_plausible_hand_points(origin=(-8.0, 4.0, 1.0), scale=0.3))

    normalized_original = normalize_hand(original)
    normalized_transformed = normalize_hand(transformed)

    for a, b in zip(normalized_original.landmarks, normalized_transformed.landmarks, strict=True):
        assert a.x == pytest.approx(b.x, abs=1e-6)
        assert a.y == pytest.approx(b.y, abs=1e-6)
        assert a.z == pytest.approx(b.z, abs=1e-6)


def test_invalid_coordinates_raise_before_normalizing() -> None:
    points = _plausible_hand_points()
    hand = _hand_from_points(points)
    landmarks = list(hand.landmarks)
    landmarks[4] = Landmark(x=math.nan, y=0.0, z=0.0)
    invalid_hand = DetectedHand(
        landmarks=tuple(landmarks),
        handedness=hand.handedness,
        handedness_confidence=hand.handedness_confidence,
    )
    with pytest.raises(InvalidLandmarkDataError):
        normalize_hand(invalid_hand)


def test_wrong_landmark_count_raises() -> None:
    hand = _hand_from_points(_plausible_hand_points()[:20])
    with pytest.raises(InvalidLandmarkDataError):
        normalize_hand(hand)


def test_degenerate_geometry_all_points_coincident_raises() -> None:
    hand = _hand_from_points([(1.0, 1.0, 1.0)] * 21)
    with pytest.raises(DegenerateHandGeometryError):
        normalize_hand(hand)


def test_degenerate_geometry_wrist_and_scale_reference_coincident_raises() -> None:
    points = _plausible_hand_points()
    points[9] = points[0]  # scale-reference landmark collapses onto the wrist
    hand = _hand_from_points(points)
    with pytest.raises(DegenerateHandGeometryError):
        normalize_hand(hand)


def test_boundary_value_extremely_small_but_nondegenerate_scale() -> None:
    # Just above the degeneracy threshold - should normalize, not raise.
    points = _plausible_hand_points()
    wrist = points[0]
    points[9] = (wrist[0] + 2e-6, wrist[1], wrist[2])
    hand = _hand_from_points(points)
    normalized = normalize_hand(hand)  # must not raise
    assert math.isfinite(normalized.landmarks[9].x)


def test_boundary_value_extremely_large_coordinates_still_normalize() -> None:
    points = _plausible_hand_points(origin=(1e8, -1e8, 1e8), scale=1e6)
    hand = _hand_from_points(points)
    normalized = normalize_hand(hand)
    for landmark in normalized.landmarks:
        assert math.isfinite(landmark.x)
        assert math.isfinite(landmark.y)
        assert math.isfinite(landmark.z)


def test_handedness_is_preserved_through_normalization() -> None:
    hand = _hand_from_points(_plausible_hand_points())
    normalized = normalize_hand(hand)
    assert normalized.handedness == Handedness.RIGHT
