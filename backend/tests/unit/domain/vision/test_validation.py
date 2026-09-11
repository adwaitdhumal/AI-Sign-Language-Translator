"""Unit tests for domain/vision/validation.py."""

import math

import pytest

from asl_translator.domain.vision.errors import InvalidLandmarkDataError
from asl_translator.domain.vision.models import Landmark
from asl_translator.domain.vision.validation import (
    validate_confidence,
    validate_finite_coordinates,
    validate_handedness_label,
    validate_landmark_count,
)


def _make_landmarks(count: int) -> list[Landmark]:
    return [Landmark(x=0.1 * i, y=0.2 * i, z=0.0) for i in range(count)]


def test_validate_landmark_count_accepts_exactly_21() -> None:
    validate_landmark_count(_make_landmarks(21))  # must not raise


def test_validate_landmark_count_rejects_too_few() -> None:
    with pytest.raises(InvalidLandmarkDataError):
        validate_landmark_count(_make_landmarks(20))


def test_validate_landmark_count_rejects_too_many() -> None:
    with pytest.raises(InvalidLandmarkDataError):
        validate_landmark_count(_make_landmarks(22))


def test_validate_finite_coordinates_accepts_normal_values() -> None:
    validate_finite_coordinates(_make_landmarks(21))  # must not raise


def test_validate_finite_coordinates_rejects_nan() -> None:
    landmarks = _make_landmarks(21)
    landmarks[5] = Landmark(x=math.nan, y=0.0, z=0.0)
    with pytest.raises(InvalidLandmarkDataError):
        validate_finite_coordinates(landmarks)


def test_validate_finite_coordinates_rejects_infinity() -> None:
    landmarks = _make_landmarks(21)
    landmarks[3] = Landmark(x=0.0, y=math.inf, z=0.0)
    with pytest.raises(InvalidLandmarkDataError):
        validate_finite_coordinates(landmarks)


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_validate_confidence_accepts_boundary_and_mid_values(value: float) -> None:
    validate_confidence(value)  # must not raise


@pytest.mark.parametrize("value", [-0.0001, 1.0001, math.nan, math.inf, -math.inf])
def test_validate_confidence_rejects_out_of_range_or_non_finite(value: float) -> None:
    with pytest.raises(InvalidLandmarkDataError):
        validate_confidence(value)


def test_validate_handedness_label_accepts_left_and_right() -> None:
    validate_handedness_label("Left")
    validate_handedness_label("Right")


def test_validate_handedness_label_rejects_unrecognized_label() -> None:
    with pytest.raises(InvalidLandmarkDataError):
        validate_handedness_label("Ambidextrous")
