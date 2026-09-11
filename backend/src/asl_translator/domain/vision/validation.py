"""Validation for raw hand-landmark data.

Pure functions - no MediaPipe/OpenCV/NumPy imports. Each raises
InvalidLandmarkDataError with a specific reason on failure rather than
returning a bool, so callers can't accidentally ignore an invalid
result (per the project's "errors must be explicit and observable" rule).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from asl_translator.domain.vision.errors import InvalidLandmarkDataError
from asl_translator.domain.vision.models import Landmark

# MediaPipe's Hand Landmarker always produces exactly 21 landmarks per
# detected hand - this is a property of the model architecture, not a
# configurable option.
EXPECTED_LANDMARK_COUNT = 21


def validate_landmark_count(landmarks: Sequence[Landmark]) -> None:
    """Raise if `landmarks` does not have exactly 21 entries."""

    if len(landmarks) != EXPECTED_LANDMARK_COUNT:
        raise InvalidLandmarkDataError(
            f"expected {EXPECTED_LANDMARK_COUNT} landmarks, got {len(landmarks)}"
        )


def validate_finite_coordinates(landmarks: Sequence[Landmark]) -> None:
    """Raise if any landmark has a NaN or infinite coordinate."""

    for index, landmark in enumerate(landmarks):
        for axis_name, value in (("x", landmark.x), ("y", landmark.y), ("z", landmark.z)):
            if not math.isfinite(value):
                raise InvalidLandmarkDataError(
                    f"landmark {index} has non-finite {axis_name}: {value!r}"
                )


def validate_confidence(value: float, *, field_name: str = "confidence") -> None:
    """Raise if `value` is not a finite number in the inclusive range [0, 1]."""

    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise InvalidLandmarkDataError(f"{field_name} must be within [0, 1], got {value!r}")


def validate_handedness_label(label: str) -> None:
    """Raise if `label` is not one of MediaPipe's two recognized labels.

    Called by the infrastructure adapter before mapping into the
    domain's `Handedness` enum, so an unrecognized upstream label
    surfaces as an explicit validation error rather than silently
    becoming `Handedness.UNKNOWN`.
    """

    if label not in ("Left", "Right"):
        raise InvalidLandmarkDataError(f"unrecognized handedness label: {label!r}")
