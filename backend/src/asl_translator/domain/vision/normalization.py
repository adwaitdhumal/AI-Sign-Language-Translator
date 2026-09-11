"""Deterministic landmark normalization.

Pure functions - no MediaPipe/OpenCV/NumPy imports. Produces
translation- and scale-invariant landmark sets suitable as a Stage 3
ML feature representation: the same hand shape, presented at any
position or distance from the camera, normalizes to (approximately)
the same values.

Reference points (MediaPipe's fixed 21-point hand topology):
  - index 0  = WRIST                  (translation reference)
  - index 9  = MIDDLE_FINGER_MCP      (scale reference)

MIDDLE_FINGER_MCP was chosen over the alternative of a full bounding-
box diagonal because it's a single stable skeletal distance (roughly
constant per-hand regardless of finger pose), whereas a bounding box
changes shape (and therefore scale) as fingers curl - which would make
the same static handshape normalize differently depending on framing.
"""

from __future__ import annotations

import math

from asl_translator.domain.vision.errors import DegenerateHandGeometryError
from asl_translator.domain.vision.models import DetectedHand, NormalizedHand, NormalizedLandmark
from asl_translator.domain.vision.validation import (
    validate_finite_coordinates,
    validate_landmark_count,
)

WRIST_INDEX = 0
SCALE_REFERENCE_INDEX = 9

# Below this scale-reference distance, normalization would amplify
# floating-point noise into meaningless large values (or divide by
# something indistinguishable from zero). This is a numerical safety
# threshold, not a claim about real hand proportions.
MIN_SCALE_REFERENCE_DISTANCE = 1e-6


def normalize_hand(hand: DetectedHand) -> NormalizedHand:
    """Translate to the wrist and scale by the wrist-to-middle-MCP distance.

    Raises:
        InvalidLandmarkDataError: if `hand.landmarks` doesn't have
            exactly 21 entries or contains a non-finite coordinate.
        DegenerateHandGeometryError: if the wrist and scale-reference
            landmark are (numerically) coincident, making scale
            normalization impossible.
    """
    validate_landmark_count(hand.landmarks)
    validate_finite_coordinates(hand.landmarks)

    wrist = hand.landmarks[WRIST_INDEX]
    translated = [
        (landmark.x - wrist.x, landmark.y - wrist.y, landmark.z - wrist.z)
        for landmark in hand.landmarks
    ]

    scale_x, scale_y, scale_z = translated[SCALE_REFERENCE_INDEX]
    scale = math.sqrt(scale_x**2 + scale_y**2 + scale_z**2)

    if scale < MIN_SCALE_REFERENCE_DISTANCE:
        raise DegenerateHandGeometryError(
            "wrist and scale-reference landmark are coincident "
            f"(distance={scale!r}); cannot normalize scale"
        )

    normalized_landmarks = tuple(
        NormalizedLandmark(x=tx / scale, y=ty / scale, z=tz / scale) for tx, ty, tz in translated
    )

    return NormalizedHand(landmarks=normalized_landmarks, handedness=hand.handedness)
