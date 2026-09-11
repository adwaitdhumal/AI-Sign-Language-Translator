"""Domain models, validation, and normalization for hand landmarks.

Framework-independent (no MediaPipe/OpenCV/NumPy/FastAPI imports
anywhere in this package) - see docs/PROJECT_MASTER.md Section 4.
"""

from asl_translator.domain.vision.errors import (
    DegenerateHandGeometryError,
    InvalidFrameError,
    InvalidLandmarkDataError,
    VisionDomainError,
)
from asl_translator.domain.vision.models import (
    DetectedHand,
    FrameMetadata,
    HandDetectionResult,
    Handedness,
    Landmark,
    NormalizedHand,
    NormalizedLandmark,
)
from asl_translator.domain.vision.normalization import normalize_hand
from asl_translator.domain.vision.validation import (
    EXPECTED_LANDMARK_COUNT,
    validate_confidence,
    validate_finite_coordinates,
    validate_handedness_label,
    validate_landmark_count,
)

__all__ = [
    "DegenerateHandGeometryError",
    "InvalidFrameError",
    "InvalidLandmarkDataError",
    "VisionDomainError",
    "DetectedHand",
    "FrameMetadata",
    "HandDetectionResult",
    "Handedness",
    "Landmark",
    "NormalizedHand",
    "NormalizedLandmark",
    "normalize_hand",
    "EXPECTED_LANDMARK_COUNT",
    "validate_confidence",
    "validate_finite_coordinates",
    "validate_handedness_label",
    "validate_landmark_count",
]
