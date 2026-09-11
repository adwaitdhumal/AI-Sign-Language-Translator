"""Framework-independent value objects for the vision (hand landmark) domain.

Nothing here imports MediaPipe, OpenCV, NumPy, or any other
infrastructure concern - these are plain dataclasses so the domain
layer stays testable with only the standard library, per the
project's architecture rules (Section 4 of docs/PROJECT_MASTER.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Handedness(Enum):
    """Which hand was detected, mirroring MediaPipe's own two labels.

    UNKNOWN exists for defensive handling of unexpected adapter output
    (e.g. a future MediaPipe version returning an unrecognized label)
    without ever leaking a MediaPipe-specific type into the domain.
    """

    LEFT = "Left"
    RIGHT = "Right"
    UNKNOWN = "Unknown"


@dataclass(frozen=True, slots=True)
class Landmark:
    """A single 3D point. Coordinate meaning depends on context:

    - In a `DetectedHand.landmarks`, these are MediaPipe's normalized
      image-space coordinates (x, y in [0, 1] relative to image width/
      height; z is a rough depth relative to the wrist, same scale as x).
    - In `DetectedHand.world_landmarks`, these are real-world 3D
      coordinates in meters, origin at the hand's approximate center.
    """

    x: float
    y: float
    z: float


@dataclass(frozen=True, slots=True)
class NormalizedLandmark:
    """A landmark after domain normalization (translation + scale).

    Distinct from `Landmark` so normalized and raw coordinates can
    never be accidentally mixed - see domain/vision/normalization.py.
    """

    x: float
    y: float
    z: float


@dataclass(frozen=True, slots=True)
class FrameMetadata:
    """Metadata about the frame a detection was produced from."""

    width: int
    height: int
    timestamp_ms: int


@dataclass(frozen=True, slots=True)
class DetectedHand:
    """One detected hand's raw landmarks, as produced by the extractor port."""

    landmarks: tuple[Landmark, ...]
    handedness: Handedness
    handedness_confidence: float
    world_landmarks: tuple[Landmark, ...] | None = None


@dataclass(frozen=True, slots=True)
class HandDetectionResult:
    """The full result of running hand detection on a single frame.

    `hands` is empty (not an error) when no hand was detected - "no
    hand detected" is an expected, valid outcome per the project's
    error-handling requirements, not a failure.
    """

    hands: tuple[DetectedHand, ...]
    frame_metadata: FrameMetadata


@dataclass(frozen=True, slots=True)
class NormalizedHand:
    """A hand's landmarks after translation/scale normalization.

    Suitable as the input representation for Stage 3 feature
    engineering - translation- and scale-invariant, deterministic for
    a given raw `DetectedHand`.
    """

    landmarks: tuple[NormalizedLandmark, ...]
    handedness: Handedness
