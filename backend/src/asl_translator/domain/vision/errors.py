"""Domain-level errors for the vision (hand landmark) pipeline.

These are raised by pure domain logic (validation, normalization) and
are framework/library independent - no MediaPipe, OpenCV, or FastAPI
concepts appear here. Infrastructure adapters translate their own
library-specific failures into these (or into application-level
errors - see application/errors.py) rather than letting them leak
upward, per the project's architecture rules.
"""


class VisionDomainError(Exception):
    """Base class for all vision-domain errors."""


class InvalidLandmarkDataError(VisionDomainError):
    """Landmark data is structurally or numerically invalid.

    Raised for the wrong landmark count, non-finite coordinates, or an
    out-of-range confidence/handedness value.
    """


class DegenerateHandGeometryError(VisionDomainError):
    """Landmark geometry cannot be safely normalized.

    Raised when the reference points normalization depends on are
    coincident (zero-scale), which would otherwise produce a
    division-by-zero or a meaningless (NaN/Inf) normalized result.
    """


class InvalidFrameError(VisionDomainError):
    """A frame payload is empty or otherwise unusable before decoding."""
