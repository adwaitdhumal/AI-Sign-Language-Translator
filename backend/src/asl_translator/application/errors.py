"""Application-level errors.

These are the errors infrastructure adapters MUST translate their own
library-specific exceptions into before they cross into application/
domain code - see application/ports/vision.py for the contract. This
keeps MediaPipe/OpenCV/etc. exception types from ever leaking upward.
"""


class ApplicationError(Exception):
    """Base class for all application-layer errors."""


class ModelLoadError(ApplicationError):
    """A model file is missing, corrupt, or incompatible with the runtime.

    Also covers unsupported runtime/device conditions the underlying
    library reports at model-load time (e.g. a missing required
    delegate/backend).
    """


class IncompatibleModelError(ModelLoadError):
    """A model artifact version or feature schema does not match the runtime."""


class FrameDecodingError(ApplicationError):
    """Raw frame bytes could not be decoded into an image."""


class HandDetectionFailedError(ApplicationError):
    """The detection call itself failed (distinct from "no hand found",
    which is a valid, non-error result - see HandDetectionResult).
    """


class InferenceError(ApplicationError):
    """A model inference operation failed computationally."""


class SessionError(ApplicationError):
    """Base class for real-time translation session errors."""


class InvalidSessionStateError(SessionError):
    """Raised when an operation is performed on an invalid or closed session."""

