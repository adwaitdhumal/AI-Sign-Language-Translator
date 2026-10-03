"""Domain errors for sign recognition.

These errors are pure standard library exceptions raised by domain
validation and invariant enforcement.
"""


class RecognitionDomainError(Exception):
    """Base class for all recognition domain errors."""


class InvalidFeatureVectorError(RecognitionDomainError):
    """A feature vector has an invalid length, shape, or non-finite values."""


class EmptyLandmarksError(RecognitionDomainError):
    """Input hand landmarks are empty or insufficient for feature extraction."""


class InsufficientSignersError(RecognitionDomainError, ValueError):
    """Dataset has an insufficient number of full-coverage signers to construct valid partitions."""
