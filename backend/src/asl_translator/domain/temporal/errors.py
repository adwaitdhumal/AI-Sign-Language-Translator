"""Domain error hierarchy for Stage 4 temporal integration.

Pure standard-library exception classes following hexagonal architecture.
"""

from __future__ import annotations


class TemporalDomainError(Exception):
    """Base exception for all domain-level temporal sequence errors."""


class TemporalValidationError(TemporalDomainError):
    """Raised when a temporal frame, sequence, or segment violates domain validation rules."""


class MonotonicityError(TemporalValidationError):
    """Raised when frame indices or timestamps fail to increase monotonically."""


class DuplicateFrameIndexError(TemporalValidationError):
    """Raised when duplicate frame indices are detected within a single sequence."""


class InvalidSegmentBoundaryError(TemporalValidationError):
    """Raised when an interval or segment defines invalid, reversed, or out-of-bounds boundaries."""


class InconsistentFeatureSchemaError(TemporalValidationError):
    """Raised when frames within a sequence present mixed or incompatible feature schemas."""


class SignerSequestrationError(TemporalDomainError):
    """Raised when an operation attempts to query, access, or unseal a sequestered signer."""


class SignerPartitionOverlapError(TemporalValidationError):
    """Raised when signer partitions (train, validation, test) share overlapping signers."""


class SequenceEmptyError(TemporalValidationError):
    """Raised when a sequence contains zero frames where non-empty sequences are required."""


class NonConsecutiveFrameIndexError(MonotonicityError):
    """Raised when frame indices skip frames instead of incrementing strictly by 1."""


class OverlappingSegmentsError(InvalidSegmentBoundaryError):
    """Raised when temporal segments overlap or are out of chronological order."""


class FeatureDimensionMismatchError(TemporalValidationError):
    """Raised when a feature vector's dimension does not match its schema specification."""
