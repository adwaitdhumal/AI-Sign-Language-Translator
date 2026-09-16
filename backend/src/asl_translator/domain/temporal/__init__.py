"""Stage 4 Temporal Domain Package.

Hexagonal domain contracts, value objects, deterministic validation rules,
and windowing builders for temporal ASL sequences, frame packets, intervals,
signer-aware splits, and fixed-size temporal windows.
"""

from __future__ import annotations

from asl_translator.domain.temporal.builder import TemporalWindowBuilder
from asl_translator.domain.temporal.errors import (
    CrossSequenceWindowError,
    DuplicateFrameIndexError,
    FeatureDimensionMismatchError,
    ForbiddenBoundaryCrossingError,
    InconsistentFeatureSchemaError,
    IncompleteWindowError,
    InvalidSegmentBoundaryError,
    InvalidStrideError,
    InvalidWindowSizeError,
    MissingFeatureVectorError,
    MonotonicityError,
    NonConsecutiveFrameIndexError,
    OverlappingSegmentsError,
    SequenceEmptyError,
    SignerPartitionOverlapError,
    SignerSequestrationError,
    TemporalDiscontinuityError,
    TemporalDomainError,
    TemporalValidationError,
    TemporalWindowError,
    WindowMissingHandPolicyError,
)
from asl_translator.domain.temporal.models import (
    MissingHandPolicy,
    SignerPartition,
    SignerSplitDefinition,
    TemporalFrameInput,
    TemporalFrameState,
    TemporalSegment,
    TemporalSegmentType,
    TemporalSequence,
    TemporalSequenceMetadata,
    TemporalWindow,
    TemporalWindowConfig,
    TemporalWindowMetadata,
)
from asl_translator.domain.temporal.validation import (
    SCHEMA_FEATURE_DIMENSIONS,
    validate_signer_split,
    validate_temporal_frame,
    validate_temporal_segment,
    validate_temporal_sequence,
    validate_temporal_window,
    validate_window_config,
)

__all__ = [
    # Enums
    "TemporalFrameState",
    "TemporalSegmentType",
    "SignerPartition",
    "MissingHandPolicy",
    # Models
    "TemporalSegment",
    "TemporalFrameInput",
    "TemporalSequenceMetadata",
    "TemporalSequence",
    "SignerSplitDefinition",
    "TemporalWindowConfig",
    "TemporalWindowMetadata",
    "TemporalWindow",
    # Builder
    "TemporalWindowBuilder",
    # Errors
    "TemporalDomainError",
    "TemporalValidationError",
    "MonotonicityError",
    "DuplicateFrameIndexError",
    "InvalidSegmentBoundaryError",
    "InconsistentFeatureSchemaError",
    "SignerSequestrationError",
    "SignerPartitionOverlapError",
    "SequenceEmptyError",
    "NonConsecutiveFrameIndexError",
    "OverlappingSegmentsError",
    "FeatureDimensionMismatchError",
    "TemporalWindowError",
    "InvalidWindowSizeError",
    "InvalidStrideError",
    "CrossSequenceWindowError",
    "TemporalDiscontinuityError",
    "WindowMissingHandPolicyError",
    "ForbiddenBoundaryCrossingError",
    "IncompleteWindowError",
    "MissingFeatureVectorError",
    # Validation & Constants
    "SCHEMA_FEATURE_DIMENSIONS",
    "validate_temporal_frame",
    "validate_temporal_segment",
    "validate_temporal_sequence",
    "validate_signer_split",
    "validate_window_config",
    "validate_temporal_window",
]
