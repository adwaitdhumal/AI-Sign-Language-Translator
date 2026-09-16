"""Stage 4 Temporal Domain Package.

Hexagonal domain contracts, value objects, and deterministic validation rules
for temporal ASL sequences, frame packets, intervals, and signer-aware splits.
"""

from __future__ import annotations

from asl_translator.domain.temporal.errors import (
    DuplicateFrameIndexError,
    InconsistentFeatureSchemaError,
    InvalidSegmentBoundaryError,
    MonotonicityError,
    SequenceEmptyError,
    SignerPartitionOverlapError,
    SignerSequestrationError,
    TemporalDomainError,
    TemporalValidationError,
)
from asl_translator.domain.temporal.models import (
    SignerPartition,
    SignerSplitDefinition,
    TemporalFrameInput,
    TemporalFrameState,
    TemporalSegment,
    TemporalSegmentType,
    TemporalSequence,
    TemporalSequenceMetadata,
)
from asl_translator.domain.temporal.validation import (
    validate_signer_split,
    validate_temporal_frame,
    validate_temporal_segment,
    validate_temporal_sequence,
)

__all__ = [
    # Enums
    "TemporalFrameState",
    "TemporalSegmentType",
    "SignerPartition",
    # Models
    "TemporalSegment",
    "TemporalFrameInput",
    "TemporalSequenceMetadata",
    "TemporalSequence",
    "SignerSplitDefinition",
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
    # Validation
    "validate_temporal_frame",
    "validate_temporal_segment",
    "validate_temporal_sequence",
    "validate_signer_split",
]
