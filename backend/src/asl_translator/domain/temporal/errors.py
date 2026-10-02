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


class TemporalWindowError(TemporalValidationError):
    """Base exception for temporal window construction or validation errors."""


class InvalidWindowSizeError(TemporalWindowError):
    """Raised when window_size W is non-positive or exceeds sequence length when required."""


class InvalidStrideError(TemporalWindowError):
    """Raised when window stride S is non-positive."""


class CrossSequenceWindowError(TemporalWindowError):
    """Raised when a window contains frames from multiple sequences, signers, or sessions."""


class TemporalDiscontinuityError(TemporalWindowError):
    """Raised when a window spans a temporal gap exceeding the maximum permitted threshold."""


class WindowMissingHandPolicyError(TemporalWindowError):
    """Raised when a window violates the configured missing-hand policy."""


class ForbiddenBoundaryCrossingError(TemporalWindowError):
    """Raised when a window crosses a disallowed segment or event boundary."""


class IncompleteWindowError(TemporalWindowError):
    """Raised when an incomplete trailing window (< W) is encountered under a strict policy."""


class MissingFeatureVectorError(TemporalWindowError):
    """Raised when feature matrix extraction is attempted on a window containing missing vectors."""


class TemporalRepresentationError(TemporalDomainError):
    """Base exception for temporal representation transformation errors."""


class IncompatibleRepresentationError(TemporalRepresentationError):
    """Raised when a window's schema or data format cannot be consumed by the representation."""


class UnresolvedMissingHandError(TemporalRepresentationError):
    """Raised when a window contains missing-hand frames without a valid representation."""


class MalformedFeatureDimensionError(TemporalRepresentationError):
    """Raised when an extracted temporal representation vector has unexpected dimensions."""


class TemporalModelError(TemporalDomainError):
    """Base exception for temporal sequence model errors."""


class TemporalInferenceError(TemporalModelError):
    """Raised when temporal model inference or evaluation fails."""


class AnnotationError(TemporalDomainError):
    """Base exception for all annotation-related domain errors."""


class AnnotationValidationError(AnnotationError, TemporalValidationError):
    """Raised when an annotation tier, entity, or sequence violates structural validation rules."""


class InvalidTransitionError(AnnotationValidationError):
    """Raised when a transition defines invalid boundaries, types, or connected sign event IDs."""


class RepeatedSignPulseMissingError(AnnotationValidationError):
    """Raised when adjacent identical sign events lack the mandatory transition."""


class FrameAccountingError(AnnotationValidationError):
    """Raised when an annotated sequence interval contains unexplained temporal gaps."""


class DuplicateEventIdError(AnnotationValidationError):
    """Raised when duplicate sign or transition event IDs are detected within a sequence."""


class InvalidSignerSessionClipHierarchyError(AnnotationValidationError):
    """Raised when signer, session, or clip identifiers violate the established hierarchy."""


class SemanticGroundTruthError(AnnotationValidationError):
    """Raised when an operation requiring verified semantic ground truth encounters placeholders."""


class UnverifiedLexicalTargetError(AnnotationValidationError):
    """Raised when an operation requiring verified lexical targets encounters placeholders."""


class AdmissionGatingError(TemporalDomainError):
    """Raised when a candidate clip fails dataset admission criteria."""


class UnauthorizedAdmissionMutationError(AdmissionGatingError):
    """Raised when an unauthorized attempt is made to mutate manifest admission status."""


class PromptLedgerError(TemporalDomainError):
    """Base exception for all prompt and target ledger domain errors."""


class InvalidTargetClassError(PromptLedgerError, TemporalValidationError):
    """Raised when an assigned target class is not in the approved static ASL vocabulary."""


class InvalidPromptStateTransitionError(PromptLedgerError):
    """Raised when an illegal lifecycle transition is attempted on a prompt target record."""


class DuplicatePromptIdError(PromptLedgerError):
    """Raised when a duplicate prompt identifier is detected."""


class MissingPromptLinkageError(PromptLedgerError):
    """Raised when a video take or sign event cannot be linked to an authoritative prompt."""


class ConflictingPromptTargetError(PromptLedgerError):
    """Raised when multiple conflicting targets are assigned to a take or disagreement occurs."""
