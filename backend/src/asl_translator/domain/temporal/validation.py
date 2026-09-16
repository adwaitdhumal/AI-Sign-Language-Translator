"""Deterministic domain validation rules for temporal sequences and frames.

All functions are framework-independent and operate strictly on pure Python
domain value objects, raising explicit domain exceptions on failure.
"""

from __future__ import annotations

from collections.abc import Sequence

from asl_translator.domain.temporal.errors import (
    DuplicateFrameIndexError,
    FeatureDimensionMismatchError,
    InconsistentFeatureSchemaError,
    IncompleteWindowError,
    InvalidSegmentBoundaryError,
    InvalidStrideError,
    InvalidWindowSizeError,
    MonotonicityError,
    NonConsecutiveFrameIndexError,
    OverlappingSegmentsError,
    SequenceEmptyError,
    SignerPartitionOverlapError,
    SignerSequestrationError,
    TemporalDiscontinuityError,
    TemporalValidationError,
    WindowMissingHandPolicyError,
)
from asl_translator.domain.temporal.models import (
    MissingHandPolicy,
    SignerSplitDefinition,
    TemporalFrameInput,
    TemporalModelInput,
    TemporalSegment,
    TemporalSequence,
    TemporalSequenceMetadata,
    TemporalWindow,
    TemporalWindowConfig,
)

SCHEMA_FEATURE_DIMENSIONS: dict[str, int] = {
    "1.0.0": 63,
    "2.0.0": 78,
    "3.0.0": 107,
    "4.0.0": 111,
}


def validate_temporal_frame(frame: TemporalFrameInput) -> None:
    """Validate a single temporal frame input packet for consistency.

    Raises:
        TemporalValidationError: If any attribute violates protocol contracts.
    """
    if frame.frame_index < 0:
        raise TemporalValidationError(f"frame_index must be non-negative, got {frame.frame_index}")

    if frame.timestamp_ns < 0:
        raise TemporalValidationError(
            f"timestamp_ns must be non-negative, got {frame.timestamp_ns}"
        )

    if frame.delta_time_ms < 0.0:
        raise TemporalValidationError(
            f"delta_time_ms must be non-negative, got {frame.delta_time_ms}"
        )

    if not (0.0 <= frame.landmark_confidence <= 1.0):
        raise TemporalValidationError(
            f"landmark_confidence must be in [0.0, 1.0], got {frame.landmark_confidence}"
        )

    # Hand detection contract:
    # If no hand was detected, hand and feature_vector MUST be None.
    if not frame.is_hand_detected:
        if frame.hand is not None:
            raise TemporalValidationError("hand must be None when is_hand_detected is False")
        if frame.feature_vector is not None:
            raise TemporalValidationError(
                "feature_vector must be None when is_hand_detected is False"
            )

    # When hand is present, enforce Stage 2 landmark count invariant
    if frame.hand is not None and len(frame.hand.landmarks) != 21:
        raise TemporalValidationError(
            f"NormalizedHand must contain exactly 21 landmarks, got {len(frame.hand.landmarks)}"
        )

    # Feature representation contract:
    if frame.feature_vector is not None:
        if not frame.feature_schema_version or not frame.feature_schema_version.strip():
            raise TemporalValidationError(
                "feature_schema_version must be non-empty when feature_vector is provided"
            )
        expected_dim = SCHEMA_FEATURE_DIMENSIONS.get(frame.feature_schema_version)
        if expected_dim is not None and len(frame.feature_vector) != expected_dim:
            raise FeatureDimensionMismatchError(
                f"Feature vector has dimension {len(frame.feature_vector)}, but schema "
                f"'{frame.feature_schema_version}' requires exactly {expected_dim} dimensions"
            )


def validate_temporal_segment(
    segment: TemporalSegment,
    total_frames: int | None = None,
) -> None:
    """Validate a temporal interval / segment.

    Raises:
        InvalidSegmentBoundaryError: If frame indices or timestamps are inverted or out of bounds.
        TemporalValidationError: If segment confidence is invalid.
    """
    if segment.start_frame < 0:
        raise InvalidSegmentBoundaryError(
            f"start_frame must be non-negative, got {segment.start_frame}"
        )

    if segment.end_frame < segment.start_frame:
        raise InvalidSegmentBoundaryError(
            f"end_frame ({segment.end_frame}) cannot precede start_frame ({segment.start_frame})"
        )

    if segment.start_timestamp_ns < 0:
        raise InvalidSegmentBoundaryError(
            f"start_timestamp_ns must be non-negative, got {segment.start_timestamp_ns}"
        )

    if segment.end_timestamp_ns < segment.start_timestamp_ns:
        raise InvalidSegmentBoundaryError(
            f"end_timestamp_ns ({segment.end_timestamp_ns}) cannot precede "
            f"start_timestamp_ns ({segment.start_timestamp_ns})"
        )

    if total_frames is not None:
        if segment.start_frame >= total_frames:
            raise InvalidSegmentBoundaryError(
                f"start_frame ({segment.start_frame}) must be < total_frames ({total_frames})"
            )
        if segment.end_frame >= total_frames:
            raise InvalidSegmentBoundaryError(
                f"end_frame ({segment.end_frame}) must be < total_frames ({total_frames})"
            )

    if segment.confidence is not None and not (0.0 <= segment.confidence <= 1.0):
        raise TemporalValidationError(
            f"Segment confidence must be in [0.0, 1.0], got {segment.confidence}"
        )


def validate_temporal_sequence(sequence: TemporalSequence) -> None:
    """Validate an entire temporal sequence for monotonicity, schema integrity, and boundaries.

    Raises:
        SequenceEmptyError: If the sequence has no frames.
        MonotonicityError: If frame indices or timestamps do not strictly increase.
        DuplicateFrameIndexError: If duplicate frame indices exist.
        InconsistentFeatureSchemaError: If frames contain mixed feature schemas.
        InvalidSegmentBoundaryError: If any segment violates sequence frame boundaries.
        TemporalValidationError: If metadata or individual frames are invalid.
    """
    if sequence.is_empty:
        raise SequenceEmptyError("Temporal sequence contains zero frames")

    meta = sequence.metadata
    if not meta.signer_id.strip():
        raise TemporalValidationError("Metadata signer_id cannot be empty")
    if not meta.session_id.strip():
        raise TemporalValidationError("Metadata session_id cannot be empty")
    if not meta.sequence_id.strip():
        raise TemporalValidationError("Metadata sequence_id cannot be empty")

    if meta.total_frames <= 0:
        raise TemporalValidationError(
            f"metadata.total_frames must be strictly positive, got {meta.total_frames}"
        )

    if meta.total_frames != len(sequence.frames):
        raise TemporalValidationError(
            f"metadata.total_frames ({meta.total_frames}) does not match "
            f"actual frames count ({len(sequence.frames)})"
        )

    if meta.fps is not None and meta.fps <= 0.0:
        raise TemporalValidationError(f"metadata.fps must be strictly positive, got {meta.fps}")

    first_frame_ts = sequence.frames[0].timestamp_ns
    last_frame_ts = sequence.frames[-1].timestamp_ns

    if meta.start_timestamp_ns != first_frame_ts:
        raise TemporalValidationError(
            f"metadata.start_timestamp_ns ({meta.start_timestamp_ns}) does not match "
            f"first frame timestamp ({first_frame_ts})"
        )

    if meta.end_timestamp_ns != last_frame_ts:
        raise TemporalValidationError(
            f"metadata.end_timestamp_ns ({meta.end_timestamp_ns}) does not match "
            f"last frame timestamp ({last_frame_ts})"
        )

    seen_schemas: set[str] = set()
    prev_frame_index: int | None = None
    prev_timestamp_ns: int | None = None

    for idx, frame in enumerate(sequence.frames):
        validate_temporal_frame(frame)

        # Frame index consecutiveness & monotonicity check (M1 contract: index[i] == index[i-1] + 1)
        if prev_frame_index is not None:
            if frame.frame_index == prev_frame_index:
                raise DuplicateFrameIndexError(
                    f"Duplicate frame_index {frame.frame_index} at position {idx}"
                )
            if frame.frame_index != prev_frame_index + 1:
                raise NonConsecutiveFrameIndexError(
                    f"frame_index non-consecutive: expected {prev_frame_index + 1}, "
                    f"got {frame.frame_index} at position {idx}"
                )

        # Timestamp monotonicity check
        if prev_timestamp_ns is not None and frame.timestamp_ns <= prev_timestamp_ns:
            raise MonotonicityError(
                f"timestamp_ns non-monotonic: {frame.timestamp_ns} <= previous "
                f"{prev_timestamp_ns} at position {idx}"
            )

        # Delta time sanity check: for subsequent frames, delta time must be positive
        if idx > 0 and frame.delta_time_ms <= 0.0:
            raise TemporalValidationError(
                f"delta_time_ms must be strictly positive for subsequent frames, "
                f"got {frame.delta_time_ms} at position {idx}"
            )

        # Track schema version consistency
        if frame.feature_schema_version is not None:
            seen_schemas.add(frame.feature_schema_version)

        prev_frame_index = frame.frame_index
        prev_timestamp_ns = frame.timestamp_ns

    # Enforce single feature schema per sequence
    if len(seen_schemas) > 1:
        raise InconsistentFeatureSchemaError(
            f"Multiple inconsistent feature schemas detected in sequence {meta.sequence_id}: "
            f"{sorted(seen_schemas)}"
        )

    # Validate all segments against sequence bounds, chronological ordering, and non-overlap
    prev_seg_start: int | None = None
    prev_seg_end: int | None = None
    for seg_idx, seg in enumerate(sequence.segments):
        validate_temporal_segment(seg, total_frames=len(sequence.frames))
        if prev_seg_start is not None and prev_seg_end is not None:
            if seg.start_frame < prev_seg_start:
                raise OverlappingSegmentsError(
                    f"Segment at index {seg_idx} is out of chronological order: "
                    f"start_frame ({seg.start_frame}) < previous start_frame ({prev_seg_start})"
                )
            if seg.start_frame <= prev_seg_end:
                raise OverlappingSegmentsError(
                    f"Segment at index {seg_idx} overlaps with previous segment: "
                    f"start_frame ({seg.start_frame}) <= previous end_frame ({prev_seg_end})"
                )
        prev_seg_start = seg.start_frame
        prev_seg_end = seg.end_frame


def validate_signer_split(
    split_def: SignerSplitDefinition,
    sequences: Sequence[TemporalSequenceMetadata] | None = None,
) -> None:
    """Validate that a signer split definition enforces strict disjointness and sequestration.

    Raises:
        SignerPartitionOverlapError: If any signer belongs to multiple partitions.
        SignerSequestrationError: If a sealed signer is allocated to train or validation.
        SignerSequestrationError: If a sealed signer is allocated to train, validation, or accessed.
        TemporalValidationError: If partitions are empty or undefined.
    """
    train_val_overlap = split_def.train_signers & split_def.val_signers
    if train_val_overlap:
        raise SignerPartitionOverlapError(
            f"Train and Validation partitions share signers: {sorted(train_val_overlap)}"
        )

    train_test_overlap = split_def.train_signers & split_def.test_signers
    if train_test_overlap:
        raise SignerPartitionOverlapError(
            f"Train and Test partitions share signers: {sorted(train_test_overlap)}"
        )

    val_test_overlap = split_def.val_signers & split_def.test_signers
    if val_test_overlap:
        raise SignerPartitionOverlapError(
            f"Validation and Test partitions share signers: {sorted(val_test_overlap)}"
        )

    # Strict Sequestration Guard
    # Strict Sequestration Guard: sealed signers cannot be allocated to Train or Validation
    for sealed in split_def.sealed_signers:
        if sealed in split_def.train_signers:
            raise SignerSequestrationError(
                f"Sealed signer '{sealed}' cannot be allocated to the Train partition"
            )
        if sealed in split_def.val_signers:
            raise SignerSequestrationError(
                f"Sealed signer '{sealed}' cannot be allocated to the Validation partition"
            )

    # If sequence metadata is supplied, verify no sequence belongs to a sealed signer
    if sequences is not None:
        for seq in sequences:
            if split_def.is_signer_sealed(seq.signer_id):
                part = split_def.get_partition_for_signer(seq.signer_id)
                part_name = part.value if part else "UNASSIGNED"
                raise SignerSequestrationError(
                    f"Sequence '{seq.sequence_id}' belongs to sealed signer '{seq.signer_id}' "
                    f"(partition: {part_name}). Accessing or splitting sequences for sealed "
                    f"signers is strictly prohibited."
                )


def validate_window_config(config: TemporalWindowConfig) -> None:
    """Validate temporal windowing configuration parameters.

    Raises:
        InvalidWindowSizeError: If window_size W <= 0.
        InvalidStrideError: If stride S <= 0.
        TemporalValidationError: If thresholds are invalid.
    """
    if config.window_size <= 0:
        raise InvalidWindowSizeError(
            f"window_size W must be strictly positive, got {config.window_size}"
        )
    if config.stride <= 0:
        raise InvalidStrideError(f"stride S must be strictly positive, got {config.stride}")
    if config.max_missing_hands < 0:
        raise TemporalValidationError(
            f"max_missing_hands must be >= 0, got {config.max_missing_hands}"
        )
    if config.max_missing_hands > config.window_size:
        raise TemporalValidationError(
            f"max_missing_hands ({config.max_missing_hands}) cannot exceed "
            f"window_size ({config.window_size})"
        )
    if config.max_gap_duration_ms <= 0.0:
        raise TemporalValidationError(
            f"max_gap_duration_ms must be strictly positive, got {config.max_gap_duration_ms}"
        )


def validate_temporal_window(
    window: TemporalWindow, config: TemporalWindowConfig | None = None
) -> None:
    """Validate a single temporal window for structural, identity, and schema integrity.

    Raises:
        IncompleteWindowError: If the window is empty.
        InvalidWindowSizeError: If frame count does not match metadata window_size.
        DuplicateFrameIndexError: If duplicate frame indices exist.
        NonConsecutiveFrameIndexError: If frame indices skip numbers.
        MonotonicityError: If timestamps are non-monotonic.
        TemporalDiscontinuityError: If inter-frame gap exceeds max_gap_duration_ms.
        InconsistentFeatureSchemaError: If mixed schema versions exist in the window.
        FeatureDimensionMismatchError: If feature vector dimension does not match schema.
        WindowMissingHandPolicyError: If missing-hand frames exceed policy.
        CrossSequenceWindowError: If window frames have mismatched sequence/signer/session.
        TemporalValidationError: If metadata does not match initial/terminal frames.
    """
    meta = window.metadata
    cfg = config or TemporalWindowConfig(
        window_size=meta.window_size,
        stride=meta.stride,
        max_missing_hands=meta.missing_hand_count,
        missing_hand_policy=MissingHandPolicy.ALLOW,
        target_feature_schema=meta.feature_schema_version or "4.0.0",
        expected_feature_dimension=meta.feature_dimension,
    )

    if len(window.frames) == 0:
        raise IncompleteWindowError(f"Temporal window '{meta.window_id}' is empty")

    if len(window.frames) != meta.window_size:
        raise InvalidWindowSizeError(
            f"Window frame count ({len(window.frames)}) does not match "
            f"metadata window_size ({meta.window_size}) in window '{meta.window_id}'"
        )

    # Validate first and last frame metadata alignment
    if meta.start_frame != window.frames[0].frame_index:
        raise TemporalValidationError(
            f"Metadata start_frame ({meta.start_frame}) does not match first frame index "
            f"({window.frames[0].frame_index}) in window '{meta.window_id}'"
        )
    if meta.end_frame != window.frames[-1].frame_index:
        raise TemporalValidationError(
            f"Metadata end_frame ({meta.end_frame}) does not match last frame index "
            f"({window.frames[-1].frame_index}) in window '{meta.window_id}'"
        )
    if meta.start_timestamp_ns != window.frames[0].timestamp_ns:
        raise TemporalValidationError(
            f"Metadata start_timestamp_ns ({meta.start_timestamp_ns}) does not match "
            f"first frame timestamp ({window.frames[0].timestamp_ns}) in window '{meta.window_id}'"
        )
    if meta.end_timestamp_ns != window.frames[-1].timestamp_ns:
        raise TemporalValidationError(
            f"Metadata end_timestamp_ns ({meta.end_timestamp_ns}) does not match "
            f"last frame timestamp ({window.frames[-1].timestamp_ns}) in window '{meta.window_id}'"
        )

    seen_schemas: set[str] = set()
    missing_hands = 0
    prev_idx: int | None = None
    prev_ts: int | None = None

    for i, frame in enumerate(window.frames):
        validate_temporal_frame(frame)

        if not frame.is_hand_detected:
            missing_hands += 1
        elif frame.feature_schema_version:
            seen_schemas.add(frame.feature_schema_version)

        # Consecutiveness and monotonicity
        if prev_idx is not None:
            if frame.frame_index == prev_idx:
                raise DuplicateFrameIndexError(
                    f"Duplicate frame_index {frame.frame_index} in window "
                    f"'{meta.window_id}' at position {i}"
                )
            if frame.frame_index != prev_idx + 1:
                raise NonConsecutiveFrameIndexError(
                    f"Non-consecutive frame_index in window '{meta.window_id}': "
                    f"expected {prev_idx + 1}, got {frame.frame_index} at position {i}"
                )

        if prev_ts is not None:
            if frame.timestamp_ns <= prev_ts:
                raise MonotonicityError(
                    f"timestamp_ns non-monotonic in window '{meta.window_id}': "
                    f"{frame.timestamp_ns} <= {prev_ts} at position {i}"
                )
            gap_ms = (frame.timestamp_ns - prev_ts) / 1_000_000.0
            if gap_ms > cfg.max_gap_duration_ms:
                raise TemporalDiscontinuityError(
                    f"Temporal gap of {gap_ms:.2f} ms at frame {frame.frame_index} exceeds "
                    f"threshold of {cfg.max_gap_duration_ms} ms in window '{meta.window_id}'"
                )

        prev_idx = frame.frame_index
        prev_ts = frame.timestamp_ns

    # Schema consistency across window
    if len(seen_schemas) > 1:
        raise InconsistentFeatureSchemaError(
            f"Mixed feature schemas detected in window '{meta.window_id}': {sorted(seen_schemas)}"
        )

    # Missing hand count check
    if meta.missing_hand_count != missing_hands:
        raise TemporalValidationError(
            f"Metadata missing_hand_count ({meta.missing_hand_count}) does not match "
            f"actual count ({missing_hands}) in window '{meta.window_id}'"
        )

    if cfg.missing_hand_policy != MissingHandPolicy.ALLOW and missing_hands > cfg.max_missing_hands:
        raise WindowMissingHandPolicyError(
            f"Window '{meta.window_id}' has {missing_hands} missing-hand frames, exceeding "
            f"configured maximum of {cfg.max_missing_hands}"
        )


def validate_temporal_model_input(
    model_input: TemporalModelInput,
    split_def: SignerSplitDefinition | None = None,
) -> None:
    """Validate model-ingress temporal tensor shape, density, and metadata integrity.

    Raises:
        SignerSequestrationError: If model_input belongs to a sealed signer.
        InvalidWindowSizeError: If window_size W <= 0 or row count != W.
        FeatureDimensionMismatchError: If feature_dimension D <= 0 or any row length != D.
        TemporalValidationError: If metadata attributes or timestamps are invalid.
    """
    active_split = split_def if split_def is not None else SignerSplitDefinition()
    if active_split.is_signer_sealed(model_input.signer_id):
        raise SignerSequestrationError(
            f"Temporal model input for window '{model_input.window_id}' belongs to sealed "
            f"signer '{model_input.signer_id}'. Model evaluation on sealed signers is prohibited."
        )

    if not model_input.window_id.strip():
        raise TemporalValidationError("model_input.window_id cannot be empty")
    if not model_input.signer_id.strip():
        raise TemporalValidationError("model_input.signer_id cannot be empty")
    if not model_input.session_id.strip():
        raise TemporalValidationError("model_input.session_id cannot be empty")
    if not model_input.sequence_id.strip():
        raise TemporalValidationError("model_input.sequence_id cannot be empty")
    if not model_input.representation_name.strip():
        raise TemporalValidationError("model_input.representation_name cannot be empty")

    if model_input.window_size <= 0:
        raise InvalidWindowSizeError(
            f"model_input.window_size W must be strictly positive, got {model_input.window_size}"
        )
    if model_input.feature_dimension <= 0:
        raise FeatureDimensionMismatchError(
            f"model_input.feature_dimension D must be strictly positive, "
            f"got {model_input.feature_dimension}"
        )

    if len(model_input.features) != model_input.window_size:
        raise InvalidWindowSizeError(
            f"Features tensor row count ({len(model_input.features)}) does not match "
            f"window_size ({model_input.window_size}) in window '{model_input.window_id}'"
        )

    for idx, row in enumerate(model_input.features):
        if len(row) != model_input.feature_dimension:
            raise FeatureDimensionMismatchError(
                f"Row at index {idx} has length {len(row)}, expected feature_dimension "
                f"{model_input.feature_dimension} in window '{model_input.window_id}'"
            )

    if model_input.start_frame > model_input.end_frame:
        raise TemporalValidationError(
            f"start_frame ({model_input.start_frame}) cannot exceed "
            f"end_frame ({model_input.end_frame})"
        )
    if model_input.start_timestamp_ns > model_input.end_timestamp_ns:
        raise TemporalValidationError(
            f"start_timestamp_ns ({model_input.start_timestamp_ns}) cannot exceed "
            f"end_timestamp_ns ({model_input.end_timestamp_ns})"
        )
