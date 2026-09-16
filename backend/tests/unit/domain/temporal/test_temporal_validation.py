"""Unit tests for Stage 4 temporal domain validation rules."""

from __future__ import annotations

import pytest

from asl_translator.domain.temporal.errors import (
    DuplicateFrameIndexError,
    FeatureDimensionMismatchError,
    InconsistentFeatureSchemaError,
    InvalidSegmentBoundaryError,
    MonotonicityError,
    NonConsecutiveFrameIndexError,
    OverlappingSegmentsError,
    SequenceEmptyError,
    SignerPartitionOverlapError,
    SignerSequestrationError,
    TemporalValidationError,
)
from asl_translator.domain.temporal.models import (
    SignerSplitDefinition,
    TemporalFrameInput,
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
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark


def _create_dummy_hand(landmark_count: int = 21) -> NormalizedHand:
    landmarks = tuple(
        NormalizedLandmark(x=float(i), y=float(i), z=0.0) for i in range(landmark_count)
    )
    return NormalizedHand(landmarks=landmarks, handedness=Handedness.RIGHT)


def test_validate_temporal_frame_valid() -> None:
    """A well-formed frame must pass validation without error."""
    frame = TemporalFrameInput(
        frame_index=0,
        timestamp_ns=1000,
        delta_time_ms=0.0,
        is_hand_detected=True,
        landmark_confidence=0.95,
        hand=_create_dummy_hand(21),
        handedness=Handedness.RIGHT,
        feature_vector=tuple(0.1 for _ in range(111)),
        feature_schema_version="4.0.0",
    )
    validate_temporal_frame(frame)


def test_validate_temporal_frame_feature_dimension_validation() -> None:
    """Feature vectors must strictly match schema dimensionality requirements."""
    dummy_hand = _create_dummy_hand(21)

    # 111 dimensions + 4.0.0 -> valid
    f_valid = TemporalFrameInput(
        frame_index=0,
        timestamp_ns=1000,
        delta_time_ms=0.0,
        is_hand_detected=True,
        landmark_confidence=0.95,
        hand=dummy_hand,
        handedness=Handedness.RIGHT,
        feature_vector=tuple(0.1 for _ in range(111)),
        feature_schema_version="4.0.0",
    )
    validate_temporal_frame(f_valid)

    # 110 dimensions + 4.0.0 -> invalid
    f_under = TemporalFrameInput(
        frame_index=0,
        timestamp_ns=1000,
        delta_time_ms=0.0,
        is_hand_detected=True,
        landmark_confidence=0.95,
        hand=dummy_hand,
        handedness=Handedness.RIGHT,
        feature_vector=tuple(0.1 for _ in range(110)),
        feature_schema_version="4.0.0",
    )
    with pytest.raises(FeatureDimensionMismatchError, match="requires exactly 111 dimensions"):
        validate_temporal_frame(f_under)

    # 112 dimensions + 4.0.0 -> invalid
    f_over = TemporalFrameInput(
        frame_index=0,
        timestamp_ns=1000,
        delta_time_ms=0.0,
        is_hand_detected=True,
        landmark_confidence=0.95,
        hand=dummy_hand,
        handedness=Handedness.RIGHT,
        feature_vector=tuple(0.1 for _ in range(112)),
        feature_schema_version="4.0.0",
    )
    with pytest.raises(FeatureDimensionMismatchError, match="requires exactly 111 dimensions"):
        validate_temporal_frame(f_over)

    # Feature vector with missing schema -> invalid
    f_missing_schema = TemporalFrameInput(
        frame_index=0,
        timestamp_ns=1000,
        delta_time_ms=0.0,
        is_hand_detected=True,
        landmark_confidence=0.95,
        hand=dummy_hand,
        handedness=Handedness.RIGHT,
        feature_vector=tuple(0.1 for _ in range(111)),
        feature_schema_version=None,
    )
    with pytest.raises(TemporalValidationError, match="feature_schema_version must be non-empty"):
        validate_temporal_frame(f_missing_schema)


def test_validate_temporal_frame_missing_hand_rules() -> None:
    """When is_hand_detected is False, hand and feature_vector must be None."""
    # Hand provided when is_hand_detected is False -> Error
    f1 = TemporalFrameInput(
        frame_index=0,
        timestamp_ns=1000,
        delta_time_ms=0.0,
        is_hand_detected=False,
        landmark_confidence=0.0,
        hand=_create_dummy_hand(21),
    )
    with pytest.raises(TemporalValidationError, match="hand must be None"):
        validate_temporal_frame(f1)

    # Feature vector provided when is_hand_detected is False -> Error
    f2 = TemporalFrameInput(
        frame_index=0,
        timestamp_ns=1000,
        delta_time_ms=0.0,
        is_hand_detected=False,
        landmark_confidence=0.0,
        feature_vector=(0.1, 0.2),
        feature_schema_version="4.0.0",
    )
    with pytest.raises(TemporalValidationError, match="feature_vector must be None"):
        validate_temporal_frame(f2)


def test_validate_temporal_frame_invalid_attributes() -> None:
    """Negative values, out-of-range confidence, or wrong landmark count must fail."""
    with pytest.raises(TemporalValidationError, match="frame_index"):
        validate_temporal_frame(TemporalFrameInput(-1, 1000, 0.0, False, 0.0))
        validate_temporal_frame(TemporalFrameInput(-1, 1000, 0.0, False, 0.0))

    with pytest.raises(TemporalValidationError, match="timestamp_ns"):
        validate_temporal_frame(TemporalFrameInput(0, -1000, 0.0, False, 0.0))
        validate_temporal_frame(TemporalFrameInput(0, -1000, 0.0, False, 0.0))

    with pytest.raises(TemporalValidationError, match="delta_time_ms"):
        validate_temporal_frame(TemporalFrameInput(0, 1000, -1.0, False, 0.0))
        validate_temporal_frame(TemporalFrameInput(0, 1000, -1.0, False, 0.0))

    with pytest.raises(TemporalValidationError, match="landmark_confidence"):
        validate_temporal_frame(TemporalFrameInput(0, 1000, 0.0, False, 1.5))
        validate_temporal_frame(TemporalFrameInput(0, 1000, 0.0, False, 1.5))

    with pytest.raises(TemporalValidationError, match="21 landmarks"):
        validate_temporal_frame(
            TemporalFrameInput(
                frame_index=0,
                timestamp_ns=1000,
                delta_time_ms=0.0,
                is_hand_detected=True,
                landmark_confidence=0.9,
                hand=_create_dummy_hand(20),  # Incomplete hand
            )
        )


def test_validate_temporal_segment() -> None:
    """Segments must have ordered frame indices, ordered timestamps, and stay within bounds."""
    seg = TemporalSegment(
        segment_type=TemporalSegmentType.STEADY_STATE,
        label="A",
        start_frame=5,
        end_frame=15,
        start_timestamp_ns=500,
        end_timestamp_ns=1500,
    )
    validate_temporal_segment(seg, total_frames=20)

    # Inverted frames
    with pytest.raises(InvalidSegmentBoundaryError, match="cannot precede start_frame"):
        validate_temporal_segment(
            TemporalSegment(TemporalSegmentType.STEADY_STATE, 10, 5, 500, 1500)
        )

    # Inverted timestamps
    with pytest.raises(InvalidSegmentBoundaryError, match="cannot precede start_timestamp_ns"):
        validate_temporal_segment(
            TemporalSegment(TemporalSegmentType.STEADY_STATE, 5, 10, 1500, 500)
        )

    # Out of total_frames bounds
    with pytest.raises(InvalidSegmentBoundaryError, match="must be < total_frames"):
        validate_temporal_segment(seg, total_frames=10)


def test_validate_temporal_sequence_empty() -> None:
    """Empty sequence must raise SequenceEmptyError."""
    meta = TemporalSequenceMetadata("S1", "Sess1", "Seq1", 0)
    seq = TemporalSequence(meta, ())
    with pytest.raises(SequenceEmptyError):
        validate_temporal_sequence(seq)


def test_validate_temporal_sequence_duplicate_and_monotonicity() -> None:
    """Non-consecutive frame indices or non-monotonic timestamps must raise errors."""
    meta = TemporalSequenceMetadata(
        signer_id="S1",
        session_id="Sess1",
        sequence_id="Seq1",
        total_frames=2,
        start_timestamp_ns=1000,
        end_timestamp_ns=2000,
    )

    # Duplicate frame index
    f0 = TemporalFrameInput(0, 1000, 0.0, False, 0.0)
    f0_dup = TemporalFrameInput(0, 2000, 33.3, False, 0.0)
    with pytest.raises(DuplicateFrameIndexError):
        validate_temporal_sequence(TemporalSequence(meta, (f0, f0_dup)))

    # Frame index skipped (0 -> 2)
    f2 = TemporalFrameInput(2, 2000, 33.3, False, 0.0)
    with pytest.raises(NonConsecutiveFrameIndexError, match="frame_index non-consecutive"):
        validate_temporal_sequence(TemporalSequence(meta, (f0, f2)))

    # Frame index decreased (5 -> 0)
    meta_rev = TemporalSequenceMetadata(
        signer_id="S1",
        session_id="Sess1",
        sequence_id="Seq1",
        total_frames=2,
        start_timestamp_ns=1000,
        end_timestamp_ns=2000,
    )
    f_high = TemporalFrameInput(5, 1000, 0.0, False, 0.0)
    f_rev = TemporalFrameInput(0, 2000, 33.3, False, 0.0)
    with pytest.raises(NonConsecutiveFrameIndexError, match="frame_index non-consecutive"):
        validate_temporal_sequence(TemporalSequence(meta_rev, (f_high, f_rev)))

    # Timestamp decreased (f0=1000, f1=3000, f2=2000)
    meta_ts = TemporalSequenceMetadata(
        signer_id="S1",
        session_id="Sess1",
        sequence_id="Seq1",
        total_frames=3,
        start_timestamp_ns=1000,
        end_timestamp_ns=2000,
    )
    f_ts0 = TemporalFrameInput(0, 1000, 0.0, False, 0.0)
    f_ts1 = TemporalFrameInput(1, 3000, 33.3, False, 0.0)
    f_ts2 = TemporalFrameInput(2, 2000, 33.3, False, 0.0)
    with pytest.raises(MonotonicityError, match="timestamp_ns non-monotonic"):
        validate_temporal_sequence(TemporalSequence(meta_ts, (f_ts0, f_ts1, f_ts2)))


def test_validate_temporal_sequence_metadata_consistency() -> None:
    """Metadata fields must be strictly positive, non-empty, and match sequence boundaries."""
    f0 = TemporalFrameInput(0, 1000, 0.0, False, 0.0)
    f1 = TemporalFrameInput(1, 2000, 33.3, False, 0.0)

    # Empty signer_id
    with pytest.raises(TemporalValidationError, match="signer_id cannot be empty"):
        validate_temporal_sequence(
            TemporalSequence(
                TemporalSequenceMetadata(
                    "", "Sess1", "Seq1", 2, start_timestamp_ns=1000, end_timestamp_ns=2000
                ),
                (f0, f1),
            )
        )

    # Non-positive total_frames
    with pytest.raises(TemporalValidationError, match="must be strictly positive"):
        validate_temporal_sequence(
            TemporalSequence(
                TemporalSequenceMetadata(
                    "S1", "Sess1", "Seq1", 0, start_timestamp_ns=1000, end_timestamp_ns=2000
                ),
                (f0, f1),
            )
        )

    # Invalid FPS (<= 0)
    with pytest.raises(TemporalValidationError, match="fps must be strictly positive"):
        validate_temporal_sequence(
            TemporalSequence(
                TemporalSequenceMetadata(
                    "S1",
                    "Sess1",
                    "Seq1",
                    2,
                    fps=0.0,
                    start_timestamp_ns=1000,
                    end_timestamp_ns=2000,
                ),
                (f0, f1),
            )
        )

    # Timestamp start mismatch
    with pytest.raises(TemporalValidationError, match="metadata.start_timestamp_ns"):
        validate_temporal_sequence(
            TemporalSequence(
                TemporalSequenceMetadata(
                    "S1", "Sess1", "Seq1", 2, start_timestamp_ns=999, end_timestamp_ns=2000
                ),
                (f0, f1),
            )
        )

    # Timestamp end mismatch
    with pytest.raises(TemporalValidationError, match="metadata.end_timestamp_ns"):
        validate_temporal_sequence(
            TemporalSequence(
                TemporalSequenceMetadata(
                    "S1", "Sess1", "Seq1", 2, start_timestamp_ns=1000, end_timestamp_ns=2001
                ),
                (f0, f1),
            )
        )


def test_validate_temporal_sequence_segment_ordering_and_overlap() -> None:
    """Segments must be chronologically ordered and non-overlapping."""
    meta = TemporalSequenceMetadata(
        signer_id="S1",
        session_id="Sess1",
        sequence_id="Seq1",
        total_frames=51,
        fps=30.0,
        start_timestamp_ns=1000,
        end_timestamp_ns=1000 + 50 * 33_333_333,
    )
    frames = tuple(
        TemporalFrameInput(i, 1000 + i * 33_333_333, 33.33 if i > 0 else 0.0, False, 0.0)
        for i in range(51)
    )

    # Valid non-overlapping segments: A 0-20, TRANSITION 21-30, B 31-50
    seg_a = TemporalSegment(
        TemporalSegmentType.STEADY_STATE, 0, 20, 1000, 1000 + 20 * 33_333_333, label="A"
    )
    seg_trans = TemporalSegment(
        TemporalSegmentType.TRANSITION, 21, 30, 1000 + 21 * 33_333_333, 1000 + 30 * 33_333_333
    )
    seg_b = TemporalSegment(
        TemporalSegmentType.STEADY_STATE,
        31,
        50,
        1000 + 31 * 33_333_333,
        1000 + 50 * 33_333_333,
        label="B",
    )

    seq_valid = TemporalSequence(meta, frames, (seg_a, seg_trans, seg_b))
    validate_temporal_sequence(seq_valid)

    # Overlapping segments: A 0-20, TRANSITION 15-30 -> Must fail!
    seg_trans_overlap = TemporalSegment(
        TemporalSegmentType.TRANSITION, 15, 30, 1000 + 15 * 33_333_333, 1000 + 30 * 33_333_333
    )
    seq_overlap = TemporalSequence(meta, frames, (seg_a, seg_trans_overlap, seg_b))
    with pytest.raises(OverlappingSegmentsError, match="overlaps with previous segment"):
        validate_temporal_sequence(seq_overlap)

    # Out of order segments: TRANSITION 21-30 before A 0-20 -> Must fail!
    seq_out_of_order = TemporalSequence(meta, frames, (seg_trans, seg_a))
    with pytest.raises(OverlappingSegmentsError, match="out of chronological order"):
        validate_temporal_sequence(seq_out_of_order)


def test_validate_temporal_sequence_inconsistent_schema() -> None:
    """Mixed feature schemas within a sequence must raise InconsistentFeatureSchemaError."""
    meta = TemporalSequenceMetadata(
        signer_id="S1",
        session_id="Sess1",
        sequence_id="Seq1",
        total_frames=2,
        start_timestamp_ns=1000,
        end_timestamp_ns=2000,
    )
    dummy_hand = _create_dummy_hand(21)
    # Schema 4.0.0 uses 111-D, Schema 3.0.0 uses 107-D
    f0 = TemporalFrameInput(
        0,
        1000,
        0.0,
        True,
        0.9,
        dummy_hand,
        Handedness.RIGHT,
        tuple(0.1 for _ in range(111)),
        "4.0.0",
    )
    f1 = TemporalFrameInput(
        1,
        2000,
        33.3,
        True,
        0.9,
        dummy_hand,
        Handedness.RIGHT,
        tuple(0.1 for _ in range(107)),
        "3.0.0",
    )
    with pytest.raises(InconsistentFeatureSchemaError):
        validate_temporal_sequence(TemporalSequence(meta, (f0, f1)))


def test_validate_signer_split_disjointness_and_sequestration() -> None:
    """Signer split validator must catch partition overlap and sealed signer leakage."""
    # Overlapping train and validation
    with pytest.raises(SignerPartitionOverlapError, match="Train and Validation"):
        validate_signer_split(
            SignerSplitDefinition(
                train_signers=frozenset({"A", "B"}),
                val_signers=frozenset({"B", "C"}),
                test_signers=frozenset({"E"}),
                sealed_signers=frozenset({"E"}),
            )
        )

    # Sealed signer in train
    with pytest.raises(
        SignerSequestrationError, match="cannot be allocated to the Train partition"
    ):
        validate_signer_split(
            SignerSplitDefinition(
                train_signers=frozenset({"A", "D"}),
                val_signers=frozenset({"B"}),
                test_signers=frozenset({"E"}),
                sealed_signers=frozenset({"D"}),
            )
        )

    # Sealed signer in val
    with pytest.raises(
        SignerSequestrationError, match="cannot be allocated to the Validation partition"
    ):
        validate_signer_split(
            SignerSplitDefinition(
                train_signers=frozenset({"A"}),
                val_signers=frozenset({"D"}),
                test_signers=frozenset({"E"}),
                sealed_signers=frozenset({"D"}),
            )
        )

    # Sequence from sealed signer rejected
    seq_meta = TemporalSequenceMetadata(
        "D", "Sess1", "SeqD", 50, start_timestamp_ns=1000, end_timestamp_ns=2000
    )
    split_def = SignerSplitDefinition(
        train_signers=frozenset({"A"}),
        val_signers=frozenset({"B"}),
        test_signers=frozenset({"D"}),
        sealed_signers=frozenset({"D"}),
    )
    with pytest.raises(SignerSequestrationError, match="belongs to sealed signer 'D'"):
        validate_signer_split(split_def, sequences=[seq_meta])
