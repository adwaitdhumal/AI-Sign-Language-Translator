"""Unit tests for TemporalWindow domain entities, metadata, and validation.

Tests immutability, shape contracts, metadata consistency, and validation invariants.
"""

import pytest

from asl_translator.domain.temporal.errors import (
    InconsistentFeatureSchemaError,
    InvalidStrideError,
    InvalidWindowSizeError,
    MissingFeatureVectorError,
    NonConsecutiveFrameIndexError,
    TemporalDiscontinuityError,
    TemporalValidationError,
    WindowMissingHandPolicyError,
)
from asl_translator.domain.temporal.models import (
    MissingHandPolicy,
    TemporalFrameInput,
    TemporalFrameState,
    TemporalSegmentType,
    TemporalWindow,
    TemporalWindowConfig,
    TemporalWindowMetadata,
)
from asl_translator.domain.temporal.validation import (
    validate_temporal_window,
    validate_window_config,
)
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark


def _make_dummy_hand() -> NormalizedHand:
    return NormalizedHand(
        landmarks=tuple(NormalizedLandmark(x=0.5, y=0.5, z=0.0) for _ in range(21)),
        handedness=Handedness.RIGHT,
    )


def _make_frame(
    index: int,
    ts_ns: int,
    detected: bool = True,
    schema: str = "4.0.0",
    dim: int = 111,
) -> TemporalFrameInput:
    hand = _make_dummy_hand() if detected else None
    fv = tuple(0.05 * (j + 1) for j in range(dim)) if detected else None
    return TemporalFrameInput(
        frame_index=index,
        timestamp_ns=ts_ns,
        delta_time_ms=33.33 if index > 0 else 0.0,
        is_hand_detected=detected,
        landmark_confidence=0.95 if detected else 0.0,
        hand=hand,
        handedness=Handedness.RIGHT if detected else Handedness.UNKNOWN,
        feature_vector=fv,
        feature_schema_version=schema if detected else None,
        frame_state=TemporalFrameState.VALID if detected else TemporalFrameState.NO_HAND_DETECTED,
    )


def _build_valid_window(
    w: int = 12,
    schema: str = "4.0.0",
    dim: int = 111,
    start_idx: int = 0,
    base_ts: int = 1_000_000_000,
    step_ns: int = 33_333_333,
) -> TemporalWindow:
    frames = tuple(
        _make_frame(start_idx + i, base_ts + i * step_ns, detected=True, schema=schema, dim=dim)
        for i in range(w)
    )
    meta = TemporalWindowMetadata(
        window_id=f"seq01_w0000_{frames[0].frame_index}_{frames[-1].frame_index}",
        signer_id="Signer01",
        session_id="Sess01",
        sequence_id="Seq01",
        window_index=0,
        start_frame=frames[0].frame_index,
        end_frame=frames[-1].frame_index,
        start_timestamp_ns=frames[0].timestamp_ns,
        end_timestamp_ns=frames[-1].timestamp_ns,
        window_size=w,
        stride=1,
        feature_schema_version=schema,
        feature_dimension=dim,
        primary_label="A",
        primary_segment_type=TemporalSegmentType.STEADY_STATE,
        is_transition_window=False,
        missing_hand_count=0,
    )
    return TemporalWindow(metadata=meta, frames=frames)


def test_window_config_validation() -> None:
    """TemporalWindowConfig parameters must satisfy structural domain boundaries."""
    # Valid default
    cfg = TemporalWindowConfig()
    validate_window_config(cfg)
    assert cfg.window_size == 12
    assert cfg.stride == 1

    # W <= 0
    with pytest.raises(InvalidWindowSizeError, match="window_size W must be strictly positive"):
        validate_window_config(TemporalWindowConfig(window_size=0))
    with pytest.raises(InvalidWindowSizeError, match="window_size W must be strictly positive"):
        validate_window_config(TemporalWindowConfig(window_size=-5))

    # S <= 0
    with pytest.raises(InvalidStrideError, match="stride S must be strictly positive"):
        validate_window_config(TemporalWindowConfig(stride=0))

    # max_missing_hands < 0 or > W
    with pytest.raises(TemporalValidationError, match="max_missing_hands must be >= 0"):
        validate_window_config(TemporalWindowConfig(max_missing_hands=-1))
    with pytest.raises(TemporalValidationError, match="cannot exceed window_size"):
        validate_window_config(TemporalWindowConfig(window_size=8, max_missing_hands=9))

    # max_gap_duration_ms <= 0
    with pytest.raises(
        TemporalValidationError, match="max_gap_duration_ms must be strictly positive"
    ):
        validate_window_config(TemporalWindowConfig(max_gap_duration_ms=0.0))


def test_temporal_window_properties_and_duration() -> None:
    """TemporalWindow properties must correctly compute frame count, span, and duration."""
    window = _build_valid_window(w=12)
    assert window.frame_count == 12
    assert window.feature_dimension == 111
    # Duration in ms: (11 * 33_333_333) / 1e6 ~= 366.66 ms
    expected_duration = (
        window.frames[-1].timestamp_ns - window.frames[0].timestamp_ns
    ) / 1_000_000.0
    assert pytest.approx(window.duration_ms, rel=1e-4) == expected_duration
    assert pytest.approx(window.temporal_span_ms, rel=1e-4) == expected_duration


def test_to_feature_matrix_exact_shape_and_values() -> None:
    """to_feature_matrix must extract an exact [W, feature_dim] tuple of tuples."""
    window = _build_valid_window(w=12, dim=111)
    matrix = window.to_feature_matrix()
    assert len(matrix) == 12
    for row in matrix:
        assert isinstance(row, tuple)
        assert len(row) == 111
        assert row[0] == 0.05


def test_to_feature_matrix_missing_hand_handling() -> None:
    """Missing feature vectors must raise MissingFeatureVectorError unless pad_missing=True."""
    frames = [
        _make_frame(i, 1_000_000_000 + i * 33_333_333, detected=(i != 2)) for i in range(8)
    ]
    frames = [_make_frame(i, 1_000_000_000 + i * 33_333_333, detected=(i != 2)) for i in range(8)]
    meta = TemporalWindowMetadata(
        window_id="test_w",
        signer_id="Signer01",
        session_id="Sess01",
        sequence_id="Seq01",
        window_index=0,
        start_frame=0,
        end_frame=7,
        start_timestamp_ns=frames[0].timestamp_ns,
        end_timestamp_ns=frames[-1].timestamp_ns,
        window_size=8,
        stride=1,
        feature_schema_version="4.0.0",
        feature_dimension=111,
        missing_hand_count=1,
    )
    window = TemporalWindow(metadata=meta, frames=tuple(frames))

    # Without padding -> must raise
    with pytest.raises(MissingFeatureVectorError, match="has no feature vector"):
        window.to_feature_matrix(pad_missing=False)

    # With padding -> fills with 0.0
    padded_matrix = window.to_feature_matrix(pad_missing=True, pad_value=0.0)
    assert len(padded_matrix) == 8
    assert padded_matrix[2] == tuple(0.0 for _ in range(111))
    assert padded_matrix[0] != padded_matrix[2]


def test_validate_temporal_window_success() -> None:
    """A structurally conformant window must validate with zero errors."""
    window_w8 = _build_valid_window(w=8)
    validate_temporal_window(window_w8)

    window_w12 = _build_valid_window(w=12)
    validate_temporal_window(window_w12)


def test_validate_temporal_window_frame_count_mismatch() -> None:
    """Mismatch between frame count and metadata window_size must fail."""
    valid_window = _build_valid_window(w=12)
    # Tamper with frame count (only 11 frames)
    tampered = TemporalWindow(metadata=valid_window.metadata, frames=valid_window.frames[:11])
    with pytest.raises(InvalidWindowSizeError, match="Window frame count"):
        validate_temporal_window(tampered)


def test_validate_temporal_window_metadata_boundary_mismatch() -> None:
    """Metadata start/end frame indices or timestamps mismatching frames must fail."""
    valid = _build_valid_window(w=8)
    bad_meta = TemporalWindowMetadata(
        window_id="w_bad",
        signer_id="S1",
        session_id="S1",
        sequence_id="Seq1",
        window_index=0,
        start_frame=999,  # Mismatched!
        end_frame=valid.frames[-1].frame_index,
        start_timestamp_ns=valid.frames[0].timestamp_ns,
        end_timestamp_ns=valid.frames[-1].timestamp_ns,
        window_size=8,
        stride=1,
        feature_schema_version="4.0.0",
        feature_dimension=111,
    )
    with pytest.raises(TemporalValidationError, match="Metadata start_frame"):
        validate_temporal_window(TemporalWindow(metadata=bad_meta, frames=valid.frames))


def test_validate_temporal_window_non_consecutive_indices() -> None:
    """Skipped frame indices within a window must raise NonConsecutiveFrameIndexError."""
    frames = (
        _make_frame(0, 1000),
        _make_frame(1, 2000),
        _make_frame(3, 3000),  # Skipped index 2
        _make_frame(4, 4000),
    )
    meta = TemporalWindowMetadata(
        window_id="w_skip",
        signer_id="S1",
        session_id="S1",
        sequence_id="Seq1",
        window_index=0,
        start_frame=0,
        end_frame=4,
        start_timestamp_ns=1000,
        end_timestamp_ns=4000,
        window_size=4,
        stride=1,
        feature_schema_version="4.0.0",
        feature_dimension=111,
    )
    with pytest.raises(NonConsecutiveFrameIndexError, match="Non-consecutive frame_index"):
        validate_temporal_window(TemporalWindow(metadata=meta, frames=frames))


def test_validate_temporal_window_gap_discontinuity() -> None:
    """A gap between consecutive frames exceeding max_gap_duration_ms must raise error."""
    # 250ms gap between frame 1 and 2 (> 200ms threshold)
    frames = (
        _make_frame(0, 1_000_000_000),
        _make_frame(1, 1_033_333_333),
        _make_frame(2, 1_283_333_333),  # 250 ms jump!
        _make_frame(3, 1_316_666_666),
    )
    meta = TemporalWindowMetadata(
        window_id="w_gap",
        signer_id="S1",
        session_id="S1",
        sequence_id="Seq1",
        window_index=0,
        start_frame=0,
        end_frame=3,
        start_timestamp_ns=1_000_000_000,
        end_timestamp_ns=1_316_666_666,
        window_size=4,
        stride=1,
        feature_schema_version="4.0.0",
        feature_dimension=111,
    )
    with pytest.raises(TemporalDiscontinuityError, match="Temporal gap of 250.00 ms"):
        validate_temporal_window(
            TemporalWindow(metadata=meta, frames=frames),
            config=TemporalWindowConfig(window_size=4, max_gap_duration_ms=200.0),
        )


def test_validate_temporal_window_inconsistent_schema() -> None:
    """Mixed feature schema versions within a window must fail."""
    frames = (
        _make_frame(0, 1000, schema="4.0.0", dim=111),
        _make_frame(1, 2000, schema="3.0.0", dim=107),
    )
    meta = TemporalWindowMetadata(
        window_id="w_mix",
        signer_id="S1",
        session_id="S1",
        sequence_id="Seq1",
        window_index=0,
        start_frame=0,
        end_frame=1,
        start_timestamp_ns=1000,
        end_timestamp_ns=2000,
        window_size=2,
        stride=1,
        feature_schema_version="4.0.0",
        feature_dimension=111,
    )
    with pytest.raises(InconsistentFeatureSchemaError, match="Mixed feature schemas"):
        validate_temporal_window(TemporalWindow(metadata=meta, frames=frames))


def test_validate_temporal_window_missing_hand_policy_violation() -> None:
    """Missing hand frames exceeding max_missing_hands must raise WindowMissingHandPolicyError."""
    frames = (
        _make_frame(0, 1000, detected=True),
        _make_frame(1, 2000, detected=False),  # missing hand
        _make_frame(2, 3000, detected=True),
    )
    meta = TemporalWindowMetadata(
        window_id="w_miss",
        signer_id="S1",
        session_id="S1",
        sequence_id="Seq1",
        window_index=0,
        start_frame=0,
        end_frame=2,
        start_timestamp_ns=1000,
        end_timestamp_ns=3000,
        window_size=3,
        stride=1,
        feature_schema_version="4.0.0",
        feature_dimension=111,
        missing_hand_count=1,
    )
    cfg = TemporalWindowConfig(window_size=3, max_missing_hands=0)
    with pytest.raises(WindowMissingHandPolicyError, match="exceeding configured maximum of 0"):
        validate_temporal_window(TemporalWindow(metadata=meta, frames=frames), config=cfg)


def test_validate_temporal_window_missing_hand_allow_policy() -> None:
    """MissingHandPolicy.ALLOW permits valid window containing missing-hand frames."""
    frames = (
        _make_frame(0, 1000, detected=True),
        _make_frame(1, 2000, detected=False),  # missing hand
        _make_frame(2, 3000, detected=True),
    )
    meta = TemporalWindowMetadata(
        window_id="w_allow",
        signer_id="S1",
        session_id="S1",
        sequence_id="Seq1",
        window_index=0,
        start_frame=0,
        end_frame=2,
        start_timestamp_ns=1000,
        end_timestamp_ns=3000,
        window_size=3,
        stride=1,
        feature_schema_version="4.0.0",
        feature_dimension=111,
        missing_hand_count=1,
    )
    window = TemporalWindow(metadata=meta, frames=frames)

    # 1. Validates cleanly with explicit ALLOW policy even if max_missing_hands=0
    cfg_allow = TemporalWindowConfig(
        window_size=3,
        max_missing_hands=0,
        missing_hand_policy=MissingHandPolicy.ALLOW,
    )
    validate_temporal_window(window, config=cfg_allow)

    # 2. Standalone validation without config also validates cleanly
    validate_temporal_window(window)

    # 3. But strictly raises when using REJECT policy
    cfg_reject = TemporalWindowConfig(
        window_size=3,
        max_missing_hands=0,
        missing_hand_policy=MissingHandPolicy.REJECT,
    )
    with pytest.raises(WindowMissingHandPolicyError, match="exceeding configured maximum of 0"):
        validate_temporal_window(window, config=cfg_reject)
