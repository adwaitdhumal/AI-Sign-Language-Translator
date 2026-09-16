"""Unit tests for TemporalWindowBuilder.

Tests deterministic window construction, custom W and stride, boundary rules,
gap handling, trailing incomplete windows, and missing hand policies.
"""

import pytest

from asl_translator.domain.temporal.builder import TemporalWindowBuilder
from asl_translator.domain.temporal.errors import (
    IncompleteWindowError,
    MissingFeatureVectorError,
    WindowMissingHandPolicyError,
)
from asl_translator.domain.temporal.models import (
    MissingHandPolicy,
    TemporalFrameInput,
    TemporalFrameState,
    TemporalSegment,
    TemporalSegmentType,
    TemporalSequence,
    TemporalSequenceMetadata,
    TemporalWindowConfig,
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
    fv = tuple(0.01 * (j + 1) for j in range(dim)) if detected else None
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


def _build_sequence(
    num_frames: int,
    signer: str = "Signer01",
    seq_id: str = "seq_test_01",
    schema: str = "4.0.0",
    dim: int = 111,
    step_ns: int = 33_333_333,
    missing_indices: set[int] | None = None,
    segments: tuple[TemporalSegment, ...] = (),
) -> TemporalSequence:
    missing = missing_indices or set()
    frames = tuple(
        _make_frame(
            i,
            1_000_000_000 + i * step_ns,
            detected=(i not in missing),
            schema=schema,
            dim=dim,
        )
        for i in range(num_frames)
    )
    meta = TemporalSequenceMetadata(
        signer_id=signer,
        session_id="Sess01",
        sequence_id=seq_id,
        total_frames=num_frames,
        fps=30.0,
        start_timestamp_ns=frames[0].timestamp_ns if frames else 0,
        end_timestamp_ns=frames[-1].timestamp_ns if frames else 0,
    )
    return TemporalSequence(metadata=meta, frames=frames, segments=segments)


def test_build_windows_w8_and_w12() -> None:
    """Builder must construct valid windows of specified architectural sizes W=8 and W=12."""
    seq = _build_sequence(num_frames=20)

    # W=8, S=1: (20 - 8) / 1 + 1 = 13 windows
    b_w8 = TemporalWindowBuilder(TemporalWindowConfig(window_size=8, stride=1))
    windows_w8 = b_w8.build_windows(seq)
    assert len(windows_w8) == 13
    assert all(w.frame_count == 8 for w in windows_w8)
    assert all(w.metadata.window_size == 8 for w in windows_w8)
    assert windows_w8[0].metadata.start_frame == 0
    assert windows_w8[0].metadata.end_frame == 7

    # W=12, S=1: (20 - 12) / 1 + 1 = 9 windows
    b_w12 = TemporalWindowBuilder(TemporalWindowConfig(window_size=12, stride=1))
    windows_w12 = b_w12.build_windows(seq)
    assert len(windows_w12) == 9
    assert all(w.frame_count == 12 for w in windows_w12)
    assert all(w.metadata.window_size == 12 for w in windows_w12)
    assert windows_w12[0].metadata.start_frame == 0
    assert windows_w12[0].metadata.end_frame == 11


def test_build_windows_custom_w_and_stride() -> None:
    """Builder must support arbitrary positive W and stride S."""
    seq = _build_sequence(num_frames=25)

    # W=5, S=2: Starts at 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20. Total 11 windows.
    builder = TemporalWindowBuilder(TemporalWindowConfig(window_size=5, stride=2))
    windows = builder.build_windows(seq)
    assert len(windows) == 11
    for idx, w in enumerate(windows):
        expected_start = idx * 2
        assert w.metadata.start_frame == expected_start
        assert w.metadata.end_frame == expected_start + 4
        assert w.frame_count == 5

    # W=10, S=5: Starts at 0, 5, 10, 15. Total 4 windows.
    builder_s5 = TemporalWindowBuilder(TemporalWindowConfig(window_size=10, stride=5))
    windows_s5 = builder_s5.build_windows(seq)
    assert len(windows_s5) == 4
    assert [w.metadata.start_frame for w in windows_s5] == [0, 5, 10, 15]


def test_build_windows_exact_shape_and_frame_indices() -> None:
    """Extracted feature matrices must have shape [W, feature_dim] with exact matching indices."""
    seq = _build_sequence(num_frames=15, dim=111)
    builder = TemporalWindowBuilder(TemporalWindowConfig(window_size=8, stride=2))
    windows = builder.build_windows(seq)

    for w in windows:
        mat = w.to_feature_matrix()
        assert len(mat) == 8
        for row in mat:
            assert len(row) == 111
        # Check frame indices inside window match metadata
        assert [f.frame_index for f in w.frames] == list(
            range(w.metadata.start_frame, w.metadata.end_frame + 1)
        )


def test_build_windows_input_shorter_than_w() -> None:
    """Input sequence shorter than W must drop windows or raise error per policy."""
    seq_short = _build_sequence(num_frames=7)

    # Default policy: drop_incomplete_windows=True -> returns empty list
    b_drop = TemporalWindowBuilder(
        TemporalWindowConfig(window_size=12, drop_incomplete_windows=True)
    )
    assert b_drop.build_windows(seq_short) == []

    # Strict policy: drop_incomplete_windows=False -> raises IncompleteWindowError
    b_strict = TemporalWindowBuilder(
        TemporalWindowConfig(window_size=12, drop_incomplete_windows=False)
    )
    with pytest.raises(IncompleteWindowError, match="fewer than required window_size W=12"):
        b_strict.build_windows(seq_short)


def test_build_windows_input_exactly_w_and_w_plus_one() -> None:
    """Input of exactly W frames emits 1 window; W+1 emits 2 windows with S=1."""
    seq_w = _build_sequence(num_frames=10)
    b = TemporalWindowBuilder(TemporalWindowConfig(window_size=10, stride=1))
    wins_w = b.build_windows(seq_w)
    assert len(wins_w) == 1
    assert wins_w[0].metadata.start_frame == 0
    assert wins_w[0].metadata.end_frame == 9

    seq_w1 = _build_sequence(num_frames=11)
    wins_w1 = b.build_windows(seq_w1)
    assert len(wins_w1) == 2
    assert wins_w1[0].metadata.start_frame == 0
    assert wins_w1[1].metadata.start_frame == 1


def test_build_windows_trailing_incomplete_window_policy() -> None:
    """Trailing frames (< W) must raise under strict policy and be dropped under default policy."""
    # 15 frames, W=10, S=10:
    # Window 0: frames 0..9
    # Trailing frames: 10..14 (5 frames < W)
    seq = _build_sequence(num_frames=15)

    # Drop trailing
    b_drop = TemporalWindowBuilder(
        TemporalWindowConfig(window_size=10, stride=10, drop_incomplete_windows=True)
    )
    wins_drop = b_drop.build_windows(seq)
    assert len(wins_drop) == 1

    # Strict error on trailing
    b_strict = TemporalWindowBuilder(
        TemporalWindowConfig(window_size=10, stride=10, drop_incomplete_windows=False)
    )
    with pytest.raises(IncompleteWindowError, match="Trailing incomplete window of 5 frames"):
        b_strict.build_windows(seq)


def test_build_windows_gap_discontinuity_splits_windows() -> None:
    """A temporal gap (> 200 ms) must prevent windows from spanning across the discontinuity."""
    # Construct sequence with a 300 ms gap between frame 5 and 6
    frames = []
    ts = 1_000_000_000
    for i in range(15):
        if i == 6:
            ts += 300_000_000  # 300 ms jump!
        else:
            ts += 33_333_333
        frames.append(_make_frame(i, ts))

    meta = TemporalSequenceMetadata(
        signer_id="Signer01",
        session_id="Sess01",
        sequence_id="seq_gap",
        total_frames=15,
        fps=30.0,
        start_timestamp_ns=frames[0].timestamp_ns,
        end_timestamp_ns=frames[-1].timestamp_ns,
    )
    seq_with_gap = TemporalSequence(metadata=meta, frames=tuple(frames))

    # With W=5, S=1: any window spanning frames 5 and 6 must be skipped
    builder = TemporalWindowBuilder(
        TemporalWindowConfig(window_size=5, stride=1, max_gap_duration_ms=200.0)
    )
    windows = builder.build_windows(seq_with_gap)

    # Verify no window contains both frame 5 and frame 6
    for w in windows:
        frame_indices = {f.frame_index for f in w.frames}
        assert not ({5, 6} <= frame_indices), f"Window {w.metadata.window_id} spanned across gap!"


def test_build_windows_missing_hand_policies() -> None:
    """Builder must enforce SKIP_WINDOW, REJECT, and ALLOW missing-hand policies."""
    # Missing hand at frame index 3
    seq = _build_sequence(num_frames=10, missing_indices={3})

    # Policy 1: SKIP_WINDOW (default max_missing_hands=0)
    # W=4, S=1: Windows covering index 3 (starts 0, 1, 2, 3) will be skipped.
    b_skip = TemporalWindowBuilder(
        TemporalWindowConfig(
            window_size=4,
            stride=1,
            max_missing_hands=0,
            missing_hand_policy=MissingHandPolicy.SKIP_WINDOW,
        )
    )
    wins_skip = b_skip.build_windows(seq)
    for w in wins_skip:
        assert 3 not in [f.frame_index for f in w.frames]

    # Policy 2: REJECT
    b_reject = TemporalWindowBuilder(
        TemporalWindowConfig(
            window_size=4,
            stride=1,
            max_missing_hands=0,
            missing_hand_policy=MissingHandPolicy.REJECT,
        )
    )
    with pytest.raises(WindowMissingHandPolicyError, match="exceeding maximum of 0"):
        b_reject.build_windows(seq)

    # Policy 3: ALLOW (with max_missing_hands >= 1)
    b_allow = TemporalWindowBuilder(
        TemporalWindowConfig(
            window_size=4,
            stride=1,
            max_missing_hands=1,
            missing_hand_policy=MissingHandPolicy.ALLOW,
        )
    )
    wins_allow = b_allow.build_windows(seq)
    # Windows covering frame 3 should have missing_hand_count == 1
    wins_with_missing = [w for w in wins_allow if w.metadata.missing_hand_count == 1]
    assert len(wins_with_missing) > 0


def test_build_windows_allow_missing_hand_semantics() -> None:
    """MissingHandPolicy.ALLOW emits valid windows, tracks counts, and prohibits silent fabrication.

    Verifies:
    1. ALLOW constructs structurally valid windows even when missing_hands > max_missing_hands.
    2. metadata.missing_hand_count accurately reflects the number of missing-hand frames.
    3. Missing frames retain feature_vector=None and is_hand_detected=False (zero fabrication).
    4. to_feature_matrix() strictly raises MissingFeatureVectorError by default (not model-ready).
    5. to_feature_matrix(pad_missing=True) succeeds when explicit padding is supplied.
    """
    seq = _build_sequence(num_frames=10, missing_indices={3})

    # Configure with max_missing_hands=0 and ALLOW: window is emitted despite missing_hands > 0
    config = TemporalWindowConfig(
        window_size=4,
        stride=1,
        max_missing_hands=0,
        missing_hand_policy=MissingHandPolicy.ALLOW,
    )
    builder = TemporalWindowBuilder(config)
    windows = builder.build_windows(seq)

    # 10 frames with W=4, S=1 emits (10 - 4)/1 + 1 = 7 windows
    assert len(windows) == 7

    for w in windows:
        frame_indices = [f.frame_index for f in w.frames]
        if 3 in frame_indices:
            # Contains missing hand frame
            assert w.metadata.missing_hand_count == 1
            missing_pos = frame_indices.index(3)
            missing_frame = w.frames[missing_pos]

            # Invariant: NO silent fabrication of synthetic or zero vectors
            assert missing_frame.is_hand_detected is False
            assert missing_frame.hand is None
            assert missing_frame.feature_vector is None

            # Invariant: to_feature_matrix() strictly raises unless explicit padding is requested
            with pytest.raises(MissingFeatureVectorError, match="has no feature vector"):
                w.to_feature_matrix(pad_missing=False)

            # Invariant: explicit padding succeeds and fills with exact pad_value
            padded = w.to_feature_matrix(pad_missing=True, pad_value=0.0)
            assert len(padded) == 4
            assert padded[missing_pos] == tuple(0.0 for _ in range(111))
            # Non-missing positions retain authentic geometric features
            for pos, row in enumerate(padded):
                if pos != missing_pos:
                    assert row != tuple(0.0 for _ in range(111))
        else:
            # Does not contain missing hand frame
            assert w.metadata.missing_hand_count == 0
            matrix = w.to_feature_matrix(pad_missing=False)
            assert len(matrix) == 4
            for row in matrix:
                assert len(row) == 111


def test_build_windows_boundary_crossing_policy() -> None:
    """Builder must respect allow_cross_segment_boundaries policy."""
    # Clip with two segments:
    # Segment A: frames 0..9 (STEADY_STATE 'A')
    # Segment B: frames 10..19 (STEADY_STATE 'B')
    seg_a = TemporalSegment(
        segment_type=TemporalSegmentType.STEADY_STATE,
        label="A",
        start_frame=0,
        end_frame=9,
        start_timestamp_ns=1_000_000_000,
        end_timestamp_ns=1_000_000_000 + 9 * 33_333_333,
    )
    seg_b = TemporalSegment(
        segment_type=TemporalSegmentType.STEADY_STATE,
        label="B",
        start_frame=10,
        end_frame=19,
        start_timestamp_ns=1_000_000_000 + 10 * 33_333_333,
        end_timestamp_ns=1_000_000_000 + 19 * 33_333_333,
    )
    seq = _build_sequence(num_frames=20, segments=(seg_a, seg_b))

    # Case A: Disallow crossing segment boundaries
    b_disallow = TemporalWindowBuilder(
        TemporalWindowConfig(window_size=6, stride=1, allow_cross_segment_boundaries=False)
    )
    wins_disallow = b_disallow.build_windows(seq)
    for w in wins_disallow:
        indices = [f.frame_index for f in w.frames]
        # Must be either all <= 9 or all >= 10
        assert all(i <= 9 for i in indices) or all(i >= 10 for i in indices)
        assert w.metadata.is_transition_window is False

    # Case B: Allow crossing segment boundaries
    b_allow = TemporalWindowBuilder(
        TemporalWindowConfig(window_size=6, stride=1, allow_cross_segment_boundaries=True)
    )
    wins_allow = b_allow.build_windows(seq)
    # Some windows will span across frames 9 and 10
    cross_windows = [
        w for w in wins_allow if w.metadata.start_frame <= 9 and w.metadata.end_frame >= 10
    ]
    assert len(cross_windows) > 0
    for w in cross_windows:
        assert w.metadata.is_transition_window is True


def test_build_windows_deterministic_repeated_construction() -> None:
    """Repeated calls with identical sequence/config must produce identical windows."""
    seq = _build_sequence(num_frames=20)
    builder = TemporalWindowBuilder(TemporalWindowConfig(window_size=8, stride=2))

    run1 = builder.build_windows(seq)
    run2 = builder.build_windows(seq)

    assert len(run1) == len(run2)
    for w1, w2 in zip(run1, run2, strict=True):
        assert w1.metadata == w2.metadata
        assert w1.to_feature_matrix() == w2.to_feature_matrix()
