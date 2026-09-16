"""Unit tests for TemporalRepresentationPort implementations.

Tests FeatureVectorTemporalRepresentation ([W, 111]) and LandmarkTemporalRepresentation ([W, 63]):
1. Representation interface compliance
2. Deterministic conversion
3. Exact W and D preservation
4. Strict missing-hand rejection (no silent padding/fabrication)
5. Schema preservation and mixed-schema rejection
6. Malformed dimension rejection
7. Signer D permanent sequestration
"""

import pytest

from asl_translator.application.services.temporal_representation import (
    FeatureVectorTemporalRepresentation,
    LandmarkTemporalRepresentation,
)
from asl_translator.domain.temporal.errors import (
    IncompatibleRepresentationError,
    MalformedFeatureDimensionError,
    SignerSequestrationError,
    UnresolvedMissingHandError,
)
from asl_translator.domain.temporal.models import (
    SignerSplitDefinition,
    TemporalFrameInput,
    TemporalFrameState,
    TemporalWindow,
    TemporalWindowMetadata,
)
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark


def _make_dummy_hand(num_landmarks: int = 21) -> NormalizedHand:
    return NormalizedHand(
        landmarks=tuple(
            NormalizedLandmark(x=float(i) * 0.04, y=float(i) * 0.03, z=float(i) * 0.01)
            for i in range(num_landmarks)
        ),
        handedness=Handedness.RIGHT,
    )


def _make_frame(
    index: int,
    ts_ns: int,
    detected: bool = True,
    schema: str = "4.0.0",
    dim: int = 111,
    landmark_count: int = 21,
) -> TemporalFrameInput:
    hand = _make_dummy_hand(landmark_count) if detected else None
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


def _build_window(
    w: int = 12,
    dim: int = 111,
    schema: str = "4.0.0",
    signer: str = "Signer01",
    missing_indices: set[int] | None = None,
    landmark_count: int = 21,
) -> TemporalWindow:
    missing = missing_indices or set()
    frames = tuple(
        _make_frame(
            i,
            1_000_000_000 + i * 33_333_333,
            detected=(i not in missing),
            schema=schema,
            dim=dim,
            landmark_count=landmark_count,
        )
        for i in range(w)
    )
    meta = TemporalWindowMetadata(
        window_id=f"seq01_w0000_{frames[0].frame_index}_{frames[-1].frame_index}",
        signer_id=signer,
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
        missing_hand_count=len(missing),
    )
    return TemporalWindow(metadata=meta, frames=frames)


# ---------------------------------------------------------------------------
# 1. FeatureVectorTemporalRepresentation Tests
# ---------------------------------------------------------------------------


def test_feature_vector_representation_w_and_d_preservation() -> None:
    """FeatureVectorTemporalRepresentation must preserve W and D=111 for schema 4.0.0."""
    rep = FeatureVectorTemporalRepresentation()

    # W = 8
    win_w8 = _build_window(w=8, dim=111)
    inp_w8 = rep.transform(win_w8)
    assert inp_w8.shape == (8, 111)
    assert inp_w8.window_size == 8
    assert inp_w8.feature_dimension == 111
    assert inp_w8.representation_name == "feature_vector_v4"
    assert inp_w8.feature_schema_version == "4.0.0"

    # W = 12
    win_w12 = _build_window(w=12, dim=111)
    inp_w12 = rep.transform(win_w12)
    assert inp_w12.shape == (12, 111)
    assert inp_w12.window_size == 12
    assert inp_w12.feature_dimension == 111


def test_feature_vector_representation_deterministic_and_ordering() -> None:
    """Transformation must be strictly deterministic and preserve chronological frame order."""
    rep = FeatureVectorTemporalRepresentation()
    window = _build_window(w=10, dim=111)

    t1 = rep.transform(window)
    t2 = rep.transform(window)

    assert t1 == t2
    assert t1.features == t2.features

    # Verify frame ordering
    for k in range(10):
        expected_fv = window.frames[k].feature_vector
        assert t1.features[k] == expected_fv


def test_feature_vector_representation_unresolved_missing_hand_rejection() -> None:
    """Windows with missing-hand frames under ALLOW must raise UnresolvedMissingHandError."""
    rep = FeatureVectorTemporalRepresentation()
    # Window with missing hand at index 2 (has missing_hand_count=1)
    window_missing = _build_window(w=8, missing_indices={2})
    assert window_missing.metadata.missing_hand_count == 1

    with pytest.raises(UnresolvedMissingHandError, match="has missing hand tracking"):
        rep.transform(window_missing)


def test_feature_vector_representation_no_silent_padding() -> None:
    """Verifies that no silent zero-padding or synthetic feature vectors are fabricated."""
    rep = FeatureVectorTemporalRepresentation()
    window_missing = _build_window(w=8, missing_indices={3})

    # The missing frame has feature_vector=None
    assert window_missing.frames[3].feature_vector is None
    assert window_missing.frames[3].is_hand_detected is False

    # Attempting to transform strictly raises; never emits synthetic 0.0 values
    with pytest.raises(UnresolvedMissingHandError):
        rep.transform(window_missing)


def test_feature_vector_representation_incompatible_schema_rejection() -> None:
    """Frames presenting an unexpected schema version must raise IncompatibleRepresentationError."""
    rep = FeatureVectorTemporalRepresentation(target_feature_schema="4.0.0")
    # Window built with schema 3.0.0
    win_v3 = _build_window(w=8, dim=107, schema="3.0.0")

    with pytest.raises(IncompatibleRepresentationError, match="incompatible with expected '4.0.0'"):
        rep.transform(win_v3)


def test_feature_vector_representation_malformed_dimension_rejection() -> None:
    """Frames with feature vector dimension != expected raise MalformedFeatureDimensionError."""
    rep = FeatureVectorTemporalRepresentation(
        target_feature_schema="4.0.0", expected_feature_dimension=111
    )
    # Window with dim=100 (malformed)
    win_bad_dim = _build_window(w=8, dim=100, schema="4.0.0")

    with pytest.raises(MalformedFeatureDimensionError, match="feature dimension 100, expected 111"):
        rep.transform(win_bad_dim)


def test_feature_vector_representation_sealed_signer_d_blocked() -> None:
    """FeatureVectorTemporalRepresentation must enforce split_def sealed-signer invariant."""
    # 1. Default SignerSplitDefinition seals Signer D
    rep = FeatureVectorTemporalRepresentation()
    win_d = _build_window(w=8, signer="D")
    with pytest.raises(SignerSequestrationError, match="belongs to sealed signer 'D'"):
        rep.transform(win_d)

    # 2. Custom SignerSplitDefinition seals configured signers (e.g. SealedSignerX)
    custom_split = SignerSplitDefinition(sealed_signers=frozenset({"SealedSignerX"}))
    rep_custom = FeatureVectorTemporalRepresentation(split_def=custom_split)
    win_custom = _build_window(w=8, signer="SealedSignerX")
    with pytest.raises(SignerSequestrationError, match="belongs to sealed signer 'SealedSignerX'"):
        rep_custom.transform(win_custom)

    # 3. Under custom split that does NOT seal D, D is permitted (proves NO hardcoded 'D')
    transformed_d = rep_custom.transform(win_d)
    assert transformed_d.signer_id == "D"

    # 4. Non-sealed signer passes default representation transform
    win_valid = _build_window(w=8, signer="Signer01")
    transformed_valid = rep.transform(win_valid)
    assert transformed_valid.signer_id == "Signer01"


# ---------------------------------------------------------------------------
# 2. LandmarkTemporalRepresentation Tests
# ---------------------------------------------------------------------------


def test_landmark_representation_w_and_d_preservation() -> None:
    """LandmarkTemporalRepresentation must output [W, 63] preserving 21 landmarks * 3 coords."""
    rep = LandmarkTemporalRepresentation()

    win_w8 = _build_window(w=8)
    inp_w8 = rep.transform(win_w8)
    assert inp_w8.shape == (8, 63)
    assert inp_w8.window_size == 8
    assert inp_w8.feature_dimension == 63
    assert inp_w8.representation_name == "raw_landmarks"
    assert inp_w8.feature_schema_version is None

    # Verify first frame coords
    first_frame = win_w8.frames[0]
    expected_first_coords = []
    assert first_frame.hand is not None
    for lm in first_frame.hand.landmarks:
        expected_first_coords.extend([lm.x, lm.y, lm.z])
    assert inp_w8.features[0] == tuple(expected_first_coords)


def test_landmark_representation_deterministic_and_ordering() -> None:
    """Landmark transformation must be deterministic and preserve frame ordering."""
    rep = LandmarkTemporalRepresentation()
    window = _build_window(w=10)

    t1 = rep.transform(window)
    t2 = rep.transform(window)
    assert t1 == t2
    assert t1.features == t2.features


def test_landmark_representation_unresolved_missing_hand_rejection() -> None:
    """Landmark representation must strictly reject windows with missing hand frames."""
    rep = LandmarkTemporalRepresentation()
    win_missing = _build_window(w=8, missing_indices={1})

    with pytest.raises(UnresolvedMissingHandError, match="has missing hand tracking"):
        rep.transform(win_missing)


def test_landmark_representation_malformed_landmark_count_rejection() -> None:
    """Hand with landmark count != 21 must raise MalformedFeatureDimensionError."""
    rep = LandmarkTemporalRepresentation()
    win_bad_lm = _build_window(w=6, landmark_count=20)  # Only 20 landmarks!

    with pytest.raises(MalformedFeatureDimensionError, match="has 20 landmarks, expected 21"):
        rep.transform(win_bad_lm)


def test_landmark_representation_sealed_signer_d_blocked() -> None:
    """LandmarkTemporalRepresentation must enforce split_def sealed-signer invariant."""
    # 1. Default SignerSplitDefinition seals Signer D
    rep = LandmarkTemporalRepresentation()
    win_d = _build_window(w=8, signer="D")
    with pytest.raises(SignerSequestrationError, match="belongs to sealed signer 'D'"):
        rep.transform(win_d)

    # 2. Custom SignerSplitDefinition seals configured signers (e.g. SealedSignerX)
    custom_split = SignerSplitDefinition(sealed_signers=frozenset({"SealedSignerX"}))
    rep_custom = LandmarkTemporalRepresentation(split_def=custom_split)
    win_custom = _build_window(w=8, signer="SealedSignerX")
    with pytest.raises(SignerSequestrationError, match="belongs to sealed signer 'SealedSignerX'"):
        rep_custom.transform(win_custom)

    # 3. Under custom split that does NOT seal D, D is permitted (proves NO hardcoded 'D')
    transformed_d = rep_custom.transform(win_d)
    assert transformed_d.signer_id == "D"

    # 4. Non-sealed signer passes default representation transform
    win_valid = _build_window(w=8, signer="Signer01")
    transformed_valid = rep.transform(win_valid)
    assert transformed_valid.signer_id == "Signer01"
