"""Unit tests for TemporalModelInput, TemporalSignPrediction, and validation.

Tests immutability, shape contracts, metadata propagation, and domain validation rules.
"""

import dataclasses
import pytest

from asl_translator.domain.temporal.errors import (
    FeatureDimensionMismatchError,
    InvalidWindowSizeError,
    SignerSequestrationError,
    TemporalValidationError,
)
from asl_translator.domain.temporal.models import (
    SignerSplitDefinition,
    TemporalModelInput,
    TemporalSignPrediction,
)
from asl_translator.domain.temporal.validation import validate_temporal_model_input


def _make_dummy_model_input(
    w: int = 12,
    d: int = 111,
    signer_id: str = "Signer01",
    seq_id: str = "seq01",
    window_id: str = "seq01_w0000_0_11",
    rep_name: str = "feature_vector_v4",
    schema_ver: str | None = "4.0.0",
) -> TemporalModelInput:
    features = tuple(tuple(float(j + 1) * 0.01 for j in range(d)) for _ in range(w))
    return TemporalModelInput(
        features=features,
        window_id=window_id,
        signer_id=signer_id,
        session_id="Sess01",
        sequence_id=seq_id,
        start_frame=0,
        end_frame=w - 1,
        start_timestamp_ns=1_000_000_000,
        end_timestamp_ns=1_000_000_000 + (w - 1) * 33_333_333,
        window_size=w,
        feature_dimension=d,
        representation_name=rep_name,
        feature_schema_version=schema_ver,
    )


def test_temporal_model_input_properties_and_immutability() -> None:
    """TemporalModelInput must correctly report shape, duration, and be frozen."""
    model_input = _make_dummy_model_input(w=10, d=111)
    assert model_input.shape == (10, 111)
    assert model_input.window_size == 10
    assert model_input.feature_dimension == 111
    assert model_input.representation_name == "feature_vector_v4"
    assert pytest.approx(model_input.duration_ms, rel=1e-4) == (9 * 33_333_333) / 1_000_000.0

    # Immutability check
    with pytest.raises(dataclasses.FrozenInstanceError):
        model_input.window_size = 5  # type: ignore[misc]


def test_validate_temporal_model_input_success() -> None:
    """A valid TemporalModelInput must pass domain validation without errors."""
    valid_input = _make_dummy_model_input(w=12, d=111)
    validate_temporal_model_input(valid_input)

    raw_input = _make_dummy_model_input(w=8, d=63, rep_name="raw_landmarks", schema_ver=None)
    validate_temporal_model_input(raw_input)


def test_validate_temporal_model_input_sealed_signer_d_blocked() -> None:
    """TemporalModelInput must enforce the domain split_def sealed-signer invariant."""
    # 1. Default SignerSplitDefinition seals Signer D
    input_signer_d = _make_dummy_model_input(signer_id="D")
    with pytest.raises(SignerSequestrationError, match="belongs to sealed signer 'D'"):
        validate_temporal_model_input(input_signer_d)

    # 2. Custom SignerSplitDefinition seals configured signers (e.g. SealedSignerX)
    custom_split = SignerSplitDefinition(sealed_signers=frozenset({"SealedSignerX"}))
    input_custom = _make_dummy_model_input(signer_id="SealedSignerX")
    with pytest.raises(SignerSequestrationError, match="belongs to sealed signer 'SealedSignerX'"):
        validate_temporal_model_input(input_custom, split_def=custom_split)

    # 3. Under custom split that does NOT seal D, D is permitted (proves NO hardcoded 'D')
    validate_temporal_model_input(input_signer_d, split_def=custom_split)

    # 4. Non-sealed signer passes default validation
    input_valid = _make_dummy_model_input(signer_id="Signer01")
    validate_temporal_model_input(input_valid)


def test_validate_temporal_model_input_row_count_mismatch() -> None:
    """Row count not matching window_size W must raise InvalidWindowSizeError."""
    features_11_rows = tuple(tuple(0.0 for _ in range(111)) for _ in range(11))
    bad_input = TemporalModelInput(
        features=features_11_rows,
        window_id="w_bad",
        signer_id="S1",
        session_id="S1",
        sequence_id="Seq1",
        start_frame=0,
        end_frame=11,
        start_timestamp_ns=1000,
        end_timestamp_ns=2000,
        window_size=12,  # Claims W=12, but only 11 rows!
        feature_dimension=111,
        representation_name="feature_vector_v4",
    )
    with pytest.raises(InvalidWindowSizeError, match="Features tensor row count"):
        validate_temporal_model_input(bad_input)


def test_validate_temporal_model_input_feature_dimension_mismatch() -> None:
    """Row length not matching feature_dimension D must raise FeatureDimensionMismatchError."""
    features_malformed_cols = tuple(tuple(0.0 for _ in range(100)) for _ in range(12))
    bad_input = TemporalModelInput(
        features=features_malformed_cols,
        window_id="w_bad_dim",
        signer_id="S1",
        session_id="S1",
        sequence_id="Seq1",
        start_frame=0,
        end_frame=11,
        start_timestamp_ns=1000,
        end_timestamp_ns=2000,
        window_size=12,
        feature_dimension=111,  # Claims D=111, but rows have length 100!
        representation_name="feature_vector_v4",
    )
    with pytest.raises(FeatureDimensionMismatchError, match="expected feature_dimension 111"):
        validate_temporal_model_input(bad_input)


def test_validate_temporal_model_input_invalid_non_positive_dimensions() -> None:
    """Non-positive window_size or feature_dimension must fail validation."""
    with pytest.raises(InvalidWindowSizeError, match="window_size W must be strictly positive"):
        validate_temporal_model_input(_make_dummy_model_input(w=0, d=111))

    with pytest.raises(
        FeatureDimensionMismatchError, match="feature_dimension D must be strictly positive"
    ):
        validate_temporal_model_input(_make_dummy_model_input(w=12, d=0))


def test_validate_temporal_model_input_boundary_inversions() -> None:
    """Reversed frame indices or timestamps must raise TemporalValidationError."""
    # Reversed frames
    bad_frames = TemporalModelInput(
        features=tuple(tuple(0.0 for _ in range(111)) for _ in range(12)),
        window_id="w1",
        signer_id="S1",
        session_id="S1",
        sequence_id="Seq1",
        start_frame=15,
        end_frame=10,  # start > end!
        start_timestamp_ns=1000,
        end_timestamp_ns=2000,
        window_size=12,
        feature_dimension=111,
        representation_name="feature_vector_v4",
    )
    with pytest.raises(TemporalValidationError, match="start_frame .* cannot exceed end_frame"):
        validate_temporal_model_input(bad_frames)

    # Reversed timestamps
    bad_timestamps = TemporalModelInput(
        features=tuple(tuple(0.0 for _ in range(111)) for _ in range(12)),
        window_id="w2",
        signer_id="S1",
        session_id="S1",
        sequence_id="Seq1",
        start_frame=0,
        end_frame=11,
        start_timestamp_ns=5000,
        end_timestamp_ns=2000,  # start > end!
        window_size=12,
        feature_dimension=111,
        representation_name="feature_vector_v4",
    )
    with pytest.raises(
        TemporalValidationError, match="start_timestamp_ns .* cannot exceed end_timestamp_ns"
    ):
        validate_temporal_model_input(bad_timestamps)


def test_validate_temporal_model_input_empty_identity_fields() -> None:
    """Empty identity attributes must raise TemporalValidationError."""
    with pytest.raises(TemporalValidationError, match="window_id cannot be empty"):
        validate_temporal_model_input(_make_dummy_model_input(window_id=""))

    with pytest.raises(TemporalValidationError, match="signer_id cannot be empty"):
        validate_temporal_model_input(_make_dummy_model_input(signer_id=""))

    with pytest.raises(TemporalValidationError, match="representation_name cannot be empty"):
        validate_temporal_model_input(_make_dummy_model_input(rep_name=""))


def test_temporal_sign_prediction_minimal_contract() -> None:
    """TemporalSignPrediction must be frozen and contain minimal required fields."""
    pred = TemporalSignPrediction(
        predicted_label="B",
        window_id="w0001",
        signer_id="Signer01",
        session_id="Sess01",
        sequence_id="Seq01",
        start_frame=0,
        end_frame=11,
        start_timestamp_ns=1_000_000_000,
        end_timestamp_ns=1_366_666_666,
        temporal_span_ms=366.67,
        feature_schema_version="4.0.0",
    )
    assert pred.predicted_label == "B"
    assert pred.window_id == "w0001"
    assert pred.signer_id == "Signer01"
    assert pred.temporal_span_ms == 366.67
    assert pred.feature_schema_version == "4.0.0"

    with pytest.raises(dataclasses.FrozenInstanceError):
        pred.predicted_label = "C"  # type: ignore[misc]
