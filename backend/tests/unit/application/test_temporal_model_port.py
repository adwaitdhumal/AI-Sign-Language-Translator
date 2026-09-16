"""Unit tests for TemporalModelPort and StubTemporalModelAdapter.

Tests model interface contract, typed prediction output, identity propagation,
boundary isolation, end-to-end synthetic pipeline, and Signer D sequestration.
"""

import pytest

from asl_translator.application.ports.temporal_model import TemporalModelPort
from asl_translator.application.services.temporal_representation import (
    FeatureVectorTemporalRepresentation,
    LandmarkTemporalRepresentation,
)
from asl_translator.domain.temporal.builder import TemporalWindowBuilder
from asl_translator.domain.temporal.errors import SignerSequestrationError
from asl_translator.domain.temporal.models import (
    SignerSplitDefinition,
    TemporalFrameInput,
    TemporalFrameState,
    TemporalModelInput,
    TemporalSequence,
    TemporalSequenceMetadata,
    TemporalSignPrediction,
    TemporalWindowConfig,
)
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.temporal.stub_model_adapter import StubTemporalModelAdapter


def _make_dummy_hand() -> NormalizedHand:
    return NormalizedHand(
        landmarks=tuple(
            NormalizedLandmark(x=float(i) * 0.04, y=float(i) * 0.03, z=0.0) for i in range(21)
        ),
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


def _make_model_input(
    w: int = 12,
    d: int = 111,
    signer_id: str = "Signer01",
    seq_id: str = "seq_test_01",
) -> TemporalModelInput:
    features = tuple(tuple(float(j + 1) * 0.01 for j in range(d)) for _ in range(w))
    return TemporalModelInput(
        features=features,
        window_id=f"{seq_id}_w0000_0_{w-1}",
        signer_id=signer_id,
        session_id="Sess01",
        sequence_id=seq_id,
        start_frame=0,
        end_frame=w - 1,
        start_timestamp_ns=1_000_000_000,
        end_timestamp_ns=1_000_000_000 + (w - 1) * 33_333_333,
        window_size=w,
        feature_dimension=d,
        representation_name="feature_vector_v4",
        feature_schema_version="4.0.0",
    )


def test_stub_model_adapter_satisfies_protocol() -> None:
    """StubTemporalModelAdapter must satisfy the TemporalModelPort protocol."""
    adapter: TemporalModelPort = StubTemporalModelAdapter()
    assert isinstance(adapter, TemporalModelPort)


def test_stub_model_adapter_typed_prediction_and_identity_preservation() -> None:
    """Model adapter must emit typed TemporalSignPrediction preserving window/sequence identity."""
    adapter = StubTemporalModelAdapter(default_label="T")
    model_input = _make_model_input(w=12, d=111, signer_id="Signer02", seq_id="seq_alpha")

    pred = adapter.predict_temporal(model_input)
    assert isinstance(pred, TemporalSignPrediction)
    assert pred.predicted_label == "T"
    assert pred.window_id == model_input.window_id
    assert pred.signer_id == "Signer02"
    assert pred.session_id == "Sess01"
    assert pred.sequence_id == "seq_alpha"
    assert pred.start_frame == 0
    assert pred.end_frame == 11
    assert pred.start_timestamp_ns == 1_000_000_000
    assert pred.end_timestamp_ns == 1_000_000_000 + 11 * 33_333_333
    assert pytest.approx(pred.temporal_span_ms, rel=1e-4) == model_input.duration_ms
    assert pred.feature_schema_version == "4.0.0"


def test_stub_model_adapter_deterministic_prediction() -> None:
    """Repeated evaluations with identical inputs must produce identical predictions."""
    adapter = StubTemporalModelAdapter(default_label="S")
    model_input = _make_model_input(w=10, d=111)

    p1 = adapter.predict_temporal(model_input)
    p2 = adapter.predict_temporal(model_input)
    assert p1 == p2


def test_stub_model_adapter_sealed_signer_d_blocked() -> None:
    """StubTemporalModelAdapter must enforce split_def sealed-signer invariant."""
    # 1. Default SignerSplitDefinition seals Signer D
    adapter = StubTemporalModelAdapter()
    input_d = _make_model_input(signer_id="D")
    with pytest.raises(SignerSequestrationError, match="belongs to sealed signer 'D'"):
        adapter.predict_temporal(input_d)

    # 2. Custom SignerSplitDefinition seals configured signers (e.g. SealedSignerX)
    custom_split = SignerSplitDefinition(sealed_signers=frozenset({"SealedSignerX"}))
    adapter_custom = StubTemporalModelAdapter(split_def=custom_split)
    input_custom = _make_model_input(signer_id="SealedSignerX")
    with pytest.raises(SignerSequestrationError, match="belongs to sealed signer 'SealedSignerX'"):
        adapter_custom.predict_temporal(input_custom)

    # 3. Under custom split that does NOT seal D, D is permitted (proves NO hardcoded 'D')
    pred_d = adapter_custom.predict_temporal(input_d)
    assert pred_d.signer_id == "D"

    # 4. Non-sealed signer succeeds under default adapter
    input_valid = _make_model_input(signer_id="Signer01")
    pred_valid = adapter.predict_temporal(input_valid)
    assert pred_valid.signer_id == "Signer01"


def test_end_to_end_synthetic_pipeline_feature_vector_representation() -> None:
    """End-to-end: Sequence -> WindowBuilder -> Window -> FeatureVectorRep -> ModelPort."""
    # 1. Build synthetic sequence (15 frames)
    frames = tuple(_make_frame(i, 1_000_000_000 + i * 33_333_333) for i in range(15))
    meta = TemporalSequenceMetadata(
        signer_id="Signer01",
        session_id="Sess01",
        sequence_id="seq_e2e_01",
        total_frames=15,
        fps=30.0,
        start_timestamp_ns=frames[0].timestamp_ns,
        end_timestamp_ns=frames[-1].timestamp_ns,
    )
    sequence = TemporalSequence(metadata=meta, frames=frames)

    # 2. Window sequence (W=10, S=2 -> emits (15-10)/2 + 1 = 3 windows)
    builder = TemporalWindowBuilder(TemporalWindowConfig(window_size=10, stride=2))
    windows = builder.build_windows(sequence)
    assert len(windows) == 3

    # 3. Transform via FeatureVectorTemporalRepresentation
    rep = FeatureVectorTemporalRepresentation()
    model_inputs = [rep.transform(w) for w in windows]
    assert len(model_inputs) == 3
    for idx, inp in enumerate(model_inputs):
        assert inp.shape == (10, 111)
        assert inp.start_frame == idx * 2
        assert inp.end_frame == idx * 2 + 9

    # 4. Predict via TemporalModelPort
    adapter = StubTemporalModelAdapter(default_label="E")
    predictions = [adapter.predict_temporal(inp) for inp in model_inputs]
    assert len(predictions) == 3
    for idx, pred in enumerate(predictions):
        assert pred.predicted_label == "E"
        assert pred.window_id == windows[idx].metadata.window_id
        assert pred.sequence_id == "seq_e2e_01"
        assert pred.start_frame == idx * 2
        assert pred.end_frame == idx * 2 + 9


def test_end_to_end_synthetic_pipeline_landmark_representation() -> None:
    """End-to-end: Sequence -> WindowBuilder -> Window -> LandmarkRep -> ModelPort."""
    frames = tuple(_make_frame(i, 1_000_000_000 + i * 33_333_333) for i in range(12))
    meta = TemporalSequenceMetadata(
        signer_id="Signer02",
        session_id="Sess02",
        sequence_id="seq_e2e_02",
        total_frames=12,
        fps=30.0,
        start_timestamp_ns=frames[0].timestamp_ns,
        end_timestamp_ns=frames[-1].timestamp_ns,
    )
    sequence = TemporalSequence(metadata=meta, frames=frames)

    builder = TemporalWindowBuilder(TemporalWindowConfig(window_size=8, stride=4))
    windows = builder.build_windows(sequence)
    assert len(windows) == 2

    rep = LandmarkTemporalRepresentation()
    model_inputs = [rep.transform(w) for w in windows]
    assert len(model_inputs) == 2
    for inp in model_inputs:
        assert inp.shape == (8, 63)
        assert inp.representation_name == "raw_landmarks"

    adapter = StubTemporalModelAdapter(default_label="L")
    predictions = [adapter.predict_temporal(inp) for inp in model_inputs]
    assert len(predictions) == 2
    assert all(p.predicted_label == "L" for p in predictions)
