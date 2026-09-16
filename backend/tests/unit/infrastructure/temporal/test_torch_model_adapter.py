"""Unit tests for TorchTemporalModelAdapter and TemporalModelPort compliance.

Tests:
- Port implementation contracts.
- Signer D sequestration guard via domain SignerSplitDefinition.
- Shape validation and error handling.
- Deterministic prediction output, confidence, and calibrated probability distribution.
- Model bundle serialization, SHA-256 sidecar generation, and deserialization.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from asl_translator.application.ports.temporal_model import TemporalModelPort
from asl_translator.domain.temporal.errors import (
    SignerSequestrationError,
    TemporalValidationError,
)
from asl_translator.domain.temporal.models import (
    SignerSplitDefinition,
    TemporalModelInput,
    TemporalSignPrediction,
)
from asl_translator.infrastructure.temporal.causal_tcn import CausalTCN
from asl_translator.infrastructure.temporal.temporal_mlp import TemporalMLP
from asl_translator.infrastructure.temporal.torch_model_adapter import (
    TorchTemporalModelAdapter,
)

PRIMARY_CLASSES = (
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y"
)


def _make_model_input(
    signer_id: str = "B",
    window_id: str = "test_win_0",
    window_size: int = 12,
    dim: int = 111,
) -> TemporalModelInput:
    features = tuple(tuple(float(i + j) * 0.01 for j in range(dim)) for i in range(window_size))
    return TemporalModelInput(
        features=features,
        window_id=window_id,
        signer_id=signer_id,
        session_id="test_session",
        sequence_id="test_seq_0",
        start_frame=0,
        end_frame=window_size - 1,
        start_timestamp_ns=0,
        end_timestamp_ns=int((window_size - 1) * 33.33 * 1_000_000),
        window_size=window_size,
        feature_dimension=dim,
        representation_name="feature_vector_v4",
        feature_schema_version="4.0.0",
    )


class TestTorchTemporalModelAdapter:
    """Test suite for TorchTemporalModelAdapter."""

    def test_implements_temporal_model_port(self) -> None:
        model = TemporalMLP(input_dim=12 * 111, num_classes=24)
        adapter = TorchTemporalModelAdapter(
            model=model,
            class_labels=PRIMARY_CLASSES,
            expected_window_size=12,
            expected_feature_dim=111,
            model_type="mlp",
        )
        assert isinstance(adapter, TemporalModelPort)

    def test_predict_temporal_success(self) -> None:
        torch.manual_seed(42)
        model = CausalTCN(input_dim=111, num_classes=24)
        adapter = TorchTemporalModelAdapter(
            model=model,
            class_labels=PRIMARY_CLASSES,
            expected_window_size=12,
            expected_feature_dim=111,
            model_type="tcn",
        )

        inp = _make_model_input(signer_id="B")
        pred = adapter.predict_temporal(inp)

        assert isinstance(pred, TemporalSignPrediction)
        assert pred.predicted_label in PRIMARY_CLASSES
        assert pred.window_id == "test_win_0"
        assert pred.signer_id == "B"
        assert pred.confidence is not None
        assert 0.0 <= pred.confidence <= 1.0
        assert pred.probabilities is not None
        assert len(pred.probabilities) == 24
        assert pytest.approx(sum(pred.probabilities.values()), abs=1e-5) == 1.0

    def test_rejection_of_sealed_signer_d(self) -> None:
        model = TemporalMLP(input_dim=12 * 111, num_classes=24)
        adapter = TorchTemporalModelAdapter(
            model=model,
            class_labels=PRIMARY_CLASSES,
            expected_window_size=12,
            expected_feature_dim=111,
            model_type="mlp",
        )

        inp = _make_model_input(signer_id="D")
        with pytest.raises(SignerSequestrationError, match="belongs to sealed signer 'D'"):
            _ = adapter.predict_temporal(inp)

    def test_custom_sealed_signer_rejection(self) -> None:
        model = TemporalMLP(input_dim=12 * 111, num_classes=24)
        split = SignerSplitDefinition(sealed_signers=frozenset({"CustomSealed"}))
        adapter = TorchTemporalModelAdapter(
            model=model,
            class_labels=PRIMARY_CLASSES,
            expected_window_size=12,
            expected_feature_dim=111,
            model_type="mlp",
            split_def=split,
        )

        inp_sealed = _make_model_input(signer_id="CustomSealed")
        with pytest.raises(SignerSequestrationError, match="belongs to sealed signer 'CustomSealed'"):
            _ = adapter.predict_temporal(inp_sealed)

        # Non-sealed signer passes
        inp_valid = _make_model_input(signer_id="B")
        pred = adapter.predict_temporal(inp_valid)
        assert pred.signer_id == "B"

    def test_dimension_mismatch_raises_validation_error(self) -> None:
        model = TemporalMLP(input_dim=12 * 111, num_classes=24)
        adapter = TorchTemporalModelAdapter(
            model=model,
            class_labels=PRIMARY_CLASSES,
            expected_window_size=12,
            expected_feature_dim=111,
            model_type="mlp",
        )

        inp_bad_dim = _make_model_input(signer_id="B", dim=63)
        with pytest.raises(TemporalValidationError, match="Feature dimension mismatch"):
            _ = adapter.predict_temporal(inp_bad_dim)

    def test_window_size_mismatch_raises_validation_error(self) -> None:
        model = TemporalMLP(input_dim=12 * 111, num_classes=24)
        adapter = TorchTemporalModelAdapter(
            model=model,
            class_labels=PRIMARY_CLASSES,
            expected_window_size=12,
            expected_feature_dim=111,
            model_type="mlp",
        )

        inp_bad_w = _make_model_input(signer_id="B", window_size=8)
        with pytest.raises(TemporalValidationError, match="Window size mismatch"):
            _ = adapter.predict_temporal(inp_bad_w)

    def test_bundle_save_and_load(self) -> None:
        torch.manual_seed(42)
        model = CausalTCN(input_dim=111, num_classes=24)
        scaler_mean = np.full((111,), 0.5, dtype=np.float32)
        scaler_scale = np.full((111,), 2.0, dtype=np.float32)

        adapter = TorchTemporalModelAdapter(
            model=model,
            class_labels=PRIMARY_CLASSES,
            expected_window_size=12,
            expected_feature_dim=111,
            model_type="tcn",
            scaler_mean=scaler_mean,
            scaler_scale=scaler_scale,
        )

        inp = _make_model_input(signer_id="B")
        pred_before = adapter.predict_temporal(inp)

        with tempfile.TemporaryDirectory() as tmpdir:
            bundle_path = Path(tmpdir) / "test_tcn_model.pt"
            adapter.save_bundle(bundle_path, metadata={"exp_id": "TEST-EXP"})

            assert bundle_path.exists()
            assert bundle_path.with_suffix(".json").exists()

            loaded_adapter = TorchTemporalModelAdapter.load_bundle(bundle_path)
            pred_after = loaded_adapter.predict_temporal(inp)

            assert pred_after.predicted_label == pred_before.predicted_label
            assert pytest.approx(pred_after.confidence) == pred_before.confidence
            assert pred_after.probabilities == pred_before.probabilities

