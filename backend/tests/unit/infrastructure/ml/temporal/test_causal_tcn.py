"""Unit tests for CausalTCN candidate model.

Verifies construction, shape handling across candidate windows W in {8, 12, 16, 24},
deterministic inference, strict mathematical causality (zero future leakage),
protocol conformance to TemporalModelPort, and Signer D sequestration.
"""

import pytest
import torch

from asl_translator.application.ports.temporal_model import TemporalModelPort
from asl_translator.domain.temporal.errors import (
    FeatureDimensionMismatchError,
    InvalidWindowSizeError,
    SignerSequestrationError,
    TemporalValidationError,
)
from asl_translator.domain.temporal.models import (
    TemporalModelInput,
    TemporalSignPrediction,
)
from asl_translator.infrastructure.ml.temporal.causal_tcn import CausalTCN


def _make_dummy_model_input(
    window_size: int = 12,
    feature_dim: int = 111,
    signer_id: str = "Signer01",
    seq_id: str = "seq_test_01",
) -> TemporalModelInput:
    features = tuple(
        tuple(float(i + j * 0.01) for j in range(feature_dim)) for i in range(window_size)
    )
    return TemporalModelInput(
        features=features,
        window_id=f"{seq_id}_w0000_0_{window_size - 1}",
        signer_id=signer_id,
        session_id="Sess01",
        sequence_id=seq_id,
        start_frame=0,
        end_frame=window_size - 1,
        start_timestamp_ns=1_000_000_000,
        end_timestamp_ns=1_000_000_000 + (window_size - 1) * 16_666_667,
        window_size=window_size,
        feature_dimension=feature_dim,
        representation_name="feature_vector_v4",
        feature_schema_version="4.0.0",
    )


class TestCausalTCN:
    """Test suite for CausalTCN architecture, causality verification, and port conformance."""

    def test_construction_and_protocol_conformance(self) -> None:
        """CausalTCN must instantiate and conform to TemporalModelPort."""
        model = CausalTCN(window_size=12, feature_dim=111, num_classes=24)
        assert isinstance(model, TemporalModelPort)
        assert model.parameter_count > 0
        assert model.trainable_parameter_count == model.parameter_count
        assert model.receptive_field_frames > 1

    @pytest.mark.parametrize("w", [8, 12, 16, 24])
    def test_forward_shape_across_supported_windows(self, w: int) -> None:
        """Forward pass must produce [B, num_classes] for all candidate window sizes."""
        model = CausalTCN(window_size=w, feature_dim=111, num_classes=24)
        model.eval()

        # Terminal prediction: [B, num_classes]
        x = torch.randn(2, w, 111)
        out_term = model(x, return_sequences=False)
        assert out_term.shape == (2, 24)

        # Sequence prediction: [B, W, num_classes]
        out_seq = model(x, return_sequences=True)
        assert out_seq.shape == (2, w, 24)

    def test_deterministic_forward_pass(self) -> None:
        """Identical inputs must yield bitwise identical outputs in eval mode."""
        model = CausalTCN(window_size=12, feature_dim=111, num_classes=24)
        model.eval()
        x = torch.randn(2, 12, 111)

        with torch.no_grad():
            out1 = model(x)
            out2 = model(x)

        assert torch.equal(out1, out2)

    def test_strict_causality_assertion(self) -> None:
        """A modification at timestep t_future must produce ZERO change in outputs at t < t_future.

        This strictly validates that causal convolution padding prevents future leakage.
        """
        model = CausalTCN(
            window_size=16,
            feature_dim=64,
            hidden_channels=32,
            dilations=(1, 2, 4),
            num_classes=24,
        )
        model.eval()

        # Base sequence [1, 16, 64]
        torch.manual_seed(42)
        x_orig = torch.randn(1, 16, 64)

        # Perturb future frame at index t=10
        t_perturbed = 10
        x_perturbed = x_orig.clone()
        x_perturbed[:, t_perturbed:, :] += torch.randn(1, 16 - t_perturbed, 64) * 10.0

        with torch.no_grad():
            out_orig = model(x_orig, return_sequences=True)  # [1, 16, 24]
            out_pert = model(x_perturbed, return_sequences=True)  # [1, 16, 24]

        # All timesteps strictly before t_perturbed must be identical (within numerical precision)
        diff_past = torch.abs(out_orig[0, :t_perturbed, :] - out_pert[0, :t_perturbed, :])
        assert torch.max(diff_past).item() < 1e-6, (
            f"Future perturbation at t={t_perturbed} leaked into past outputs: "
            f"max diff = {torch.max(diff_past).item()}"
        )

        # Timesteps at or after t_perturbed should reflect the perturbation
        diff_future = torch.abs(out_orig[0, t_perturbed:, :] - out_pert[0, t_perturbed:, :])
        assert torch.max(diff_future).item() > 1e-4

    def test_predict_temporal_emits_valid_prediction(self) -> None:
        """predict_temporal must return typed TemporalSignPrediction with preserved metadata."""
        model = CausalTCN(window_size=12, feature_dim=111, num_classes=24)
        model_input = _make_dummy_model_input(window_size=12, feature_dim=111, signer_id="Signer03")

        pred = model.predict_temporal(model_input)
        assert isinstance(pred, TemporalSignPrediction)
        assert pred.window_id == model_input.window_id
        assert pred.signer_id == "Signer03"
        assert pred.predicted_label in model.class_labels
        assert pred.confidence is not None
        assert 0.0 <= pred.confidence <= 1.0
        assert pred.probabilities is not None
        assert len(pred.probabilities) == 24

    def test_signer_d_sequestration_invariant(self) -> None:
        """Passing Signer D to predict_temporal must raise SignerSequestrationError."""
        model = CausalTCN(window_size=12, feature_dim=111, num_classes=24)
        sealed_input = _make_dummy_model_input(window_size=12, feature_dim=111, signer_id="D")

        with pytest.raises(SignerSequestrationError, match="sealed signer 'D'"):
            model.predict_temporal(sealed_input)

    def test_window_and_feature_dim_mismatch_rejection(self) -> None:
        """Model must reject input whose dimensions do not match model configuration."""
        model = CausalTCN(window_size=12, feature_dim=111, num_classes=24)

        mismatch_w = _make_dummy_model_input(window_size=24, feature_dim=111)
        with pytest.raises(TemporalValidationError, match="Window size mismatch"):
            model.predict_temporal(mismatch_w)

        mismatch_d = _make_dummy_model_input(window_size=12, feature_dim=63)
        with pytest.raises(TemporalValidationError, match="Feature dimension mismatch"):
            model.predict_temporal(mismatch_d)

    def test_invalid_construction_parameters(self) -> None:
        """Constructor must validate window size, feature dim, and num_classes."""
        with pytest.raises(InvalidWindowSizeError):
            CausalTCN(window_size=0)

        with pytest.raises(FeatureDimensionMismatchError):
            CausalTCN(feature_dim=0)

        with pytest.raises(ValueError, match="num_classes must be >= 1"):
            CausalTCN(num_classes=0)
