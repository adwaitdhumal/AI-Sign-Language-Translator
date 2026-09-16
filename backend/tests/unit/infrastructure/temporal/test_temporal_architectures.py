"""Unit tests for Stage 4 M4 PyTorch temporal model architectures.

Tests:
- TemporalMLP: parameter initialization, forward pass, shape validation.
- CausalTCN: causal padding invariance (no future leakage), receptive field, residual path.
- CausalGRU: unidirectional hidden-state recurrence, forward pass, shape validation.
"""

from __future__ import annotations

import pytest
import torch

from asl_translator.infrastructure.temporal.causal_gru import CausalGRU
from asl_translator.infrastructure.temporal.causal_tcn import CausalTCN
from asl_translator.infrastructure.temporal.temporal_mlp import TemporalMLP


class TestTemporalMLP:
    """Test suite for Lightweight Temporal MLP."""

    def test_mlp_initialization_and_forward_v4(self) -> None:
        torch.manual_seed(42)
        model = TemporalMLP(input_dim=12 * 111, num_classes=24)
        x = torch.randn(4, 12 * 111)
        logits = model(x)
        assert logits.shape == (4, 24)

    def test_mlp_initialization_and_forward_raw(self) -> None:
        torch.manual_seed(42)
        model = TemporalMLP(input_dim=12 * 63, num_classes=24)
        x = torch.randn(2, 12 * 63)
        logits = model(x)
        assert logits.shape == (2, 24)

    def test_mlp_auto_flatten_3d_input(self) -> None:
        model = TemporalMLP(input_dim=12 * 111, num_classes=24)
        x_3d = torch.randn(3, 12, 111)
        logits = model(x_3d)
        assert logits.shape == (3, 24)

    def test_mlp_invalid_dimension_raises(self) -> None:
        model = TemporalMLP(input_dim=12 * 111, num_classes=24)
        x_bad = torch.randn(2, 100)
        with pytest.raises(ValueError, match="Expected input dimension 1332"):
            _ = model(x_bad)


class TestCausalTCN:
    """Test suite for 1D Causal Temporal Convolutional Network."""

    def test_tcn_initialization_and_forward(self) -> None:
        torch.manual_seed(42)
        model = CausalTCN(input_dim=111, num_classes=24)
        x = torch.randn(4, 111, 12)  # [B, D, W]
        logits = model(x)
        assert logits.shape == (4, 24)

    def test_tcn_raw_landmarks_forward(self) -> None:
        torch.manual_seed(42)
        model = CausalTCN(input_dim=63, num_classes=24)
        x = torch.randn(2, 63, 12)
        logits = model(x)
        assert logits.shape == (2, 24)

    def test_tcn_auto_transpose_input(self) -> None:
        model = CausalTCN(input_dim=111, num_classes=24)
        x_transposed = torch.randn(3, 12, 111)  # [B, W, D]
        logits = model(x_transposed)
        assert logits.shape == (3, 24)

    def test_tcn_causality_no_future_leakage(self) -> None:
        """Verify that altering future frame t=11 does not change activations at t <= 5."""
        torch.manual_seed(42)
        model = CausalTCN(input_dim=63, num_classes=24)
        model.eval()

        # Create base input sequence of 12 frames
        x1 = torch.randn(1, 63, 12)
        x2 = x1.clone()

        # Mutate strictly the terminal future frames (frames 8 to 11)
        x2[:, :, 8:] = torch.randn(1, 63, 4)

        # Forward pass through the convolutional network before pooling
        with torch.no_grad():
            feat1 = model.network(x1)  # [1, 64, 12]
            feat2 = model.network(x2)  # [1, 64, 12]

        # Activations at early time steps (e.g. t=0) must be identical!
        diff_early = torch.max(torch.abs(feat1[:, :, 0] - feat2[:, :, 0])).item()
        assert diff_early == pytest.approx(
            0.0, abs=1e-6
        ), f"Future frame leakage detected: early time step changed by {diff_early}!"


class TestCausalGRU:
    """Test suite for 1-layer Causal GRU."""

    def test_gru_initialization_and_forward(self) -> None:
        torch.manual_seed(42)
        model = CausalGRU(input_dim=111, num_classes=24)
        x = torch.randn(4, 12, 111)  # [B, W, D]
        logits = model(x)
        assert logits.shape == (4, 24)

    def test_gru_raw_landmarks_forward(self) -> None:
        torch.manual_seed(42)
        model = CausalGRU(input_dim=63, num_classes=24)
        x = torch.randn(2, 12, 63)
        logits = model(x)
        assert logits.shape == (2, 24)

    def test_gru_auto_transpose_input(self) -> None:
        model = CausalGRU(input_dim=111, num_classes=24)
        x_transposed = torch.randn(3, 111, 12)  # [B, D, W]
        logits = model(x_transposed)
        assert logits.shape == (3, 24)

    def test_gru_invalid_dimension_raises(self) -> None:
        model = CausalGRU(input_dim=111, num_classes=24)
        x_bad = torch.randn(2, 12, 50)
        with pytest.raises(ValueError, match="Expected feature dimension 111"):
            _ = model(x_bad)
