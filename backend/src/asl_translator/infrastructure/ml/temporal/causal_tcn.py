"""Stage 4 M8 Candidate Model B: Causal Temporal Convolutional Network (CausalTCN).

Deep causal 1D dilated convolutions with residual skip connections.
Ensures strictly zero future frame leakage via causal left-padding.
Terminal temporal representation mapped to class logits and typed predictions
conforming to TemporalModelPort.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from asl_translator.application.ports.temporal_model import TemporalModelPort
from asl_translator.domain.temporal.errors import (
    FeatureDimensionMismatchError,
    InvalidWindowSizeError,
    SignerSequestrationError,
    TemporalInferenceError,
    TemporalValidationError,
)
from asl_translator.domain.temporal.models import (
    SignerSplitDefinition,
    TemporalModelInput,
    TemporalSignPrediction,
)
from asl_translator.domain.temporal.validation import validate_temporal_model_input

DEFAULT_24_LABELS: tuple[str, ...] = (
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
)


class CausalConv1dBlock(nn.Module):
    """Causal 1D convolution layer with asymmetric left padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        # Left-padding size to ensure causal alignment: (K - 1) * d
        self.padding = (kernel_size - 1) * dilation

        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass applying causal left padding (pad=(left, right))."""
        # x shape: [B, C_in, W]
        x_padded = F.pad(x, (self.padding, 0))
        out = self.conv(x_padded)
        out = self.bn(out)
        out = self.relu(out)
        out = self.dropout(out)
        return cast(torch.Tensor, out)


class TCNResidualBlock(nn.Module):
    """Residual block comprising two causal dilated conv layers and skip projection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1dBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            dropout=dropout,
        )
        self.conv2 = CausalConv1dBlock(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            dropout=dropout,
        )
        self.residual_proj: nn.Module
        if in_channels != out_channels:
            self.residual_proj = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_proj = nn.Identity()

        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.residual_proj(x)
        out = self.conv1(x)
        out = self.conv2(out)
        return cast(torch.Tensor, self.relu(res + out))


class CausalTCN(nn.Module, TemporalModelPort):
    """Causal Temporal Convolutional Network for continuous ASL temporal sequence classification."""

    def __init__(
        self,
        window_size: int = 12,
        feature_dim: int = 111,
        hidden_channels: int = 64,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        num_classes: int = 24,
        dropout: float = 0.2,
        class_labels: tuple[str, ...] | None = None,
        split_def: SignerSplitDefinition | None = None,
        scaler_mean: np.ndarray | None = None,
        scaler_scale: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        if window_size < 1:
            raise InvalidWindowSizeError(f"window_size must be >= 1, got {window_size}")
        if feature_dim < 1:
            raise FeatureDimensionMismatchError(f"feature_dim must be >= 1, got {feature_dim}")
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")

        self.window_size = window_size
        self.feature_dim = feature_dim
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.dilations = dilations
        self.num_classes = num_classes
        self.dropout_rate = dropout
        self.class_labels = class_labels or DEFAULT_24_LABELS[:num_classes]
        if len(self.class_labels) != self.num_classes:
            raise ValueError(
                f"class_labels length ({len(self.class_labels)}) must match "
                f"num_classes ({self.num_classes})"
            )

        self.split_def = split_def if split_def is not None else SignerSplitDefinition()
        self.scaler_mean = scaler_mean
        self.scaler_scale = scaler_scale

        blocks: list[nn.Module] = []
        in_ch = feature_dim
        for d in dilations:
            blocks.append(
                TCNResidualBlock(
                    in_channels=in_ch,
                    out_channels=hidden_channels,
                    kernel_size=kernel_size,
                    dilation=d,
                    dropout=dropout,
                )
            )
            in_ch = hidden_channels

        self.network = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden_channels, num_classes)

    @property
    def parameter_count(self) -> int:
        """Total number of model parameters."""
        return sum(p.numel() for p in self.parameters())

    @property
    def trainable_parameter_count(self) -> int:
        """Number of trainable model parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def receptive_field_frames(self) -> int:
        """Calculated theoretical receptive field in frames."""
        # Each residual block has 2 conv layers with the block's dilation
        return 1 + sum(2 * (self.kernel_size - 1) * d for d in self.dilations)

    def forward(self, x: torch.Tensor, return_sequences: bool = False) -> torch.Tensor:
        """Forward pass through causal network.

        Accepts:
            x: Tensor of shape [B, W, D] or [B, D, W].
            return_sequences: If True, returns per-timestep logits of shape [B, W, num_classes].
                             If False, returns terminal timestep logits of shape [B, num_classes].
        Returns:
            Logits of shape [B, num_classes] or [B, W, num_classes].
        """
        if x.dim() != 3:
            raise ValueError(f"Expected 3D tensor input [B, W, D] or [B, D, W], got {x.dim()}D")

        # Auto-transpose from [B, W, D] to [B, D, W] if necessary
        if x.size(-1) == self.feature_dim and x.size(1) != self.feature_dim:
            x = x.transpose(1, 2)

        if x.size(1) != self.feature_dim:
            raise ValueError(f"Expected channel dimension {self.feature_dim}, got {x.size(1)}")

        feat_maps = self.network(x)  # [B, hidden_channels, W]

        if return_sequences:
            # Per-timestep logits [B, W, num_classes]
            # Transpose [B, hidden_channels, W] -> [B, W, hidden_channels]
            per_step_feats = feat_maps.transpose(1, 2)
            logits = self.head(per_step_feats)
            return cast(torch.Tensor, logits)
        else:
            # Strictly causal: select terminal timestep [B, hidden_channels]
            terminal_feat = feat_maps[:, :, -1]
            logits = self.head(terminal_feat)
            return cast(torch.Tensor, logits)

    def predict_temporal(self, model_input: TemporalModelInput) -> TemporalSignPrediction:
        """Evaluate a validated model-ready temporal input tensor.

        Conforms to TemporalModelPort interface.
        """
        validate_temporal_model_input(model_input, split_def=self.split_def)
        validate_temporal_model_input(model_input)

        if self.split_def.is_signer_sealed(model_input.signer_id):
            raise SignerSequestrationError(
                f"Model input for window '{model_input.window_id}' belongs to sealed "
                f"signer '{model_input.signer_id}'. Temporal evaluation on sealed "
                f"signers is strictly prohibited."
            )

        if model_input.window_size != self.window_size:
            raise TemporalValidationError(
                f"Window size mismatch: model configured for W={self.window_size}, "
                f"got input window_size={model_input.window_size}"
            )

        if model_input.feature_dimension != self.feature_dim:
            raise TemporalValidationError(
                f"Feature dimension mismatch: model configured for D={self.feature_dim}, "
                f"got input feature_dimension={model_input.feature_dimension}"
            )

        try:
            raw_arr = np.array(model_input.features, dtype=np.float32)  # [W, D]
            if self.scaler_mean is not None and self.scaler_scale is not None:
                raw_arr = (raw_arr - self.scaler_mean) / self.scaler_scale

            # [W, D] -> [1, D, W]
            tensor_input = torch.from_numpy(raw_arr).unsqueeze(0).transpose(1, 2)

            was_training = self.training
            self.eval()
            with torch.no_grad():
                logits = self.forward(tensor_input, return_sequences=False)  # [1, num_classes]
                probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()  # [num_classes]
            if was_training:
                self.train()

            predicted_idx = int(np.argmax(probs))
            predicted_label = self.class_labels[predicted_idx]
            confidence = float(probs[predicted_idx])
            probabilities_dict = {
                label: float(prob) for label, prob in zip(self.class_labels, probs, strict=True)
            }

            return TemporalSignPrediction(
                predicted_label=predicted_label,
                window_id=model_input.window_id,
                signer_id=model_input.signer_id,
                session_id=model_input.session_id,
                sequence_id=model_input.sequence_id,
                start_frame=model_input.start_frame,
                end_frame=model_input.end_frame,
                start_timestamp_ns=model_input.start_timestamp_ns,
                end_timestamp_ns=model_input.end_timestamp_ns,
                temporal_span_ms=model_input.duration_ms,
                feature_schema_version=model_input.feature_schema_version,
                confidence=confidence,
                probabilities=probabilities_dict,
            )
        except (SignerSequestrationError, TemporalValidationError):
            raise
        except Exception as err:
            raise TemporalInferenceError(
                f"CausalTCN inference failed on window '{model_input.window_id}': {err}"
            ) from err
