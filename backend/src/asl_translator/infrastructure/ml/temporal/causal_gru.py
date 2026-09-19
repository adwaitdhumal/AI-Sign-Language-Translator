"""Stage 4 M8 Candidate Model C: Causal Gated Recurrent Unit (CausalGRU).

Streaming-compatible unidirectional recurrent temporal model.
Processes sequence step-by-step with causal hidden states, mapping terminal
state to class logits and typed predictions conforming to TemporalModelPort.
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


class CausalGRU(nn.Module, TemporalModelPort):
    """Unidirectional Causal Gated Recurrent Unit for temporal sequence classification.

    Processes sequences strictly from t=0 to t=W-1 with zero future context.
    """

    def __init__(
        self,
        window_size: int = 12,
        feature_dim: int = 111,
        hidden_dim: int = 64,
        num_layers: int = 2,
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
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.window_size = window_size
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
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

        # Strictly unidirectional to ensure causal property
        self.gru = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    @property
    def parameter_count(self) -> int:
        """Total number of model parameters."""
        return sum(p.numel() for p in self.parameters())

    @property
    def trainable_parameter_count(self) -> int:
        """Number of trainable model parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        x: torch.Tensor,
        h0: torch.Tensor | None = None,
        return_sequences: bool = False,
    ) -> torch.Tensor:
        """Forward pass through causal recurrent network.

        Accepts:
            x: Tensor of shape [B, W, D] or [B, D, W] (auto-transposed).
            h0: Optional initial hidden state of shape [num_layers, B, hidden_dim].
            return_sequences: If True, returns per-timestep logits of shape [B, W, num_classes].
                             If False, returns terminal timestep logits of shape [B, num_classes].
        Returns:
            Logits of shape [B, num_classes] or [B, W, num_classes].
        """
        if x.dim() != 3:
            raise ValueError(f"Expected 3D tensor input [B, W, D] or [B, D, W], got {x.dim()}D")

        # Auto-transpose if [B, D, W] where D == feature_dim
        if x.size(1) == self.feature_dim and x.size(-1) != self.feature_dim:
            x = x.transpose(1, 2)

        if x.size(-1) != self.feature_dim:
            raise ValueError(
                f"Expected last feature dimension {self.feature_dim}, got {x.size(-1)}"
            )

        out, _ = self.gru(x, h0)  # out shape: [B, W, hidden_dim]

        if return_sequences:
            logits = self.head(out)  # [B, W, num_classes]
            return cast(torch.Tensor, logits)
        else:
            # Strictly causal: terminal timestep W-1
            terminal_out = out[:, -1, :]  # [B, hidden_dim]
            logits = self.head(terminal_out)  # [B, num_classes]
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

            tensor_input = torch.from_numpy(raw_arr).unsqueeze(0)  # [1, W, D]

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
                f"CausalGRU inference failed on window '{model_input.window_id}': {err}"
            ) from err
