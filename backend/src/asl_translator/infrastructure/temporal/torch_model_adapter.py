"""PyTorch-based adapter implementing TemporalModelPort for Stage 4 M4 models.

Encapsulates PyTorch execution, input formatting, normalization, and inference
strictly within the infrastructure layer, maintaining hexagonal architecture decoupling.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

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
from asl_translator.domain.temporal.validation import validate_temporal_model_input
from asl_translator.infrastructure.temporal.causal_gru import CausalGRU
from asl_translator.infrastructure.temporal.causal_tcn import CausalTCN
from asl_translator.infrastructure.temporal.temporal_mlp import TemporalMLP


class TorchTemporalModelAdapter(TemporalModelPort):
    """Concrete PyTorch adapter for temporal sequence models."""

    def __init__(
        self,
        model: nn.Module,
        class_labels: tuple[str, ...],
        expected_window_size: int = 12,
        expected_feature_dim: int = 111,
        model_type: str = "tcn",
        scaler_mean: np.ndarray | None = None,
        scaler_scale: np.ndarray | None = None,
        split_def: SignerSplitDefinition | None = None,
    ) -> None:
        self.model = model
        self.model.eval()
        self.class_labels = class_labels
        self.expected_window_size = expected_window_size
        self.expected_feature_dim = expected_feature_dim
        self.model_type = model_type.lower()
        self.scaler_mean = scaler_mean
        self.scaler_scale = scaler_scale
        self.split_def = split_def if split_def is not None else SignerSplitDefinition()

    def predict_temporal(self, model_input: TemporalModelInput) -> TemporalSignPrediction:
        """Evaluate model input and produce a typed temporal sign prediction.

        Raises:
            SignerSequestrationError: If model_input belongs to a sealed signer.
            TemporalValidationError: If model_input fails structural or shape invariants.
        """
        validate_temporal_model_input(model_input, split_def=self.split_def)

        if self.split_def.is_signer_sealed(model_input.signer_id):
            raise SignerSequestrationError(
                f"Model input for window '{model_input.window_id}' belongs to sealed "
                f"signer '{model_input.signer_id}'. Temporal evaluation on sealed "
                f"signers is strictly prohibited."
            )

        if model_input.window_size != self.expected_window_size:
            raise TemporalValidationError(
                f"Window size mismatch: expected {self.expected_window_size}, "
                f"got {model_input.window_size}."
            )

        if model_input.feature_dimension != self.expected_feature_dim:
            raise TemporalValidationError(
                f"Feature dimension mismatch: expected {self.expected_feature_dim}, "
                f"got {model_input.feature_dimension}."
            )

        # Convert features tuple-of-tuples [W, D] to numpy array
        raw_arr = np.array(model_input.features, dtype=np.float32)  # [W, D]

        # Apply training-fitted scaler if provided
        if self.scaler_mean is not None and self.scaler_scale is not None:
            raw_arr = (raw_arr - self.scaler_mean) / self.scaler_scale

        # Prepare tensor based on model architecture
        t_input = torch.from_numpy(raw_arr).float()

        if self.model_type == "mlp":
            # Flatten to [1, W * D]
            model_tensor = t_input.reshape(1, -1)
        elif self.model_type == "tcn":
            # Transpose to [1, D, W]
            model_tensor = t_input.transpose(0, 1).unsqueeze(0)
        elif self.model_type == "gru":
            # Batch dimension [1, W, D]
            model_tensor = t_input.unsqueeze(0)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        with torch.no_grad():
            logits = self.model(model_tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        predicted_label = self.class_labels[pred_idx]
        confidence = float(probs[pred_idx])
        prob_dict = {
            label: float(probs[i]) for i, label in enumerate(self.class_labels)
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
            probabilities=prob_dict,
        )

    def save_bundle(
        self,
        bundle_path: Path | str,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Serialize model bundle to disk with metadata and SHA-256 hash."""
        path = Path(bundle_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        state = {
            "model_type": self.model_type,
            "class_labels": list(self.class_labels),
            "expected_window_size": self.expected_window_size,
            "expected_feature_dim": self.expected_feature_dim,
            "scaler_mean": (
                self.scaler_mean.tolist() if self.scaler_mean is not None else None
            ),
            "scaler_scale": (
                self.scaler_scale.tolist() if self.scaler_scale is not None else None
            ),
            "model_state_dict": self.model.state_dict(),
            "metadata": metadata or {},
        }
        torch.save(state, str(path))

        # Write sidecar JSON metadata with SHA-256
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            hasher.update(f.read())
        sha256_hex = hasher.hexdigest()

        meta_path = path.with_suffix(".json")
        meta_content = {
            "artifact_path": str(path.name),
            "sha256": sha256_hex,
            "model_type": self.model_type,
            "expected_window_size": self.expected_window_size,
            "expected_feature_dim": self.expected_feature_dim,
            "num_classes": len(self.class_labels),
            "metadata": metadata or {},
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_content, f, indent=2)

        return path

    @classmethod
    def load_bundle(
        cls,
        bundle_path: Path | str,
        split_def: SignerSplitDefinition | None = None,
    ) -> TorchTemporalModelAdapter:
        """Load serialized model bundle and return ready-for-inference adapter."""
        path = Path(bundle_path)
        if not path.exists():
            raise FileNotFoundError(f"Model bundle not found: {path}")

        state = torch.load(str(path), map_location="cpu", weights_only=False)
        m_type = state["model_type"]
        w_size = state["expected_window_size"]
        f_dim = state["expected_feature_dim"]
        labels = tuple(state["class_labels"])

        if m_type == "mlp":
            model: nn.Module = TemporalMLP(
                input_dim=w_size * f_dim, num_classes=len(labels)
            )
        elif m_type == "tcn":
            model = CausalTCN(input_dim=f_dim, num_classes=len(labels))
        elif m_type == "gru":
            model = CausalGRU(input_dim=f_dim, num_classes=len(labels))
        else:
            raise ValueError(f"Unknown model type in bundle: {m_type}")

        model.load_state_dict(state["model_state_dict"])
        model.eval()

        mean = (
            np.array(state["scaler_mean"], dtype=np.float32)
            if state.get("scaler_mean") is not None
            else None
        )
        scale = (
            np.array(state["scaler_scale"], dtype=np.float32)
            if state.get("scaler_scale") is not None
            else None
        )

        return cls(
            model=model,
            class_labels=labels,
            expected_window_size=w_size,
            expected_feature_dim=f_dim,
            model_type=m_type,
            scaler_mean=mean,
            scaler_scale=scale,
            split_def=split_def,
        )

