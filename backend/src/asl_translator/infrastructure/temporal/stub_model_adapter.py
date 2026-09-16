"""Deterministic synthetic temporal model stub adapter for testing and verification.

Implements TemporalModelPort without ML framework dependencies (no PyTorch, TensorFlow, CUDA).
Validates model-ingress input contracts and emits reproducible TemporalSignPrediction instances.
"""

from __future__ import annotations

from asl_translator.application.ports.temporal_model import TemporalModelPort
from asl_translator.domain.temporal.errors import SignerSequestrationError
from asl_translator.domain.temporal.models import (
    SignerSplitDefinition,
    TemporalModelInput,
    TemporalSignPrediction,
)
from asl_translator.domain.temporal.validation import validate_temporal_model_input


class StubTemporalModelAdapter(TemporalModelPort):
    """Deterministic synthetic model adapter implementing TemporalModelPort.

    Suitable exclusively for interface verification and pipeline testing.
    Does NOT perform machine learning inference.
    """

    def __init__(
        self,
        default_label: str = "A",
        label_map: dict[str, str] | None = None,
        split_def: SignerSplitDefinition | None = None,
    ) -> None:
        self.default_label = default_label
        self.label_map = label_map or {}
        self.split_def = split_def if split_def is not None else SignerSplitDefinition()

    def predict_temporal(self, model_input: TemporalModelInput) -> TemporalSignPrediction:
        """Evaluate model input and produce a deterministic typed prediction.

        Raises:
            SignerSequestrationError: If model_input belongs to a sealed signer.
            TemporalValidationError: If model_input fails structural invariants.
        """
        validate_temporal_model_input(model_input, split_def=self.split_def)

        if self.split_def.is_signer_sealed(model_input.signer_id):
            raise SignerSequestrationError(
                f"Model input for window '{model_input.window_id}' belongs to sealed "
                f"signer '{model_input.signer_id}'. Temporal model evaluation on sealed "
                f"signers is strictly prohibited."
            )

        label = self.label_map.get(model_input.window_id, self.default_label)

        return TemporalSignPrediction(
            predicted_label=label,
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
        )
