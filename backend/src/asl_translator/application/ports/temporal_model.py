"""Port for temporal sequence model evaluation.

Decoupled from ML runtimes (PyTorch, TensorFlow, CUDA, scikit-learn).
Accepts a validated TemporalModelInput and returns a typed TemporalSignPrediction.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from asl_translator.domain.temporal.models import TemporalModelInput, TemporalSignPrediction


@runtime_checkable
class TemporalModelPort(Protocol):
    """Implementation-independent port for temporal sequence model inference."""

    def predict_temporal(self, model_input: TemporalModelInput) -> TemporalSignPrediction:
        """Evaluate a validated model-ready temporal input tensor.

        Args:
            model_input: Validated TemporalModelInput instance.

        Returns:
            Minimal typed TemporalSignPrediction containing predicted label and window identity.

        Raises:
            TemporalInferenceError: If model evaluation fails.
            SignerSequestrationError: If model_input belongs to a sealed signer.
            TemporalValidationError: If model_input invariants are violated.
        """
        ...
