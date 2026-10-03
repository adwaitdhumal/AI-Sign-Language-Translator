"""scikit-learn implementation of SignClassifierPort.

Loads a serialized model bundle, validates feature vectors, executes model inference,
and applies calibrated confidence and ambiguity margin thresholding.
"""

from __future__ import annotations

import math
from pathlib import Path

from asl_translator.application.errors import InferenceError
from asl_translator.application.ports.recognition import SignClassifierPort
from asl_translator.domain.recognition.errors import InvalidFeatureVectorError
from asl_translator.domain.recognition.models import SignPrediction
from asl_translator.infrastructure.ml.model_bundle import load_model_bundle


class SklearnSignClassifierAdapter(SignClassifierPort):
    """Concrete adapter classifying feature vectors using a scikit-learn pipeline."""

    def __init__(
        self,
        model_path: Path | str,
        min_confidence: float = 0.70,
        min_margin: float = 0.15,
    ) -> None:
        """Initialize adapter by loading and verifying the model bundle.

        Args:
            model_path: Path to the .joblib model bundle.
            min_confidence: Minimum posterior probability required for a confident result.
            min_margin: Minimum probability difference between top 2 classes.

        Raises:
            ModelLoadError: If model file is missing or corrupted.
            IncompatibleModelError: If model schema version does not match.
        """
        self._bundle = load_model_bundle(model_path)
        self._pipeline = self._bundle["pipeline"]
        self._feature_names: list[str] = list(self._bundle["feature_names"])
        self._classes: list[str] = list(self._bundle["classes"])
        self._min_confidence = float(min_confidence)
        self._min_margin = float(min_margin)

    @property
    def feature_names(self) -> list[str]:
        """Names of expected features in order."""
        return self._feature_names

    @property
    def classes(self) -> list[str]:
        """Target sign classes."""
        return self._classes

    def classify(self, features: list[float]) -> SignPrediction:
        """Classify a 107-dimensional feature vector into a SignPrediction.

        Args:
            features: Continuous feature vector matching expected feature schema.

        Returns:
            SignPrediction containing label, confidence, is_confident flag,
            probabilities, and optional unconfident_reason.

        Raises:
            InvalidFeatureVectorError: If dimension mismatches or values are non-finite.
            InferenceError: If classification computation fails.
        """
        expected_len = len(self._feature_names)
        if len(features) != expected_len:
            raise InvalidFeatureVectorError(
                f"Feature vector length {len(features)} does not match "
                f"expected length {expected_len}"
            )

        for idx, val in enumerate(features):
            if not (isinstance(val, int | float) and math.isfinite(val)):
                raise InvalidFeatureVectorError(
                    f"Feature vector contains non-finite value at index {idx}: {val}"
                )

        try:
            proba_matrix = self._pipeline.predict_proba([features])
            probabilities = proba_matrix[0]
        except Exception as err:
            raise InferenceError(f"Model inference computation failed: {err}") from err

        if len(probabilities) != len(self._classes):
            raise InferenceError(
                f"Output probabilities shape mismatch: got {len(probabilities)}, "
                f"expected {len(self._classes)}"
            )

        pairs = sorted(
            zip(self._classes, probabilities, strict=False),
            key=lambda item: item[1],
            reverse=True,
        )

        top_label, top_confidence = pairs[0]
        top_confidence = float(top_confidence)

        margin = top_confidence - float(pairs[1][1]) if len(pairs) > 1 else top_confidence

        top_probabilities = {lbl: float(p) for lbl, p in pairs[:5]}

        if top_confidence < self._min_confidence:
            is_confident = False
            unconfident_reason = "LOW_CONFIDENCE"
        elif margin < self._min_margin:
            is_confident = False
            unconfident_reason = "AMBIGUOUS_MARGIN"
        else:
            is_confident = True
            unconfident_reason = None

        return SignPrediction(
            label=str(top_label),
            confidence=top_confidence,
            is_confident=is_confident,
            top_probabilities=top_probabilities,
            unconfident_reason=unconfident_reason,
        )
