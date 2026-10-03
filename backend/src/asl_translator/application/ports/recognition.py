"""Ports (interfaces) for static sign recognition and feature extraction.

Any concrete feature extractor or machine learning classifier adapter
must implement these protocols and translate its own library-specific
exceptions (e.g. NumPy, scikit-learn, joblib) into application- or
domain-level errors, keeping infrastructure concerns decoupled.
"""

from __future__ import annotations

from typing import Protocol

from asl_translator.domain.recognition.models import SignPrediction
from asl_translator.domain.vision.models import NormalizedHand


class FeatureExtractorPort(Protocol):
    """Transforms normalized hand landmarks into a fixed-dimension feature vector."""

    def extract_features(self, hand: NormalizedHand) -> list[float]:
        """Extract a fixed-dimension, canonical feature vector from normalized landmarks.

        Args:
            hand: A NormalizedHand instance with verified normalized landmarks
                and handedness.

        Returns:
            A list of float feature values (107 features for the approved Stage 3 schema).

        Raises:
            EmptyLandmarksError: If hand has no landmarks.
            InvalidFeatureVectorError: If input landmarks are malformed or output
                feature vector contains invalid values.
        """
        ...


class SignClassifierPort(Protocol):
    """Classifies an engineered feature vector into a sign prediction."""

    def classify(self, features: list[float]) -> SignPrediction:
        """Classify a single feature vector into a SignPrediction.

        Args:
            features: A list of float feature values matching the model's feature schema.

        Returns:
            A SignPrediction containing predicted label, calibrated confidence,
            is_confident flag, and class probabilities.

        Raises:
            InvalidFeatureVectorError: If features length doesn't match expected schema.
            InferenceError: If model classification or probability estimation fails.
        """
        ...
