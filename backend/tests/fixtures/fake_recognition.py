"""Test doubles for FeatureExtractorPort and SignClassifierPort.

Enables application use-case unit tests to run in isolation without scikit-learn
model bundles or NumPy computations.
"""

from __future__ import annotations

from asl_translator.application.ports.recognition import FeatureExtractorPort, SignClassifierPort
from asl_translator.domain.recognition.models import SignPrediction
from asl_translator.domain.vision.models import NormalizedHand


class FakeFeatureExtractor(FeatureExtractorPort):
    """Returns a pre-configured feature vector or raises an error."""

    def __init__(
        self,
        result: list[float] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._result = result if result is not None else [0.0] * 107
        self._error = error
        self.received_hands: list[NormalizedHand] = []

    def extract_features(self, hand: NormalizedHand) -> list[float]:
        self.received_hands.append(hand)
        if self._error is not None:
            raise self._error
        return list(self._result)


class FakeSignClassifier(SignClassifierPort):
    """Returns a pre-configured SignPrediction or raises an error."""

    def __init__(
        self,
        prediction: SignPrediction | None = None,
        error: Exception | None = None,
    ) -> None:
        self._prediction = (
            prediction
            if prediction is not None
            else SignPrediction(
                label="A",
                confidence=0.95,
                is_confident=True,
                top_probabilities={"A": 0.95, "B": 0.05},
            )
        )
        self._error = error
        self.received_features: list[list[float]] = []

    def classify(self, features: list[float]) -> SignPrediction:
        self.received_features.append(features)
        if self._error is not None:
            raise self._error
        return self._prediction
