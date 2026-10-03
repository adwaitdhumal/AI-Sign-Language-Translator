"""Domain models for sign recognition results and confidence scoring.

These are framework-independent value objects (pure standard library),
following the project's hexagonal architecture principles.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SignPrediction:
    """Prediction result for a single recognized hand pose.

    Attributes:
        label: Recognized sign or character label (e.g. 'A', 'B', etc.).
        confidence: Posterior probability of the predicted label in [0.0, 1.0].
        is_confident: True if the prediction satisfies both minimum confidence
            and ambiguity margin thresholds.
        top_probabilities: Mapping of class labels to predicted probabilities,
            sorted descending by probability.
        unconfident_reason: Explicit machine-readable reason when is_confident
            is False (e.g. 'LOW_CONFIDENCE', 'AMBIGUOUS_MARGIN'), or None when
            the prediction is confident.
    """

    label: str
    confidence: float
    is_confident: bool
    top_probabilities: dict[str, float]
    unconfident_reason: str | None = None


@dataclass(frozen=True, slots=True)
class RecognitionResult:
    """The complete result of running sign recognition on a frame.

    Attributes:
        predictions: Tuple of predictions, one per recognized hand.
            Empty if no hand was present or recognized.
        timestamp_ms: Optional source frame timestamp in milliseconds.
    """

    predictions: tuple[SignPrediction, ...]
    timestamp_ms: int | None = None

    @property
    def primary_prediction(self) -> SignPrediction | None:
        """The top prediction from the primary hand, or None if empty."""
        return self.predictions[0] if self.predictions else None

    @property
    def is_confident(self) -> bool:
        """True if there is at least one prediction and the primary prediction is confident."""
        if not self.predictions:
            return False
        return self.predictions[0].is_confident
