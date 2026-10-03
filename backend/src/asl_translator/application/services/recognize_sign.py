"""Use case: orchestrate sign feature extraction and classification.

Coordinates FeatureExtractorPort and SignClassifierPort to produce domain
RecognitionResult objects. Pure application logic decoupled from concrete ML frameworks.
"""

from __future__ import annotations

from collections.abc import Sequence

from asl_translator.application.ports.recognition import FeatureExtractorPort, SignClassifierPort
from asl_translator.domain.recognition.models import RecognitionResult, SignPrediction
from asl_translator.domain.vision.models import NormalizedHand


class RecognizeSignUseCase:
    """Orchestrates feature extraction and classification on normalized hand poses."""

    def __init__(
        self,
        feature_extractor: FeatureExtractorPort,
        classifier: SignClassifierPort,
    ) -> None:
        self._feature_extractor = feature_extractor
        self._classifier = classifier

    def execute(
        self,
        hands: Sequence[NormalizedHand] | NormalizedHand | None,
        timestamp_ms: int | None = None,
    ) -> RecognitionResult:
        """Run feature extraction and sign classification for detected normalized hand(s).

        Args:
            hands: One or more NormalizedHand instances, or None / empty sequence
                if no hands were detected in the source frame.
            timestamp_ms: Optional source frame timestamp in milliseconds.

        Returns:
            RecognitionResult containing predictions for each recognized hand,
            or empty predictions if no hands were provided.
        """
        if hands is None:
            return RecognitionResult(predictions=(), timestamp_ms=timestamp_ms)

        hand_list = [hands] if isinstance(hands, NormalizedHand) else list(hands)

        if not hand_list:
            return RecognitionResult(predictions=(), timestamp_ms=timestamp_ms)

        predictions: list[SignPrediction] = []
        for hand in hand_list:
            features = self._feature_extractor.extract_features(hand)
            prediction = self._classifier.classify(features)
            predictions.append(prediction)

        return RecognitionResult(
            predictions=tuple(predictions),
            timestamp_ms=timestamp_ms,
        )
