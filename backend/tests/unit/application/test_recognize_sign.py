"""Unit tests for RecognizeSignUseCase (application/services)."""

from __future__ import annotations

import pytest

from asl_translator.application.errors import InferenceError
from asl_translator.application.services.recognize_sign import RecognizeSignUseCase
from asl_translator.domain.recognition.errors import InvalidFeatureVectorError
from asl_translator.domain.recognition.models import SignPrediction
from tests.fixtures.fake_recognition import FakeFeatureExtractor, FakeSignClassifier
from tests.fixtures.sample_landmarks import make_normalized_hand


def test_execute_with_none_returns_empty_result() -> None:
    """None hands returns an empty RecognitionResult without calling ports."""
    extractor = FakeFeatureExtractor()
    classifier = FakeSignClassifier()
    use_case = RecognizeSignUseCase(extractor, classifier)

    result = use_case.execute(None, timestamp_ms=123)

    assert result.predictions == ()
    assert result.primary_prediction is None
    assert result.is_confident is False
    assert result.timestamp_ms == 123
    assert extractor.received_hands == []
    assert classifier.received_features == []


def test_execute_with_empty_hands_returns_empty_result() -> None:
    """Empty hands list returns empty RecognitionResult without calling ports."""
    extractor = FakeFeatureExtractor()
    classifier = FakeSignClassifier()
    use_case = RecognizeSignUseCase(extractor, classifier)

    result = use_case.execute([], timestamp_ms=456)

    assert result.predictions == ()
    assert result.primary_prediction is None
    assert result.is_confident is False
    assert result.timestamp_ms == 456
    assert extractor.received_hands == []
    assert classifier.received_features == []


def test_execute_single_hand_orchestration() -> None:
    """Single hand flows through extractor and classifier correctly."""
    extractor = FakeFeatureExtractor(result=[0.5] * 107)
    expected_pred = SignPrediction(
        label="B",
        confidence=0.92,
        is_confident=True,
        top_probabilities={"B": 0.92, "D": 0.08},
    )
    classifier = FakeSignClassifier(prediction=expected_pred)
    use_case = RecognizeSignUseCase(extractor, classifier)

    hand = make_normalized_hand()
    result = use_case.execute(hand, timestamp_ms=789)

    assert len(result.predictions) == 1
    assert result.primary_prediction == expected_pred
    assert result.is_confident is True
    assert result.timestamp_ms == 789
    assert extractor.received_hands == [hand]
    assert classifier.received_features == [[0.5] * 107]


def test_execute_multiple_hands_orchestration() -> None:
    """Multiple hands are each processed and aggregated into RecognitionResult."""
    extractor = FakeFeatureExtractor(result=[0.1] * 107)
    pred = SignPrediction(
        label="C",
        confidence=0.88,
        is_confident=True,
        top_probabilities={"C": 0.88},
    )
    classifier = FakeSignClassifier(prediction=pred)
    use_case = RecognizeSignUseCase(extractor, classifier)

    hand1 = make_normalized_hand()
    hand2 = make_normalized_hand()
    result = use_case.execute([hand1, hand2], timestamp_ms=999)

    assert len(result.predictions) == 2
    assert len(extractor.received_hands) == 2
    assert len(classifier.received_features) == 2


def test_extractor_error_propagates() -> None:
    """Errors raised by the feature extractor port propagate out of execute()."""
    extractor = FakeFeatureExtractor(error=InvalidFeatureVectorError("Feature failure"))
    classifier = FakeSignClassifier()
    use_case = RecognizeSignUseCase(extractor, classifier)

    hand = make_normalized_hand()
    with pytest.raises(InvalidFeatureVectorError, match="Feature failure"):
        use_case.execute(hand)


def test_classifier_error_propagates() -> None:
    """Errors raised by the classifier port propagate out of execute()."""
    extractor = FakeFeatureExtractor()
    classifier = FakeSignClassifier(error=InferenceError("Inference crash"))
    use_case = RecognizeSignUseCase(extractor, classifier)

    hand = make_normalized_hand()
    with pytest.raises(InferenceError, match="Inference crash"):
        use_case.execute(hand)
