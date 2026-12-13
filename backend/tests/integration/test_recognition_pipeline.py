"""Integration tests for the end-to-end recognition pipeline.

Verifies: Raw DetectedHand -> Stage 2 normalize_hand -> Stage 3 GeometricFeatureExtractor
-> SklearnSignClassifierAdapter -> RecognizeSignUseCase -> RecognitionResult.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asl_translator.application.services.recognize_sign import RecognizeSignUseCase
from asl_translator.domain.vision.models import DetectedHand, Handedness, Landmark
from asl_translator.domain.vision.normalization import normalize_hand
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    TOTAL_FEATURE_DIM,
    GeometricFeatureExtractor,
)
from asl_translator.infrastructure.ml.model_bundle import save_model_bundle
from asl_translator.infrastructure.ml.sklearn_sign_classifier import SklearnSignClassifierAdapter
from tests.fixtures.sample_landmarks import make_canonical_right_hand_landmarks


@pytest.fixture
def trained_test_bundle(tmp_path: Path) -> Path:
    """Save a synthetic test model bundle for integration testing."""
    rng = np.random.RandomState(42)
    classes = ["A", "B", "C"]
    n_samples = 60

    X = rng.randn(n_samples, TOTAL_FEATURE_DIM)
    y = np.array([classes[i % len(classes)] for i in range(n_samples)])

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=42)),
        ]
    )
    pipe.fit(X, y)

    bundle_path = tmp_path / "integration_model.joblib"
    feature_names = [f"f_{i}" for i in range(TOTAL_FEATURE_DIM)]
    save_model_bundle(
        pipeline=pipe,
        feature_names=feature_names,
        classes=classes,
        file_path=bundle_path,
    )
    return bundle_path


def test_end_to_end_recognition_pipeline(trained_test_bundle: Path) -> None:
    """Raw detected hand flows through normalization, feature extraction, and classification."""
    raw_landmarks = tuple(
        Landmark(x=p.x * 2.0 + 10.0, y=p.y * 2.0 - 5.0, z=p.z * 2.0)
        for p in make_canonical_right_hand_landmarks()
    )
    detected_hand = DetectedHand(
        landmarks=raw_landmarks,
        handedness=Handedness.RIGHT,
        handedness_confidence=0.99,
    )

    # Stage 2: Domain normalization
    normalized_hand = normalize_hand(detected_hand)
    assert len(normalized_hand.landmarks) == 21

    # Stage 3: Feature extraction and classification
    extractor = GeometricFeatureExtractor()
    classifier = SklearnSignClassifierAdapter(
        model_path=trained_test_bundle,
        min_confidence=0.50,
        min_margin=0.10,
    )
    use_case = RecognizeSignUseCase(extractor, classifier)

    result = use_case.execute(normalized_hand, timestamp_ms=1000)

    assert len(result.predictions) == 1
    pred = result.primary_prediction
    assert pred is not None
    assert pred.label in ("A", "B", "C")
    assert 0.0 <= pred.confidence <= 1.0
    assert result.timestamp_ms == 1000


def test_pipeline_spatial_translation_invariance(trained_test_bundle: Path) -> None:
    """Translating the raw detected hand in camera space produces identical recognition."""
    base_lms = make_canonical_right_hand_landmarks()
    hand_a = DetectedHand(
        landmarks=base_lms,
        handedness=Handedness.RIGHT,
        handedness_confidence=0.99,
    )
    hand_b = DetectedHand(
        landmarks=tuple(Landmark(x=p.x + 50.0, y=p.y - 120.0, z=p.z + 15.0) for p in base_lms),
        handedness=Handedness.RIGHT,
        handedness_confidence=0.99,
    )

    norm_a = normalize_hand(hand_a)
    norm_b = normalize_hand(hand_b)

    extractor = GeometricFeatureExtractor()
    classifier = SklearnSignClassifierAdapter(
        model_path=trained_test_bundle,
        min_confidence=0.50,
        min_margin=0.10,
    )
    use_case = RecognizeSignUseCase(extractor, classifier)

    res_a = use_case.execute(norm_a)
    res_b = use_case.execute(norm_b)

    assert res_a.primary_prediction is not None
    assert res_b.primary_prediction is not None
    assert res_a.primary_prediction.label == res_b.primary_prediction.label
    assert (
        pytest.approx(res_a.primary_prediction.confidence, abs=1e-5)
        == res_b.primary_prediction.confidence
    )
