"""Unit tests for SklearnSignClassifierAdapter and model bundle persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asl_translator.application.errors import IncompatibleModelError, ModelLoadError
from asl_translator.domain.recognition.errors import InvalidFeatureVectorError
from asl_translator.infrastructure.ml.model_bundle import (
    FEATURE_SCHEMA_VERSION,
    MODEL_BUNDLE_VERSION,
    load_model_bundle,
    save_model_bundle,
)
from asl_translator.infrastructure.ml.sklearn_sign_classifier import SklearnSignClassifierAdapter

NUM_FEATURES = 107


@pytest.fixture
def dummy_pipeline_and_bundle(tmp_path: Path) -> Path:
    """Create a minimal synthetic pipeline and save as a model bundle for testing."""
    rng = np.random.RandomState(42)
    classes = ["A", "B", "C"]
    n_samples = 60

    X = rng.randn(n_samples, NUM_FEATURES)
    y = np.array([classes[i % len(classes)] for i in range(n_samples)])

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=42)),
        ]
    )
    pipe.fit(X, y)

    feature_names = [f"feature_{i}" for i in range(NUM_FEATURES)]
    bundle_path = tmp_path / "test_model_bundle.joblib"

    save_model_bundle(
        pipeline=pipe,
        feature_names=feature_names,
        classes=classes,
        file_path=bundle_path,
        metadata={"macro_f1": 0.99, "algorithm": "LogisticRegression"},
    )
    return bundle_path


def test_save_and_load_model_bundle(dummy_pipeline_and_bundle: Path) -> None:
    """Bundle saves and loads with verified dictionary keys and metadata."""
    bundle = load_model_bundle(dummy_pipeline_and_bundle)

    assert bundle["model_version"] == MODEL_BUNDLE_VERSION
    assert bundle["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    assert len(bundle["feature_names"]) == NUM_FEATURES
    assert bundle["classes"] == ["A", "B", "C"]
    assert "pipeline" in bundle
    assert bundle["metadata"]["algorithm"] == "LogisticRegression"


def test_load_missing_model_file_raises_model_load_error(tmp_path: Path) -> None:
    """Missing model bundle file raises ModelLoadError."""
    missing_path = tmp_path / "non_existent.joblib"
    with pytest.raises(ModelLoadError, match="Model file not found"):
        load_model_bundle(missing_path)

    with pytest.raises(ModelLoadError):
        SklearnSignClassifierAdapter(missing_path)


def test_load_corrupt_model_file_raises_model_load_error(tmp_path: Path) -> None:
    """Corrupted bytes in model file raise ModelLoadError."""
    corrupt_file = tmp_path / "corrupt.joblib"
    corrupt_file.write_bytes(b"NOT_A_VALID_JOBLIB_FILE_GARBAGE_BYTES")

    with pytest.raises(ModelLoadError, match="Failed to read/unpickle"):
        load_model_bundle(corrupt_file)

    with pytest.raises(ModelLoadError):
        SklearnSignClassifierAdapter(corrupt_file)


def test_incompatible_feature_schema_version_raises(tmp_path: Path) -> None:
    """Mismatched schema version raises IncompatibleModelError."""
    bad_bundle_path = tmp_path / "bad_schema.joblib"
    bundle: dict[str, Any] = {
        "model_version": "1.0.0",
        "feature_schema_version": "99.0.0",
        "feature_names": ["f1"],
        "classes": ["A"],
        "pipeline": None,
        "metadata": {},
    }
    joblib.dump(bundle, bad_bundle_path)

    with pytest.raises(IncompatibleModelError, match="Incompatible feature schema version"):
        load_model_bundle(bad_bundle_path)

    with pytest.raises(IncompatibleModelError):
        SklearnSignClassifierAdapter(bad_bundle_path)


def test_classifier_adapter_happy_path(dummy_pipeline_and_bundle: Path) -> None:
    """Adapter loads valid bundle and classifies feature vector."""
    adapter = SklearnSignClassifierAdapter(
        dummy_pipeline_and_bundle, min_confidence=0.50, min_margin=0.10
    )

    rng = np.random.RandomState(42)
    sample_features = rng.randn(NUM_FEATURES).tolist()

    pred = adapter.classify(sample_features)

    assert pred.label in adapter.classes
    assert 0.0 <= pred.confidence <= 1.0
    assert len(pred.top_probabilities) > 0
    assert isinstance(pred.is_confident, bool)


def test_classifier_adapter_feature_dimension_mismatch(dummy_pipeline_and_bundle: Path) -> None:
    """Feature vectors of incorrect length raise InvalidFeatureVectorError."""
    adapter = SklearnSignClassifierAdapter(dummy_pipeline_and_bundle)

    too_short = [0.1] * (NUM_FEATURES - 1)
    with pytest.raises(InvalidFeatureVectorError, match="does not match expected length"):
        adapter.classify(too_short)

    too_long = [0.1] * (NUM_FEATURES + 1)
    with pytest.raises(InvalidFeatureVectorError, match="does not match expected length"):
        adapter.classify(too_long)


def test_classifier_adapter_non_finite_values_raise(dummy_pipeline_and_bundle: Path) -> None:
    """NaN or Inf in features raise InvalidFeatureVectorError."""
    adapter = SklearnSignClassifierAdapter(dummy_pipeline_and_bundle)

    nan_features = [0.1] * NUM_FEATURES
    nan_features[10] = float("nan")
    with pytest.raises(InvalidFeatureVectorError, match="non-finite value"):
        adapter.classify(nan_features)

    inf_features = [0.1] * NUM_FEATURES
    inf_features[20] = float("inf")
    with pytest.raises(InvalidFeatureVectorError, match="non-finite value"):
        adapter.classify(inf_features)


def test_classifier_adapter_threshold_logic(dummy_pipeline_and_bundle: Path) -> None:
    """Test confidence and margin thresholding rules."""
    adapter_strict = SklearnSignClassifierAdapter(
        dummy_pipeline_and_bundle,
        min_confidence=0.999,  # Intentionally very high to force LOW_CONFIDENCE
        min_margin=0.01,
    )

    sample_features = [0.1] * NUM_FEATURES
    pred = adapter_strict.classify(sample_features)
    assert pred.is_confident is False
    assert pred.unconfident_reason == "LOW_CONFIDENCE"

    adapter_high_margin = SklearnSignClassifierAdapter(
        dummy_pipeline_and_bundle,
        min_confidence=0.10,
        min_margin=0.999,  # Intentionally very high to force AMBIGUOUS_MARGIN
    )
    pred_margin = adapter_high_margin.classify(sample_features)
    assert pred_margin.is_confident is False
    assert pred_margin.unconfident_reason == "AMBIGUOUS_MARGIN"
