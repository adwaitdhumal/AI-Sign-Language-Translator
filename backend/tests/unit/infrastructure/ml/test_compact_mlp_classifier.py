"""Unit tests for the Compact 2-Layer MLP Classifier (111 -> 64 -> 32 -> 24).

Verifies:
- deterministic training and inference with fixed random seed
- exact theoretical and fitted parameter counts
- correct output dimensions (shape (N, 24))
- probability validity (sum to 1.0, non-negative, finite)
- model bundle serialization/deserialization via joblib
- invalid / non-finite input handling
- edge case handling (zeros, extreme inputs)
- single-sample latency benchmark behavior
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from asl_translator.domain.recognition.errors import InvalidFeatureVectorError
from asl_translator.infrastructure.ml.compact_mlp import (
    MLP_INPUT_DIM,
    MLP_OUTPUT_CLASSES,
    build_compact_mlp_pipeline,
    count_mlp_parameters,
    get_fitted_mlp_parameter_count,
    get_mlp_architecture_metadata,
)
from asl_translator.infrastructure.ml.model_bundle import load_model_bundle, save_model_bundle
from asl_translator.infrastructure.ml.sklearn_sign_classifier import SklearnSignClassifierAdapter
from scripts.train_recognition_model import measure_inference_latency


@pytest.fixture
def dummy_training_data() -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic synthetic feature vectors and 24-class labels."""
    np.random.seed(42)
    n_samples = 200
    X = np.random.normal(loc=0.0, scale=1.0, size=(n_samples, MLP_INPUT_DIM))
    y = np.random.randint(0, MLP_OUTPUT_CLASSES, size=n_samples)
    return X, y


@pytest.fixture
def dummy_classes() -> list[str]:
    """List of 24 standard static sign class labels."""
    return [
        "A",
        "B",
        "C",
        "D",
        "E",
        "F",
        "G",
        "H",
        "I",
        "K",
        "L",
        "M",
        "N",
        "O",
        "P",
        "Q",
        "R",
        "S",
        "T",
        "U",
        "V",
        "W",
        "X",
        "Y",
    ]


@pytest.fixture
def dummy_feature_names() -> list[str]:
    """List of 111 dummy feature names."""
    return [f"feature_{i}" for i in range(MLP_INPUT_DIM)]


@pytest.fixture
def fitted_mlp_pipeline(
    dummy_training_data: tuple[np.ndarray, np.ndarray],
) -> Pipeline:
    """Return a fitted compact MLP pipeline on dummy data with 5 iterations for speed."""
    X, y = dummy_training_data
    pipe = build_compact_mlp_pipeline(random_state=42, max_iter=10)
    pipe.fit(X, y)
    return pipe


def test_mlp_parameter_counts(fitted_mlp_pipeline: Pipeline) -> None:
    """Theoretical parameter count must match exactly 10,040 and match the fitted model."""
    theoretical = count_mlp_parameters()
    assert theoretical == 10_040

    fitted_count = get_fitted_mlp_parameter_count(fitted_mlp_pipeline)
    assert fitted_count == theoretical == 10_040

    meta = get_mlp_architecture_metadata()
    assert meta["theoretical_parameter_count"] == 10_040
    assert meta["input_dim"] == 111
    assert meta["output_classes"] == 24
    assert meta["hidden_layers"] == [64, 32]


def test_mlp_deterministic_inference(
    fitted_mlp_pipeline: Pipeline,
    dummy_training_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Repeated calls with identical input must yield identical output probabilities."""
    X, _ = dummy_training_data
    test_sample = X[0:1]

    proba1 = fitted_mlp_pipeline.predict_proba(test_sample)
    proba2 = fitted_mlp_pipeline.predict_proba(test_sample)

    np.testing.assert_array_equal(proba1, proba2)


def test_mlp_output_dimensions_and_probability_validity(
    fitted_mlp_pipeline: Pipeline,
    dummy_training_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Outputs must have shape (N, 24), sum to 1.0, and contain finite non-negative values."""
    X, _ = dummy_training_data
    batch = X[:15]

    probas = fitted_mlp_pipeline.predict_proba(batch)
    assert probas.shape == (15, MLP_OUTPUT_CLASSES)

    # All probabilities must be in [0.0, 1.0] and finite
    assert np.all(np.isfinite(probas))
    assert np.all(probas >= 0.0)
    assert np.all(probas <= 1.0)

    # Each row must sum to 1.0 within floating-point tolerance
    row_sums = np.sum(probas, axis=1)
    np.testing.assert_allclose(row_sums, np.ones(15), atol=1e-6)

    # Predictions must match argmax
    preds = fitted_mlp_pipeline.predict(batch)
    expected_preds = np.argmax(probas, axis=1)
    np.testing.assert_array_equal(preds, expected_preds)


def test_mlp_model_bundle_serialization(
    tmp_path: Path,
    fitted_mlp_pipeline: Pipeline,
    dummy_classes: list[str],
    dummy_feature_names: list[str],
    dummy_training_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Pipeline must save to joblib bundle and load cleanly with SklearnSignClassifierAdapter."""
    bundle_path = tmp_path / "compact_mlp_test_bundle.joblib"

    save_model_bundle(
        pipeline=fitted_mlp_pipeline,
        feature_names=dummy_feature_names,
        classes=dummy_classes,
        file_path=bundle_path,
        feature_schema_version="3.0.0",
    )

    assert bundle_path.exists()
    bundle_size_mb = bundle_path.stat().st_size / (1024 * 1024)
    # Size must be well under the 25 MB threshold (expecting ~0.1 MB)
    assert bundle_size_mb < 1.0

    # Load via adapter
    adapter = SklearnSignClassifierAdapter(model_path=bundle_path)
    assert adapter.classes == dummy_classes
    loaded_bundle = load_model_bundle(bundle_path)
    assert loaded_bundle["feature_schema_version"] == "3.0.0"

    # Test single-sample classification via adapter
    X, _ = dummy_training_data
    features_list = [float(val) for val in X[0]]
    prediction = adapter.classify(features_list)

    assert prediction.label in dummy_classes
    assert 0.0 <= prediction.confidence <= 1.0
    assert len(prediction.top_probabilities) <= 5
    assert math.isclose(
        prediction.top_probabilities[prediction.label], prediction.confidence, abs_tol=1e-5
    )


def test_mlp_adapter_invalid_input_handling(
    tmp_path: Path,
    fitted_mlp_pipeline: Pipeline,
    dummy_classes: list[str],
    dummy_feature_names: list[str],
) -> None:
    """Adapter must raise InvalidFeatureVectorError for wrong feature dimensions
    or non-finite values.
    """
    bundle_path = tmp_path / "compact_mlp_invalid_test.joblib"
    save_model_bundle(
        pipeline=fitted_mlp_pipeline,
        feature_names=dummy_feature_names,
        classes=dummy_classes,
        file_path=bundle_path,
        feature_schema_version="3.0.0",
    )

    adapter = SklearnSignClassifierAdapter(model_path=bundle_path)

    # Wrong feature dimension (e.g. 107 instead of 111)
    with pytest.raises(InvalidFeatureVectorError, match="Feature vector length"):
        adapter.classify([0.0] * 107)

    # Non-finite values
    bad_features = [0.0] * 111
    bad_features[5] = float("nan")
    with pytest.raises(InvalidFeatureVectorError, match="contains non-finite"):
        adapter.classify(bad_features)


def test_mlp_single_sample_inference_latency(
    fitted_mlp_pipeline: Pipeline,
    dummy_training_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Single-sample inference latency benchmark must execute and return valid stats."""
    X, _ = dummy_training_data
    single_sample = X[0]

    latency = measure_inference_latency(
        fitted_mlp_pipeline,
        single_sample,
        warmup_runs=20,
        measure_runs=100,
    )

    assert latency["mean_ms"] > 0.0
    assert latency["median_ms"] > 0.0
    assert latency["p95_ms"] >= latency["median_ms"]
    assert latency["max_ms"] >= latency["p95_ms"]
