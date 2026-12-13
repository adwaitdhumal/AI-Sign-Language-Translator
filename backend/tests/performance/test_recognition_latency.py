"""Performance benchmark for static sign feature extraction and inference latency.

Adheres strictly to the Standardized Benchmarking Protocol (Stage 3 Specification Section 17):
- Batch size: 1 (single-frame stream simulation).
- Model load excluded (measured separately as cold-start initialization).
- Warm-up phase: Exactly 100 consecutive unmeasured iterations.
- Measurement phase: Exactly 1,000 consecutive iterations with high-resolution monotonic timing.
- Asserts mandatory latency constraints:
  - Feature extraction: mean < 1.0ms
  - Model inference: mean < 3.0ms, p95 < 5.0ms
  - Combined pipeline: mean < 5.0ms
- Reports complete distributions (Mean, Median, P95, P99, Min, Max).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asl_translator.application.services.recognize_sign import RecognizeSignUseCase
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    TOTAL_FEATURE_DIM,
    GeometricFeatureExtractor,
)
from asl_translator.infrastructure.ml.model_bundle import save_model_bundle
from asl_translator.infrastructure.ml.sklearn_sign_classifier import SklearnSignClassifierAdapter
from tests.fixtures.sample_landmarks import make_normalized_hand

logger = logging.getLogger(__name__)

WARMUP_RUNS = 100
MEASURE_RUNS = 1000

MAX_FEAT_MEAN_MS = 1.0
MAX_INFER_MEAN_MS = 3.0
MAX_INFER_P95_MS = 5.0
MAX_COMBINED_MEAN_MS = 5.0


@pytest.fixture(scope="module")
def benchmark_model_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a trained pipeline model bundle for latency benchmarking."""
    tmp_dir = tmp_path_factory.mktemp("benchmark_model")
    bundle_path = tmp_dir / "bench_model.joblib"

    rng = np.random.RandomState(42)
    classes = [chr(c) for c in range(ord("A"), ord("Y") + 1) if chr(c) not in ("J", "Z")]
    n_samples = len(classes) * 10

    X = rng.randn(n_samples, TOTAL_FEATURE_DIM)
    y = np.array([classes[i % len(classes)] for i in range(n_samples)])

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=42, max_iter=200)),
        ]
    )
    pipe.fit(X, y)

    feature_names = [f"f_{i}" for i in range(TOTAL_FEATURE_DIM)]
    save_model_bundle(
        pipeline=pipe,
        feature_names=feature_names,
        classes=classes,
        file_path=bundle_path,
    )
    return bundle_path


def _calculate_stats(durations_ns: list[int]) -> dict[str, float]:
    durations_ms = np.array(durations_ns, dtype=np.float64) / 1_000_000.0
    return {
        "mean": float(np.mean(durations_ms)),
        "median": float(np.median(durations_ms)),
        "p95": float(np.percentile(durations_ms, 95)),
        "p99": float(np.percentile(durations_ms, 99)),
        "min": float(np.min(durations_ms)),
        "max": float(np.max(durations_ms)),
    }


def test_standardized_recognition_latency_distribution(
    benchmark_model_bundle: Path,
) -> None:
    """Benchmark feature extraction, model inference, and combined use case latency."""
    hand = make_normalized_hand()
    extractor = GeometricFeatureExtractor()

    # Measure cold-start load time
    t_load_0 = time.perf_counter_ns()
    classifier = SklearnSignClassifierAdapter(benchmark_model_bundle)
    t_load_1 = time.perf_counter_ns()
    cold_start_load_ms = (t_load_1 - t_load_0) / 1_000_000.0
    assert cold_start_load_ms < 500.0, f"Cold start load {cold_start_load_ms:.2f}ms exceeds 500ms"

    use_case = RecognizeSignUseCase(extractor, classifier)

    # 1. Warm-up phase (100 runs)
    for _ in range(WARMUP_RUNS):
        _ = use_case.execute(hand)

    # 2. Measurement phase: Feature Extraction
    feat_durations_ns: list[int] = []
    features_cached: list[float] = []
    for _ in range(MEASURE_RUNS):
        t0 = time.perf_counter_ns()
        features_cached = extractor.extract_features(hand)
        t1 = time.perf_counter_ns()
        feat_durations_ns.append(t1 - t0)

    # 3. Measurement phase: Model Inference
    infer_durations_ns: list[int] = []
    for _ in range(MEASURE_RUNS):
        t0 = time.perf_counter_ns()
        _ = classifier.classify(features_cached)
        t1 = time.perf_counter_ns()
        infer_durations_ns.append(t1 - t0)

    # 4. Measurement phase: Combined End-to-End Pipeline
    combined_durations_ns: list[int] = []
    for _ in range(MEASURE_RUNS):
        t0 = time.perf_counter_ns()
        _ = use_case.execute(hand)
        t1 = time.perf_counter_ns()
        combined_durations_ns.append(t1 - t0)

    feat_stats = _calculate_stats(feat_durations_ns)
    infer_stats = _calculate_stats(infer_durations_ns)
    combined_stats = _calculate_stats(combined_durations_ns)

    print(
        "\n[LATENCY BENCHMARK REPORT - 1,000 Iterations, Batch=1]\n"
        f"Feature Extraction (T_feat): Mean={feat_stats['mean']:.3f}ms, "
        f"P50={feat_stats['median']:.3f}ms, P95={feat_stats['p95']:.3f}ms, "
        f"P99={feat_stats['p99']:.3f}ms, Min={feat_stats['min']:.3f}ms, "
        f"Max={feat_stats['max']:.3f}ms\n"
        f"Model Inference    (T_infer): Mean={infer_stats['mean']:.3f}ms, "
        f"P50={infer_stats['median']:.3f}ms, P95={infer_stats['p95']:.3f}ms, "
        f"P99={infer_stats['p99']:.3f}ms, Min={infer_stats['min']:.3f}ms, "
        f"Max={infer_stats['max']:.3f}ms\n"
        f"Combined Pipeline (T_comb):  Mean={combined_stats['mean']:.3f}ms, "
        f"P50={combined_stats['median']:.3f}ms, P95={combined_stats['p95']:.3f}ms, "
        f"P99={combined_stats['p99']:.3f}ms, Min={combined_stats['min']:.3f}ms, "
        f"Max={combined_stats['max']:.3f}ms\n"
        f"Cold-Start Model Load: {cold_start_load_ms:.2f}ms"
    )

    # Assertions per protocol
    assert (
        feat_stats["mean"] < MAX_FEAT_MEAN_MS
    ), f"Feature extraction mean {feat_stats['mean']:.3f}ms exceeds threshold {MAX_FEAT_MEAN_MS}ms"
    assert (
        infer_stats["mean"] < MAX_INFER_MEAN_MS
    ), f"Model inference mean {infer_stats['mean']:.3f}ms exceeds threshold {MAX_INFER_MEAN_MS}ms"
    assert (
        infer_stats["p95"] < MAX_INFER_P95_MS
    ), f"Model inference P95 {infer_stats['p95']:.3f}ms exceeds threshold {MAX_INFER_P95_MS}ms"
    assert combined_stats["mean"] < MAX_COMBINED_MEAN_MS, (
        f"Combined pipeline mean {combined_stats['mean']:.3f}ms exceeds "
        f"threshold {MAX_COMBINED_MEAN_MS}ms"
    )
