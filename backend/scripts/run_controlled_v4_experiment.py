"""Controlled ML Experiment: Feature Representation V3 vs V4.

Evaluates:
- Baseline: V3 (111 dimensions, schema 3.0.0)
- Candidate: V4 (111 dimensions, schema 4.0.0)

Under strictly controlled conditions:
- Dataset: backend/data/asl_static_landmarks.parquet
- Training: Signers A, C, E (33,357 samples)
- Validation: Signer B (13,809 samples)
- Test: Signer D strictly sequestered (never loaded or accessed)
- Classifier: StandardScaler() + LogisticRegression(C=1.0, max_iter=150, solver='lbfgs', random_state=42)
- Zero hyperparameter tuning, zero data augmentation.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure backend root is in sys.path
backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

# ruff: noqa: E402
import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.ml.dataset import PRIMARY_CLASSES
from asl_translator.infrastructure.ml.evaluation import evaluate_model_performance
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    EXPECTED_LANDMARK_COUNT,
    GeometricFeatureExtractorV3,
    GeometricFeatureExtractorV4,
)
from asl_translator.infrastructure.ml.model_bundle import save_model_bundle

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_controlled_v4_experiment")


def measure_inference_latency(
    pipeline: Pipeline,
    sample_features: np.ndarray,
    warmup_runs: int = 100,
    measure_runs: int = 1000,
) -> dict[str, float]:
    """Single-sample inference latency benchmark."""
    single_input = sample_features.reshape(1, -1)

    for _ in range(warmup_runs):
        _ = pipeline.predict_proba(single_input)

    durations_ns: list[int] = []
    for _ in range(measure_runs):
        t0 = time.perf_counter_ns()
        _ = pipeline.predict_proba(single_input)
        t1 = time.perf_counter_ns()
        durations_ns.append(t1 - t0)

    durations_ms = np.array(durations_ns, dtype=np.float64) / 1_000_000.0

    return {
        "mean_ms": float(np.mean(durations_ms)),
        "median_ms": float(np.median(durations_ms)),
        "p95_ms": float(np.percentile(durations_ms, 95)),
        "p99_ms": float(np.percentile(durations_ms, 99)),
        "min_ms": float(np.min(durations_ms)),
        "max_ms": float(np.max(durations_ms)),
    }


def row_to_normalized_hand(row: dict[str, Any]) -> NormalizedHand:
    """Convert flat parquet row dict into domain NormalizedHand."""
    landmarks: list[NormalizedLandmark] = []
    for i in range(EXPECTED_LANDMARK_COUNT):
        landmarks.append(
            NormalizedLandmark(
                x=float(row[f"landmark_{i}_x"]),
                y=float(row[f"landmark_{i}_y"]),
                z=float(row[f"landmark_{i}_z"]),
            )
        )

    handedness_str = str(row.get("handedness", "Unknown")).strip()
    if handedness_str.lower() == "left":
        handedness = Handedness.LEFT
    elif handedness_str.lower() == "right":
        handedness = Handedness.RIGHT
    else:
        handedness = Handedness.UNKNOWN

    return NormalizedHand(landmarks=tuple(landmarks), handedness=handedness)


def run_experiment() -> dict[str, Any]:
    dataset_path = backend_root / "data" / "asl_static_landmarks.parquet"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    logger.info("================================================================================")
    logger.info("STAGE 3 V4: CONTROLLED ML EXPERIMENT (V3 BASELINE vs V4 CANDIDATE)")
    logger.info("================================================================================")

    # 1. Integrity Check: Load strictly Signers A, B, C, E (Signer D filtered at PyArrow read)
    logger.info("Reading parquet table with strict Signer D exclusion filter...")
    table = pq.read_table(str(dataset_path), filters=[("signer_id", "in", ["A", "B", "C", "E"])])
    loaded_signers = set(table.column("signer_id").to_pylist())

    # Strict isolation assertions
    assert "D" not in loaded_signers, "CRITICAL LEAKAGE: Signer D present in loaded table!"
    assert loaded_signers == {"A", "B", "C", "E"}, f"Unexpected signers: {loaded_signers}"
    logger.info("Signer D isolation verified: Signer D was NOT loaded into memory.")

    rows: list[dict[str, Any]] = table.to_pylist()
    logger.info(f"Loaded {len(rows)} total samples for signers {sorted(loaded_signers)}.")

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    for r in rows:
        s = str(r["signer_id"])
        if s in ("A", "C", "E"):
            train_rows.append(r)
        elif s == "B":
            val_rows.append(r)

    # Sample counts verification
    assert len(train_rows) == 33357, f"Expected 33,357 train samples, got {len(train_rows)}"
    assert len(val_rows) == 13809, f"Expected 13,809 val samples, got {len(val_rows)}"

    # Check for duplicate sample IDs
    train_ids = [str(r["sample_id"]) for r in train_rows]
    val_ids = [str(r["sample_id"]) for r in val_rows]
    assert len(train_ids) == len(set(train_ids)), "Duplicate sample IDs detected in train partition!"
    assert len(val_ids) == len(set(val_ids)), "Duplicate sample IDs detected in val partition!"
    assert set(train_ids).isdisjoint(set(val_ids)), "Partition leakage: train and val IDs overlap!"
    logger.info("Sample count and ID uniqueness verified.")

    # Check classes
    classes = sorted(PRIMARY_CLASSES)
    y_train = np.array([str(r["label"]) for r in train_rows])
    y_val = np.array([str(r["label"]) for r in val_rows])

    assert sorted(set(y_train)) == classes, "Train partition missing target classes!"
    assert sorted(set(y_val)) == classes, "Validation partition missing target classes!"

    # 2. Extract Features
    logger.info("Converting rows to NormalizedHand instances...")
    hands_train = [row_to_normalized_hand(r) for r in train_rows]
    hands_val = [row_to_normalized_hand(r) for r in val_rows]

    logger.info("Extracting V3 features (111 dims)...")
    fe_v3 = GeometricFeatureExtractorV3()
    t0_fe_v3 = time.perf_counter()
    X_train_v3 = np.array([fe_v3.extract_features_array(h) for h in hands_train], dtype=np.float64)
    X_val_v3 = np.array([fe_v3.extract_features_array(h) for h in hands_val], dtype=np.float64)
    t_fe_v3 = time.perf_counter() - t0_fe_v3
    logger.info(f"V3 feature extraction completed in {t_fe_v3:.2f}s.")

    logger.info("Extracting V4 features (111 dims)...")
    fe_v4 = GeometricFeatureExtractorV4()
    t0_fe_v4 = time.perf_counter()
    X_train_v4 = np.array([fe_v4.extract_features_array(h) for h in hands_train], dtype=np.float64)
    X_val_v4 = np.array([fe_v4.extract_features_array(h) for h in hands_val], dtype=np.float64)
    t_fe_v4 = time.perf_counter() - t0_fe_v4
    logger.info(f"V4 feature extraction completed in {t_fe_v4:.2f}s.")

    # Parity verification: features 0..106 must match identically between V3 and V4
    np.testing.assert_allclose(X_train_v3[:, :107], X_train_v4[:, :107], atol=1e-12)
    np.testing.assert_allclose(X_val_v3[:, :107], X_val_v4[:, :107], atol=1e-12)
    logger.info("Feature parity verified: features 0..106 are bit-level identical between V3 and V4.")

    # 3. Model Training & Latency Benchmarking
    results: dict[str, Any] = {}

    for model_key, X_tr, X_v, fe in [
        ("V3_baseline", X_train_v3, X_val_v3, fe_v3),
        ("V4_candidate", X_train_v4, X_val_v4, fe_v4),
    ]:
        logger.info(f"\nTraining and evaluating {model_key}...")
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=1.0, max_iter=150, solver="lbfgs", random_state=42)),
        ])

        t_fit_start = time.perf_counter()
        pipeline.fit(X_tr, y_train)
        fit_time_sec = time.perf_counter() - t_fit_start

        # Inference on validation set
        y_pred = pipeline.predict(X_v)
        y_proba = pipeline.predict_proba(X_v)

        eval_metrics = evaluate_model_performance(y_val, y_pred, y_proba, classes)

        # Single-sample inference latency benchmark (100 warmup, 1000 measurement)
        latency = measure_inference_latency(pipeline, X_v[0], warmup_runs=100, measure_runs=1000)

        # Measure artifact size by saving to a temporary file
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_bundle_path = Path(tmp_dir) / f"{model_key}.joblib"
            save_model_bundle(
                pipeline=pipeline,
                feature_names=fe.get_feature_names(),
                classes=classes,
                file_path=tmp_bundle_path,
                feature_schema_version=fe.schema_version,
            )
            artifact_size_mb = os.path.getsize(tmp_bundle_path) / (1024 * 1024)

        results[model_key] = {
            "schema_version": fe.schema_version,
            "feature_dim": fe.feature_dim,
            "accuracy": eval_metrics.accuracy,
            "macro_precision": eval_metrics.macro_precision,
            "macro_recall": eval_metrics.macro_recall,
            "macro_f1": eval_metrics.macro_f1,
            "worst_recall": eval_metrics.worst_recall,
            "worst_class": eval_metrics.worst_class,
            "brier_score": eval_metrics.brier_score,
            "training_time_sec": fit_time_sec,
            "latency_mean_ms": latency["mean_ms"],
            "latency_median_ms": latency["median_ms"],
            "latency_p95_ms": latency["p95_ms"],
            "artifact_size_mb": artifact_size_mb,
            "per_class_metrics": eval_metrics.per_class_metrics,
            "confusion_matrix": eval_metrics.confusion_matrix,
            "classes": classes,
        }

    return results


if __name__ == "__main__":
    res = run_experiment()
    output_json = backend_root / "models" / "v4_controlled_experiment_report.json"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nExperiment complete. Results saved to {output_json}")

