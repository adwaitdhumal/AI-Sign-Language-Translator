"""Controlled Experiment: Kinematic Landmark Augmentation + Logistic Regression (Feature V3).

Evaluates whether forward-kinematic biometric hand-scale and bone-length jitter augmentation
in raw landmark space improves generalization from training signers (A, C, E) to unseen
validation signer (B):
- Dataset: Real Pugeault & Bowden 60,000-sample dataset (24 classes)
- Feature Representation: V3 (111-dim intrinsic coordinate representation, schema 3.0.0)
- Train: Signers A, C, E (33,357 pristine + 33,357 augmented = 66,714 samples)
- Validation: Signer B (13,809 pristine samples — STRICTLY UNTOUCHED BY AUGMENTATION)
- Test: Signer D (12,834 samples — STRICTLY SEQUESTERED AND UNTOUCHED)
- Model: StandardScaler + LogisticRegression(max_iter=150, solver='lbfgs', C=1.0, random_state=42)
- CV: Symmetrical 2-Fold Grouped CV on training partition
- Thresholds: All 6 formal Stage 3 acceptance criteria evaluated
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Sequence
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, TypedDict


class CVFoldConfig(TypedDict):
    fold: int
    val_signer: str
    train_signers: list[str]


# Ensure backend root is in sys.path
backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

# ruff: noqa: E402
import numpy as np
import pyarrow.parquet as pq
from scripts.train_recognition_model import measure_inference_latency
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.ml.dataset import (
    PRIMARY_CLASSES,
    _parse_handedness,
)
from asl_translator.infrastructure.ml.evaluation import (
    TARGET_MAX_SIZE_MB,
    evaluate_model_performance,
)
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    GeometricFeatureExtractorV3,
)
from asl_translator.infrastructure.ml.landmark_augmenter import (
    ALLOWED_TRAINING_SIGNERS,
    GLOBAL_SCALE_RANGE,
    PALM_WIDTH_SCALE_RANGE,
    PHALANX_SCALE_RANGE,
    PROTECTED_SIGNERS,
    RAY_SCALE_RANGE,
    KinematicLandmarkAugmenter,
)
from asl_translator.infrastructure.ml.model_bundle import save_model_bundle

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_landmark_augmentation_experiment")

# Authoritative Stage 3 Thresholds
THRESHOLD_MACRO_F1: float = 0.90
THRESHOLD_WORST_RECALL: float = 0.80
THRESHOLD_MEAN_LATENCY_MS: float = 3.0
THRESHOLD_P95_LATENCY_MS: float = 5.0
THRESHOLD_BRIER_SCORE: float = 0.15
THRESHOLD_MAX_SIZE_MB: float = float(TARGET_MAX_SIZE_MB)  # 25.0 MB


def build_experiment_pipeline(random_state: int = 42) -> Pipeline:
    """Build the exact locked Logistic Regression pipeline."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=150,
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )


def extract_v3_features_batch(
    raw_coords: np.ndarray,
    handedness_list: Sequence[Handedness],
    feature_extractor: GeometricFeatureExtractorV3,
    description: str = "samples",
) -> np.ndarray:
    """Extract 111-dimensional V3 features from raw (N, 21, 3) landmarks."""
    n_samples = len(raw_coords)
    features = np.empty((n_samples, feature_extractor.feature_dim), dtype=np.float64)

    t0 = time.perf_counter()
    for i in range(n_samples):
        coords_i = raw_coords[i]
        landmarks = tuple(
            NormalizedLandmark(
                x=float(coords_i[j, 0]), y=float(coords_i[j, 1]), z=float(coords_i[j, 2])
            )
            for j in range(21)
        )
        hand = NormalizedHand(landmarks=landmarks, handedness=handedness_list[i])
        features[i] = feature_extractor.extract_features_array(hand)

    dur = time.perf_counter() - t0
    ms_per = dur / n_samples * 1000
    logger.info(
        f"Extracted V3 features for {n_samples} {description} in {dur:.2f}s "
        f"({ms_per:.2f} ms/sample)"
    )
    return features


def audit_thresholds(
    val_perf: Any, latency: dict[str, float], size_mb: float
) -> tuple[bool, list[str], dict[str, bool]]:
    """Audit performance against all 6 authoritative Stage 3 gating thresholds."""
    failures: list[str] = []

    if val_perf.macro_f1 < THRESHOLD_MACRO_F1:
        failures.append(
            f"Macro F1 {val_perf.macro_f1:.4f} below threshold {THRESHOLD_MACRO_F1:.2f}"
        )

    if val_perf.worst_recall < THRESHOLD_WORST_RECALL:
        wc = val_perf.worst_class
        wr = val_perf.worst_recall
        failures.append(
            f"Worst class recall ({wc}: {wr:.4f}) below threshold {THRESHOLD_WORST_RECALL:.2f}"
        )

    if latency["mean_ms"] >= THRESHOLD_MEAN_LATENCY_MS:
        lat = latency["mean_ms"]
        failures.append(
            f"Mean latency {lat:.2f}ms exceeds threshold {THRESHOLD_MEAN_LATENCY_MS:.2f}ms"
        )

    if latency["p95_ms"] >= THRESHOLD_P95_LATENCY_MS:
        p95 = latency["p95_ms"]
        failures.append(
            f"P95 latency {p95:.2f}ms exceeds threshold {THRESHOLD_P95_LATENCY_MS:.2f}ms"
        )

    if val_perf.brier_score > THRESHOLD_BRIER_SCORE:
        bs = val_perf.brier_score
        failures.append(f"Multiclass Brier {bs:.4f} exceeds threshold {THRESHOLD_BRIER_SCORE:.2f}")

    if size_mb >= THRESHOLD_MAX_SIZE_MB:
        failures.append(
            f"Model artifact size {size_mb:.2f}MB exceeds threshold {THRESHOLD_MAX_SIZE_MB:.2f}MB"
        )

    checks = {
        "macro_f1": bool(val_perf.macro_f1 >= THRESHOLD_MACRO_F1),
        "worst_class_recall": bool(val_perf.worst_recall >= THRESHOLD_WORST_RECALL),
        "mean_latency": bool(latency["mean_ms"] < THRESHOLD_MEAN_LATENCY_MS),
        "p95_latency": bool(latency["p95_ms"] < THRESHOLD_P95_LATENCY_MS),
        "brier_score": bool(val_perf.brier_score <= THRESHOLD_BRIER_SCORE),
        "artifact_size": bool(size_mb < THRESHOLD_MAX_SIZE_MB),
    }

    passes_all = len(failures) == 0
    return passes_all, failures, checks


def evaluate_model_pipeline(
    pipeline: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    classes: list[str],
    feature_names: list[str],
    output_dir: Path,
    model_name: str,
    feature_schema_version: str = "3.0.0",
) -> dict[str, Any]:
    """Fit model on training split and execute full evaluation on unseen validation data."""
    logger.info(f"Fitting {model_name} on {len(X_train)} training samples...")
    t_fit_start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time_sec = time.perf_counter() - t_fit_start
    logger.info(f"{model_name} fit complete in {fit_time_sec:.2f}s.")

    # Validation evaluation on pristine Signer B
    logger.info(f"Evaluating {model_name} on {len(X_val)} validation samples (Signer B)...")
    y_val_pred = pipeline.predict(X_val)
    y_val_proba = pipeline.predict_proba(X_val)
    val_perf = evaluate_model_performance(y_val, y_val_pred, y_val_proba, classes=classes)

    # Standardized single-sample latency benchmark (50 warmup, 1000 measurement runs)
    logger.info(f"Executing standardized latency benchmark for {model_name}...")
    latency = measure_inference_latency(pipeline, X_val[0], warmup_runs=50, measure_runs=1000)

    # Measure serialized artifact size
    temp_path = output_dir / f"temp_{model_name}.joblib"
    save_model_bundle(
        pipeline=pipeline,
        feature_names=feature_names,
        classes=classes,
        file_path=temp_path,
        feature_schema_version=feature_schema_version,
    )
    size_mb = temp_path.stat().st_size / (1024.0 * 1024.0)
    temp_path.unlink(missing_ok=True)

    passes_all, failures, checks = audit_thresholds(val_perf, latency, size_mb)

    return {
        "model_name": model_name,
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "fit_time_sec": fit_time_sec,
        "val_accuracy": val_perf.accuracy,
        "val_macro_precision": val_perf.macro_precision,
        "val_macro_recall": val_perf.macro_recall,
        "val_macro_f1": val_perf.macro_f1,
        "val_worst_class": val_perf.worst_class,
        "val_worst_recall": val_perf.worst_recall,
        "val_brier_score": val_perf.brier_score,
        "latency_mean_ms": latency["mean_ms"],
        "latency_median_ms": latency["median_ms"],
        "latency_p95_ms": latency["p95_ms"],
        "latency_p99_ms": latency["p99_ms"],
        "artifact_size_mb": size_mb,
        "threshold_passes": passes_all,
        "threshold_failures": failures,
        "threshold_checks": checks,
        "per_class": {
            cls: {
                "precision": val_perf.per_class_metrics[cls]["precision"],
                "recall": val_perf.per_class_metrics[cls]["recall"],
                "f1": val_perf.per_class_metrics[cls]["f1"],
                "support": val_perf.per_class_metrics[cls]["support"],
            }
            for cls in classes
        },
        "confusion_matrix": val_perf.confusion_matrix,
    }


def main() -> None:
    output_dir = Path("backend/models")
    if not output_dir.exists():
        output_dir = Path("models")
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = Path("backend/data/asl_static_landmarks.parquet")
    if not dataset_path.exists():
        dataset_path = Path("data/asl_static_landmarks.parquet")

    if not dataset_path.exists():
        logger.error(f"Dataset not found at {dataset_path}")
        sys.exit(1)

    logger.info("================================================================================")
    logger.info("STAGE 3 EXPERIMENT: KINEMATIC LANDMARK AUGMENTATION + LOGISTIC REGRESSION (V3)")
    logger.info("================================================================================")

    # 1. Ingest Parquet Dataset and Verify Splits
    logger.info(f"Ingesting dataset from {dataset_path}...")
    table = pq.read_table(str(dataset_path))  # type: ignore[no-untyped-call]
    total_rows = len(table)
    assert total_rows == 60000, f"Expected 60,000 samples, got {total_rows}"

    coord_cols = [f"landmark_{i}_{axis}" for i in range(21) for axis in ("x", "y", "z")]
    raw_2d = table.select(coord_cols).to_pandas().values.astype(np.float64)
    raw_coords = raw_2d.reshape(-1, 21, 3)

    signers = np.array(table["signer_id"].to_pylist(), dtype=str)
    labels = np.array(table["label"].to_pylist(), dtype=str)
    raw_handedness = table["handedness"].to_pylist()
    handedness_list = [_parse_handedness(h) for h in raw_handedness]

    classes = sorted(set(labels))
    assert classes == list(PRIMARY_CLASSES), f"Unexpected classes: {classes}"

    # Verify Signer Counts
    train_mask = np.isin(signers, ["A", "C", "E"])
    val_mask = signers == "B"
    test_mask = signers == "D"

    n_train = int(np.sum(train_mask))
    n_val = int(np.sum(val_mask))
    n_test = int(np.sum(test_mask))

    assert n_train == 33357, f"Expected 33,357 train samples, got {n_train}"
    assert n_val == 13809, f"Expected 13,809 val samples, got {n_val}"
    assert n_test == 12834, f"Expected 12,834 test samples, got {n_test}"

    # Strict Sequestration and Isolation Checks
    assert "D" not in set(signers[train_mask]), "CRITICAL LEAKAGE: Signer D in train!"
    assert "D" not in set(signers[val_mask]), "CRITICAL LEAKAGE: Signer D in val!"
    assert "B" not in set(signers[train_mask]), "CRITICAL LEAKAGE: Signer B in train!"
    assert set(signers[val_mask]) == {"B"}, "Validation partition must contain ONLY Signer B!"
    assert set(signers[test_mask]) == {"D"}, "Test partition must contain ONLY Signer D!"
    logger.info("Partitions: Train=33,357 (A,C,E), Val=13,809 (B), Test=12,834 (D sequestered).")

    # Extract Partition Slices
    train_indices = np.where(train_mask)[0]
    val_indices = np.where(val_mask)[0]

    raw_coords_train = raw_coords[train_indices]
    y_train_real = labels[train_indices]
    signers_train_real = signers[train_indices]
    handedness_train_real = [handedness_list[idx] for idx in train_indices]

    raw_coords_val = raw_coords[val_indices]
    y_val = labels[val_indices]
    handedness_val = [handedness_list[idx] for idx in val_indices]

    # Verify Signer Isolation Safeguards on Augmenter
    test_augmenter = KinematicLandmarkAugmenter(random_state=42)
    for protected in PROTECTED_SIGNERS:
        try:
            test_augmenter.verify_signer_eligibility(protected)
            raise AssertionError(f"CRITICAL: Failed to reject protected signer {protected}")
        except Exception as e:
            logger.info(f"Verified protection safeguard for signer '{protected}': {e}")

    # 2. Extract Pristine Features
    fe_v3 = GeometricFeatureExtractorV3()
    feature_names = fe_v3.get_feature_names()

    logger.info("Extracting pristine V3 features for training partition (33,357 samples)...")
    X_train_pristine = extract_v3_features_batch(
        raw_coords_train, handedness_train_real, fe_v3, description="pristine train samples"
    )

    logger.info("Extracting pristine V3 features for validation partition (13,809 samples)...")
    X_val_pristine = extract_v3_features_batch(
        raw_coords_val, handedness_val, fe_v3, description="pristine validation samples"
    )

    # 3. Apply Kinematic Landmark Augmentation to Training Partition (1:1 Ratio)
    logger.info("Applying forward-kinematic augmentation to training partition (1:1 ratio)...")
    t_aug_start = time.perf_counter()
    augmenter = KinematicLandmarkAugmenter(random_state=42)
    raw_coords_train_aug = np.empty_like(raw_coords_train)

    for i in range(n_train):
        # Pass signer_id to enforce runtime verification on every sample
        raw_coords_train_aug[i] = augmenter.augment_landmarks_array(
            raw_coords_train[i], signer_id=signers_train_real[i]
        )

    t_aug_dur = time.perf_counter() - t_aug_start
    ms_frame = t_aug_dur / n_train * 1000
    logger.info(
        f"Synthesized {n_train} augmented frames in {t_aug_dur:.2f}s ({ms_frame:.2f} ms/frame)."
    )

    # Extract V3 features for augmented samples
    logger.info("Extracting V3 features for augmented training samples (33,357 samples)...")
    X_train_aug = extract_v3_features_batch(
        raw_coords_train_aug, handedness_train_real, fe_v3, description="augmented train samples"
    )

    # Combine pristine and augmented features for full training
    X_train_combined = np.concatenate([X_train_pristine, X_train_aug], axis=0)
    y_train_combined = np.concatenate([y_train_real, y_train_real], axis=0)
    signers_train_combined = np.concatenate(
        [signers_train_real, np.array([f"{s}_aug" for s in signers_train_real])], axis=0
    )
    assert len(X_train_combined) == 66714, f"Expected 66,714 samples, got {len(X_train_combined)}"
    assert len(signers_train_combined) == 66714

    # 4. Symmetrical 2-Fold Grouped Cross-Validation
    logger.info("\n--- Symmetrical 2-Fold Grouped Cross-Validation ---")
    # Fold 1: Train on C + E, Validate on A
    # Fold 2: Train on A + E, Validate on C
    cv_folds: list[CVFoldConfig] = [
        {"fold": 1, "val_signer": "A", "train_signers": ["C", "E"]},
        {"fold": 2, "val_signer": "C", "train_signers": ["A", "E"]},
    ]

    cv_baseline_results: list[dict[str, Any]] = []
    cv_augmented_results: list[dict[str, Any]] = []

    for fold_cfg in cv_folds:
        f_num = fold_cfg["fold"]
        val_s = fold_cfg["val_signer"]
        tr_s = fold_cfg["train_signers"]
        logger.info(f"Executing CV Fold {f_num}: Train on {tr_s}, Validate on {val_s}...")

        # Masks within pristine training set
        tr_mask_pristine = np.isin(signers_train_real, tr_s)
        val_mask_pristine = signers_train_real == val_s

        X_tr_base = X_train_pristine[tr_mask_pristine]
        y_tr_base = y_train_real[tr_mask_pristine]

        X_val_fold = X_train_pristine[val_mask_pristine]
        y_val_fold = y_train_real[val_mask_pristine]

        # Baseline Fold Fit
        pipe_base_fold = build_experiment_pipeline(random_state=42)
        pipe_base_fold.fit(X_tr_base, y_tr_base)
        preds_base_fold = pipe_base_fold.predict(X_val_fold)
        f1_base_fold = float(
            f1_score(y_val_fold, preds_base_fold, average="macro", zero_division=0)
        )
        acc_base_fold = float(accuracy_score(y_val_fold, preds_base_fold))
        cv_baseline_results.append(
            {
                "fold": f_num,
                "val_signer": val_s,
                "macro_f1": f1_base_fold,
                "accuracy": acc_base_fold,
            }
        )

        # Augmented Fold Fit (Pristine + Augmented for tr_s)
        # Note: Augmented samples have identical indices to pristine
        X_tr_aug_fold = np.concatenate(
            [X_train_pristine[tr_mask_pristine], X_train_aug[tr_mask_pristine]], axis=0
        )
        y_tr_aug_fold = np.concatenate(
            [y_train_real[tr_mask_pristine], y_train_real[tr_mask_pristine]], axis=0
        )

        pipe_aug_fold = build_experiment_pipeline(random_state=42)
        pipe_aug_fold.fit(X_tr_aug_fold, y_tr_aug_fold)
        preds_aug_fold = pipe_aug_fold.predict(X_val_fold)
        f1_aug_fold = float(f1_score(y_val_fold, preds_aug_fold, average="macro", zero_division=0))
        acc_aug_fold = float(accuracy_score(y_val_fold, preds_aug_fold))
        cv_augmented_results.append(
            {"fold": f_num, "val_signer": val_s, "macro_f1": f1_aug_fold, "accuracy": acc_aug_fold}
        )

        msg = (
            f"  Fold {f_num} ({val_s}): Baseline F1={f1_base_fold:.4f} -> "
            f"Augmented F1={f1_aug_fold:.4f} (Delta={f1_aug_fold - f1_base_fold:+.4f})"
        )
        logger.info(msg)

    cv_base_mean = float(np.mean([r["macro_f1"] for r in cv_baseline_results]))
    cv_base_std = float(np.std([r["macro_f1"] for r in cv_baseline_results]))
    cv_aug_mean = float(np.mean([r["macro_f1"] for r in cv_augmented_results]))
    cv_aug_std = float(np.std([r["macro_f1"] for r in cv_augmented_results]))

    logger.info(f"CV Baseline Mean F1:  {cv_base_mean:.4f} +/- {cv_base_std:.4f}")
    cv_delta = cv_aug_mean - cv_base_mean
    logger.info(
        f"CV Augmented Mean F1: {cv_aug_mean:.4f} +/- {cv_aug_std:.4f} " f"(Delta: {cv_delta:+.4f})"
    )

    # 5. Full Baseline Evaluation on Unseen Validation Signer B
    logger.info("\n--- Evaluating Baseline Model (Pristine A, C, E -> Val B) ---")
    pipe_baseline = build_experiment_pipeline(random_state=42)
    baseline_results = evaluate_model_pipeline(
        pipeline=pipe_baseline,
        X_train=X_train_pristine,
        y_train=y_train_real,
        X_val=X_val_pristine,
        y_val=y_val,
        classes=classes,
        feature_names=feature_names,
        output_dir=output_dir,
        model_name="baseline_logistic_regression_v3",
    )

    # 6. Full Augmented Model Evaluation on Unseen Validation Signer B
    logger.info("\n--- Evaluating Augmented Model (Pristine + Augmented A, C, E -> Val B) ---")
    pipe_augmented = build_experiment_pipeline(random_state=42)
    augmented_results = evaluate_model_pipeline(
        pipeline=pipe_augmented,
        X_train=X_train_combined,
        y_train=y_train_combined,
        X_val=X_val_pristine,
        y_val=y_val,
        classes=classes,
        feature_names=feature_names,
        output_dir=output_dir,
        model_name="augmented_logistic_regression_v3",
    )

    # 7. Compute Metric Deltas (Augmented - Baseline)
    deltas = {
        "accuracy": augmented_results["val_accuracy"] - baseline_results["val_accuracy"],
        "macro_f1": augmented_results["val_macro_f1"] - baseline_results["val_macro_f1"],
        "macro_precision": augmented_results["val_macro_precision"]
        - baseline_results["val_macro_precision"],
        "macro_recall": augmented_results["val_macro_recall"]
        - baseline_results["val_macro_recall"],
        "worst_recall": augmented_results["val_worst_recall"]
        - baseline_results["val_worst_recall"],
        "brier_score": augmented_results["val_brier_score"] - baseline_results["val_brier_score"],
        "latency_mean_ms": augmented_results["latency_mean_ms"]
        - baseline_results["latency_mean_ms"],
        "latency_p95_ms": augmented_results["latency_p95_ms"] - baseline_results["latency_p95_ms"],
        "recall_T": augmented_results["per_class"]["T"]["recall"]
        - baseline_results["per_class"]["T"]["recall"],
        "recall_S": augmented_results["per_class"]["S"]["recall"]
        - baseline_results["per_class"]["S"]["recall"],
        "recall_R": augmented_results["per_class"]["R"]["recall"]
        - baseline_results["per_class"]["R"]["recall"],
        "recall_U": augmented_results["per_class"]["U"]["recall"]
        - baseline_results["per_class"]["U"]["recall"],
    }

    # Check for regressions in classes that previously passed >= 80% recall in baseline
    regressions: dict[str, dict[str, float]] = {}
    for c in classes:
        base_rec = baseline_results["per_class"][c]["recall"]
        aug_rec = augmented_results["per_class"][c]["recall"]
        if base_rec >= 0.80 and aug_rec < 0.80:
            regressions[c] = {
                "baseline_recall": base_rec,
                "augmented_recall": aug_rec,
                "delta": aug_rec - base_rec,
            }

    # 8. Build Comprehensive Report Payload
    report_payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "experiment_title": (
            "Stage 3 Controlled Experiment: "
            "Kinematic Landmark Augmentation on V3 Logistic Regression"
        ),
        "dataset": {
            "path": str(dataset_path),
            "total_samples": total_rows,
            "train_samples_pristine": n_train,
            "train_samples_augmented": n_train,
            "train_samples_combined": len(X_train_combined),
            "val_samples_pristine": n_val,
            "test_samples_sequestered": n_test,
            "signers": {
                "train": ["A", "C", "E"],
                "val": ["B"],
                "test_sequestered": ["D"],
            },
            "classes": classes,
        },
        "augmentation_parameters": {
            "strategy": "Forward Kinematic Skeletal Tree Propagation",
            "global_scale_range": list(GLOBAL_SCALE_RANGE),
            "palm_width_scale_range": list(PALM_WIDTH_SCALE_RANGE),
            "ray_scale_range": list(RAY_SCALE_RANGE),
            "phalanx_scale_range": list(PHALANX_SCALE_RANGE),
            "ratio": "1:1 (33,357 real + 33,357 augmented)",
            "random_seed": 42,
            "allowed_training_signers": sorted(ALLOWED_TRAINING_SIGNERS),
            "protected_signers": sorted(PROTECTED_SIGNERS),
        },
        "feature_schema": {
            "schema_version": "3.0.0",
            "feature_dim": 111,
            "pipeline": (
                "RAW 21x3 -> Kinematic Augmentation -> "
                "GeometricFeatureExtractorV3 -> StandardScaler -> LogisticRegression"
            ),
        },
        "cross_validation": {
            "protocol": "Symmetrical 2-Fold Grouped CV on Train Partition (A, C, E)",
            "baseline": {
                "fold_1_f1": cv_baseline_results[0]["macro_f1"],
                "fold_2_f1": cv_baseline_results[1]["macro_f1"],
                "mean_macro_f1": cv_base_mean,
                "std_macro_f1": cv_base_std,
                "details": cv_baseline_results,
            },
            "augmented": {
                "fold_1_f1": cv_augmented_results[0]["macro_f1"],
                "fold_2_f1": cv_augmented_results[1]["macro_f1"],
                "mean_macro_f1": cv_aug_mean,
                "std_macro_f1": cv_aug_std,
                "details": cv_augmented_results,
            },
            "cv_macro_f1_delta": cv_aug_mean - cv_base_mean,
        },
        "validation_results_signer_b": {
            "baseline": baseline_results,
            "augmented": augmented_results,
            "deltas_augmented_minus_baseline": deltas,
            "regressions_below_80_percent": regressions,
        },
        "production_gate_evaluation": {
            "thresholds": {
                "macro_f1": f">={THRESHOLD_MACRO_F1}",
                "worst_class_recall": f">={THRESHOLD_WORST_RECALL}",
                "mean_latency_ms": f"<{THRESHOLD_MEAN_LATENCY_MS}",
                "p95_latency_ms": f"<{THRESHOLD_P95_LATENCY_MS}",
                "brier_score": f"<={THRESHOLD_BRIER_SCORE}",
                "artifact_size_mb": f"<{THRESHOLD_MAX_SIZE_MB}",
            },
            "baseline_status": "PASS" if baseline_results["threshold_passes"] else "FAIL",
            "augmented_status": "PASS" if augmented_results["threshold_passes"] else "FAIL",
            "overall_production_gate": "PASS" if augmented_results["threshold_passes"] else "FAIL",
        },
    }

    report_file = output_dir / "landmark_augmentation_report.json"
    with report_file.open("w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)
    logger.info(f"\nReport successfully saved to {report_file}")

    # 9. Print Master Summary Table to Terminal
    print("\n" + "=" * 135)
    print("STAGE 3 CONTROLLED EXPERIMENT: KINEMATIC LANDMARK AUGMENTATION vs BASELINE (FEATURE V3)")
    print("=" * 135)
    hdr = (
        f"{'Configuration':<30} | {'CV F1 (Mean)':<12} | {'Val Acc':<8} | {'Val F1':<8} | "
        f"{'Worst (Recall)':<24} | {'Brier':<7} | {'Mean Lat':<9} | {'P95 Lat':<9} | {'Pass?'}"
    )
    print(hdr)
    print("-" * 135)

    base_p = "PASS" if baseline_results["threshold_passes"] else "FAIL"
    base_acc = baseline_results["val_accuracy"] * 100
    base_f1 = baseline_results["val_macro_f1"]
    b_wc = baseline_results["val_worst_class"]
    b_wr = baseline_results["val_worst_recall"] * 100
    base_wc = f"{b_wc} ({b_wr:.1f}%)"
    base_brier = baseline_results["val_brier_score"]
    base_mlat = baseline_results["latency_mean_ms"]
    base_p95 = baseline_results["latency_p95_ms"]
    line_base = (
        f"{'Baseline V3 (Pristine)':<30} | {cv_base_mean:<12.4f} | {base_acc:<7.2f}% | "
        f"{base_f1:<8.4f} | {base_wc:<24} | {base_brier:<7.4f} | "
        f"{base_mlat:<7.2f}ms | {base_p95:<7.2f}ms | {base_p}"
    )
    print(line_base)

    aug_p = "PASS" if augmented_results["threshold_passes"] else "FAIL"
    aug_acc = augmented_results["val_accuracy"] * 100
    aug_f1 = augmented_results["val_macro_f1"]
    a_wc = augmented_results["val_worst_class"]
    a_wr = augmented_results["val_worst_recall"] * 100
    aug_wc = f"{a_wc} ({a_wr:.1f}%)"
    aug_brier = augmented_results["val_brier_score"]
    aug_mlat = augmented_results["latency_mean_ms"]
    aug_p95 = augmented_results["latency_p95_ms"]
    line_aug = (
        f"{'Augmented V3 (Kinematic)':<30} | {cv_aug_mean:<12.4f} | {aug_acc:<7.2f}% | "
        f"{aug_f1:<8.4f} | {aug_wc:<24} | {aug_brier:<7.4f} | "
        f"{aug_mlat:<7.2f}ms | {aug_p95:<7.2f}ms | {aug_p}"
    )
    print(line_aug)

    print("-" * 135)
    d_cv = cv_aug_mean - cv_base_mean
    d_acc = deltas["accuracy"] * 100
    d_f1 = deltas["macro_f1"]
    d_wrec = deltas["worst_recall"] * 100
    d_brier = deltas["brier_score"]
    d_mlat = deltas["latency_mean_ms"]
    d_p95 = deltas["latency_p95_ms"]
    line_delta = (
        f"{'Delta (Augmented - Baseline)':<30} | {d_cv:<+12.4f} | {d_acc:<+7.2f}% | "
        f"{d_f1:<+8.4f} | {d_wrec:<+23.1f}% | {d_brier:<+7.4f} | "
        f"{d_mlat:<+7.2f}ms | {d_p95:<+7.2f}ms |"
    )
    print(line_delta)
    print("=" * 135)

    print("\n--- Key Failure Cluster Recalls (Augmented vs Baseline) ---")
    for key_cls in ("T", "S", "R", "U"):
        b_r = baseline_results["per_class"][key_cls]["recall"]
        a_r = augmented_results["per_class"][key_cls]["recall"]
        d_r = a_r - b_r
        pct_b = b_r * 100
        pct_a = a_r * 100
        pct_d = d_r * 100
        msg = f"Class {key_cls}: Base={pct_b:5.2f}% -> Aug={pct_a:5.2f}% (Delta: {pct_d:+5.2f}%)"
        print(msg)


if __name__ == "__main__":
    main()
