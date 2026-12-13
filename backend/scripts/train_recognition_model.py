"""Reproducible training, calibration, and candidate model evaluation pipeline.

Trains and compares the four candidate architectures defined in Stage 3:
1. Multinomial Logistic Regression
2. Support Vector Classifier (RBF kernel with Platt calibration)
3. Random Forest Classifier
4. Histogram-based Gradient Boosting Classifier

Strictly applies the Stage 3 Rejection Policy: if no candidate model passes all
mandatory thresholds (Macro F1 >= 0.90, Worst Recall >= 0.80, Mean Latency < 3.0ms,
Artifact Size < 25MB, Multiclass Brier Score <= 0.15), execution halts with an
explicit status of BLOCKED / THRESHOLDS UNMET.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from asl_translator.application.services.recognize_sign import RecognizeSignUseCase
from asl_translator.config.settings import get_settings
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.ml.dataset import create_dataset_splits, load_dataset
from asl_translator.infrastructure.ml.evaluation import (
    TARGET_MAX_SIZE_MB,
    TARGET_MEAN_LATENCY_MS,
    TARGET_P95_LATENCY_MS,
    evaluate_model_performance,
)
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    GeometricFeatureExtractor,
    GeometricFeatureExtractorV1,
    GeometricFeatureExtractorV2,
)
from asl_translator.infrastructure.ml.model_bundle import save_model_bundle
from asl_translator.infrastructure.ml.sklearn_sign_classifier import SklearnSignClassifierAdapter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_recognition_model")


def _make_benchmark_hand() -> NormalizedHand:
    """Create a canonical normalized hand for latency benchmarking."""
    pts = [(0.0, 0.0, 0.0)] + [(0.02 * i, 0.05 + 0.03 * i, 0.01 * (i % 3)) for i in range(1, 21)]
    landmarks = tuple(NormalizedLandmark(x, y, z) for x, y, z in pts)
    return NormalizedHand(landmarks=landmarks, handedness=Handedness.RIGHT)


def build_candidate_pipelines(
    random_state: int = 42,
) -> dict[str, Pipeline]:
    """Define the five approved candidate model architectures."""
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "linear_svc": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            C=1.0,
                            max_iter=2000,
                            random_state=random_state,
                        ),
                        cv=3,
                    ),
                ),
            ]
        ),
        "svc_rbf": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    CalibratedClassifierCV(
                        estimator=SVC(
                            C=1.0,
                            kernel="rbf",
                            max_iter=1000,
                            random_state=random_state,
                        ),
                        cv=2,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=20,
                        min_samples_split=2,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        learning_rate=0.1,
                        max_iter=100,
                        max_depth=8,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def measure_inference_latency(
    pipeline: Pipeline,
    sample_features: np.ndarray,
    warmup_runs: int = 100,
    measure_runs: int = 1000,
) -> dict[str, float]:
    """Execute standardized single-sample inference latency benchmark (Protocol Section 17)."""
    single_input = sample_features.reshape(1, -1)

    # Warmup phase
    for _ in range(warmup_runs):
        _ = pipeline.predict_proba(single_input)

    # Measurement phase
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


def build_signer_grouped_cv_splits(
    y_train: np.ndarray,
    signers_train: np.ndarray | Sequence[str],
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray, str, list[str]]]:
    """Build signer-independent grouped cross-validation splits.

    Implements Proposal A (2-Fold Symmetrical Full-Coverage Signer-Grouped CV):
    - Identifies full-coverage signers in the training partition (having all classes).
    - Identifies partial-coverage signers in the training partition.
    - If at least 2 full-coverage signers exist:
        Fold 1: Val = full_signers[0], Train = full_signers[1:] + partial_signers
        Fold 2: Val = full_signers[1],
                Train = [full_signers[0]] + full_signers[2:] + partial_signers
      Both folds guarantee zero signer overlap and 100% class coverage (24/24 classes).
    - If fewer than 2 full-coverage signers exist (e.g. synthetic test fixtures):
        Falls back to 2-fold StratifiedKFold to support small automated unit tests.
    """
    signers_arr = np.array(signers_train)
    y_arr = np.array(y_train)
    all_classes = set(y_arr)
    unique_signers = sorted(set(signers_arr))

    full_coverage: list[str] = []
    partial_coverage: list[str] = []
    for s in unique_signers:
        s_classes = set(y_arr[signers_arr == s])
        if s_classes == all_classes:
            full_coverage.append(str(s))
        else:
            partial_coverage.append(str(s))

    splits: list[tuple[np.ndarray, np.ndarray, str, list[str]]] = []
    if len(full_coverage) >= 2:
        # Fold 1: Val = full_coverage[0], Train = full_coverage[1:] + partial_coverage
        s_val_1 = full_coverage[0]
        s_train_1 = sorted(set(full_coverage[1:]) | set(partial_coverage))
        val_idx_1 = np.where(signers_arr == s_val_1)[0]
        train_idx_1 = np.where(np.isin(signers_arr, s_train_1))[0]
        splits.append((train_idx_1, val_idx_1, s_val_1, s_train_1))

        # Fold 2: Val = full_coverage[1], Train = [0] + [2:] + partial
        s_val_2 = full_coverage[1]
        s_train_2 = sorted({full_coverage[0]} | set(full_coverage[2:]) | set(partial_coverage))
        val_idx_2 = np.where(signers_arr == s_val_2)[0]
        train_idx_2 = np.where(np.isin(signers_arr, s_train_2))[0]
        splits.append((train_idx_2, val_idx_2, s_val_2, s_train_2))
    else:
        # Fallback for synthetic unit test fixtures with <2 full-coverage signers in train
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=random_state)
        for fold_idx, (tr_idx, v_idx) in enumerate(skf.split(y_arr, y_arr)):
            splits.append((tr_idx, v_idx, f"synthetic_val_{fold_idx+1}", ["synthetic_train"]))

    return splits


def train_and_evaluate_candidates(
    dataset_path: Path | str,
    output_dir: Path | str,
    random_state: int = 42,
    allow_extended_digits: bool = False,
    feature_version: str = "v2",
    warmup_runs: int = 100,
    measure_runs: int = 1000,
) -> dict[str, Any]:
    """Execute full training, calibration, and candidate model comparison."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if feature_version == "v1":
        feature_extractor: GeometricFeatureExtractor = GeometricFeatureExtractorV1()
    elif feature_version == "v2":
        feature_extractor = GeometricFeatureExtractorV2()
    else:
        raise ValueError(f"Unknown feature version '{feature_version}'. Expected 'v1' or 'v2'.")

    logger.info(
        f"Feature extractor: {type(feature_extractor).__name__} "
        f"(schema={feature_extractor.schema_version}, dim={feature_extractor.feature_dim})"
    )

    logger.info(f"Loading dataset from: {dataset_path}")
    X, y, signers, summary = load_dataset(
        dataset_path, feature_extractor, allow_extended_digits=allow_extended_digits
    )

    logger.info(
        f"Dataset loaded: {summary.total_samples} samples across "
        f"{len(summary.classes)} classes and {len(summary.signers)} signers."
    )

    splits = create_dataset_splits(
        X, y, signers, feature_extractor.get_feature_names(), random_state=random_state
    )

    train_signers_list = sorted(set(splits.signers_train))
    val_signers_list = sorted(set(splits.signers_val))
    test_signers_list = sorted(set(splits.signers_test))

    logger.info(
        f"Partitions: Train={len(splits.y_train)} {train_signers_list}, "
        f"Val={len(splits.y_val)} {val_signers_list}, "
        f"Test={len(splits.y_test)} {test_signers_list}"
    )

    classes = sorted(set(splits.y_train))
    candidates = build_candidate_pipelines(random_state=random_state)
    results: dict[str, Any] = {}
    passing_candidates: list[str] = []

    # Configure 2-Fold Symmetrical Signer-Grouped Cross-Validation (Proposal A)
    cv_splits = build_signer_grouped_cv_splits(
        splits.y_train, splits.signers_train, random_state=random_state
    )
    logger.info(f"Configured {len(cv_splits)}-fold Signer-Grouped Cross-Validation (Proposal A):")
    for f_i, (f_tr_idx, f_v_idx, val_s, tr_s) in enumerate(cv_splits, start=1):
        v_cls_cnt = len(set(splits.y_train[f_v_idx]))
        tr_cls_cnt = len(set(splits.y_train[f_tr_idx]))
        overlap_cnt = len(set(tr_s) & {val_s})
        logger.info(
            f"  Fold {f_i}: Val Signer={val_s} ({len(f_v_idx)} samples, {v_cls_cnt} classes) | "
            f"Train Signers={tr_s} ({len(f_tr_idx)} samples, {tr_cls_cnt} classes) | "
            f"Signer Overlap={overlap_cnt}"
        )

    for name, pipeline in candidates.items():
        logger.info("==================================================")
        logger.info(f"Evaluating candidate: {name}")
        logger.info("==================================================")

        # 1. Signer-Independent Grouped Cross-Validation on Training Partition Only
        logger.info(
            f"[{name}] Running {len(cv_splits)}-fold Signer-Grouped CV on training partition..."
        )
        t_cv_0 = time.time()
        fold_records: list[dict[str, Any]] = []
        cv_f1_scores: list[float] = []
        cv_acc_scores: list[float] = []
        for fold_num, (f_train_idx, f_val_idx, val_signer, tr_signers) in enumerate(
            cv_splits, start=1
        ):
            fold_pipeline = clone(pipeline)
            X_f_tr, y_f_tr = splits.X_train[f_train_idx], splits.y_train[f_train_idx]
            X_f_val, y_f_val = splits.X_train[f_val_idx], splits.y_train[f_val_idx]
            fold_pipeline.fit(X_f_tr, y_f_tr)
            y_f_pred = fold_pipeline.predict(X_f_val)
            f_f1 = float(f1_score(y_f_val, y_f_pred, average="macro"))
            f_acc = float(accuracy_score(y_f_val, y_f_pred))
            cv_f1_scores.append(f_f1)
            cv_acc_scores.append(f_acc)
            fold_records.append(
                {
                    "fold": fold_num,
                    "train_signers": [str(s) for s in tr_signers],
                    "val_signer": str(val_signer),
                    "train_samples": int(len(f_train_idx)),
                    "val_samples": int(len(f_val_idx)),
                    "val_classes_count": int(len(set(y_f_val))),
                    "signer_overlap_count": int(len(set(tr_signers) & {val_signer})),
                    "macro_f1": f_f1,
                    "accuracy": f_acc,
                }
            )
            logger.info(
                f"[{name}] Fold {fold_num} (Val Signer: {val_signer}) -> "
                f"Macro F1: {f_f1:.4f}, Acc: {f_acc:.4f}"
            )
        t_cv_elapsed = time.time() - t_cv_0
        cv_f1_mean = float(np.mean(cv_f1_scores))
        cv_f1_std = float(np.std(cv_f1_scores))
        cv_acc_mean = float(np.mean(cv_acc_scores))
        cv_acc_std = float(np.std(cv_acc_scores))

        logger.info(
            f"[{name}] Signer-Grouped CV complete in {t_cv_elapsed:.2f}s -> "
            f"Mean F1: {cv_f1_mean:.4f} +/- {cv_f1_std:.4f}, "
            f"Mean Acc: {cv_acc_mean:.4f} +/- {cv_acc_std:.4f}"
        )

        # 2. Fit on Full Training Partition
        logger.info(
            f"[{name}] Fitting on full training partition ({len(splits.y_train)} samples)..."
        )
        t_fit_0 = time.time()
        pipeline.fit(splits.X_train, splits.y_train)
        t_fit_elapsed = time.time() - t_fit_0
        logger.info(f"[{name}] Fit completed in {t_fit_elapsed:.2f}s")

        # 3. Evaluate on Validation Partition
        y_val_pred = pipeline.predict(splits.X_val)
        y_val_proba = pipeline.predict_proba(splits.X_val)

        val_metrics = evaluate_model_performance(
            splits.y_val, y_val_pred, y_val_proba, classes=classes
        )

        # 4. Benchmark Latency on Single Sample
        sample_x = splits.X_val[0]
        latency = measure_inference_latency(
            pipeline, sample_x, warmup_runs=warmup_runs, measure_runs=measure_runs
        )

        # 5. Estimate Serialized Size
        temp_bundle_path = output_path / f"temp_{name}.joblib"
        save_model_bundle(
            pipeline=pipeline,
            feature_names=splits.feature_names,
            classes=classes,
            file_path=temp_bundle_path,
            feature_schema_version=feature_extractor.schema_version,
        )
        size_mb = temp_bundle_path.stat().st_size / (1024.0 * 1024.0)
        temp_bundle_path.unlink(missing_ok=True)

        # 6. Check All Mandatory Acceptance Thresholds
        failures = list(val_metrics.threshold_failures)
        if latency["mean_ms"] >= TARGET_MEAN_LATENCY_MS:
            failures.append(
                f"Mean latency {latency['mean_ms']:.2f}ms exceeds "
                f"threshold {TARGET_MEAN_LATENCY_MS:.1f}ms"
            )
        if latency["p95_ms"] >= TARGET_P95_LATENCY_MS:
            failures.append(
                f"P95 latency {latency['p95_ms']:.2f}ms exceeds "
                f"threshold {TARGET_P95_LATENCY_MS:.1f}ms"
            )
        if size_mb >= TARGET_MAX_SIZE_MB:
            failures.append(
                f"Model size {size_mb:.2f}MB exceeds threshold {TARGET_MAX_SIZE_MB:.1f}MB"
            )

        passed = len(failures) == 0
        if passed:
            passing_candidates.append(name)

        results[name] = {
            "cv_metrics": {
                "strategy": "2-fold Symmetrical Full-Coverage Signer-Grouped CV (Proposal A)",
                "folds": fold_records,
                "macro_f1_mean": cv_f1_mean,
                "macro_f1_std": cv_f1_std,
                "accuracy_mean": cv_acc_mean,
                "accuracy_std": cv_acc_std,
                "cv_time_sec": round(t_cv_elapsed, 2),
            },
            "validation_metrics": {
                "accuracy": val_metrics.accuracy,
                "macro_precision": val_metrics.macro_precision,
                "macro_recall": val_metrics.macro_recall,
                "macro_f1": val_metrics.macro_f1,
                "worst_recall": val_metrics.worst_recall,
                "worst_class": val_metrics.worst_class,
                "brier_score": val_metrics.brier_score,
                "per_class_metrics": val_metrics.per_class_metrics,
                "confusion_matrix": val_metrics.confusion_matrix,
            },
            "latency": latency,
            "size_mb": round(size_mb, 2),
            "thresholds_passed": passed,
            "threshold_failures": failures,
        }

        logger.info(
            f"[{name}] Validation -> Macro F1: {val_metrics.macro_f1:.4f}, "
            f"Worst Recall: {val_metrics.worst_recall:.4f} ({val_metrics.worst_class}), "
            f"Brier: {val_metrics.brier_score:.4f}, "
            f"Latency: {latency['mean_ms']:.2f}ms (p95: {latency['p95_ms']:.2f}ms), "
            f"Size: {size_mb:.2f}MB, Passed: {passed}"
        )

    # Multi-Criteria Decision Matrix Selection
    final_status = "SUCCESS" if passing_candidates else "BLOCKED_THRESHOLDS_UNMET"
    selected_model_info = None

    if passing_candidates:
        # Decision Matrix Weights: 40% F1 + 25% Latency + 20% Worst Recall + 10% Size + 5% Brier
        def score(candidate_name: str) -> float:
            c = results[candidate_name]
            f1 = c["validation_metrics"]["macro_f1"]
            rec = c["validation_metrics"]["worst_recall"]
            lat = max(0.1, c["latency"]["mean_ms"])
            sz = max(0.1, c["size_mb"])
            brier = c["validation_metrics"]["brier_score"]
            return float(
                (0.40 * f1)
                + (0.20 * rec)
                + (0.25 * (1.0 / lat))
                + (0.10 * (1.0 / sz))
                - (0.05 * brier)
            )

        best_candidate_name = max(passing_candidates, key=score)
        logger.info(f"Selected winning production candidate: {best_candidate_name}")

        # Final evaluation on the sequestered test partition (evaluated exactly once)
        best_pipeline = candidates[best_candidate_name]
        y_test_pred = best_pipeline.predict(splits.X_test)
        y_test_proba = best_pipeline.predict_proba(splits.X_test)
        test_metrics = evaluate_model_performance(
            splits.y_test, y_test_pred, y_test_proba, classes=classes
        )

        prod_bundle_path = output_path / "sign_classifier.joblib"
        save_model_bundle(
            pipeline=best_pipeline,
            feature_names=splits.feature_names,
            classes=classes,
            file_path=prod_bundle_path,
            metadata={
                "algorithm": best_candidate_name,
                "version": "1.0.0",
                "dataset": "Pugeault & Bowden fingerspelling5 (color)",
                "total_dataset_samples": summary.total_samples,
                "train_samples": len(splits.y_train),
                "val_samples": len(splits.y_val),
                "test_samples": len(splits.y_test),
                "train_signers": train_signers_list,
                "val_signers": val_signers_list,
                "test_signers": test_signers_list,
                "cv_macro_f1": results[best_candidate_name]["cv_metrics"]["macro_f1_mean"],
                "cv_accuracy": results[best_candidate_name]["cv_metrics"]["accuracy_mean"],
                "val_macro_f1": results[best_candidate_name]["validation_metrics"]["macro_f1"],
                "val_worst_recall": results[best_candidate_name]["validation_metrics"][
                    "worst_recall"
                ],
                "val_worst_class": results[best_candidate_name]["validation_metrics"][
                    "worst_class"
                ],
                "val_brier_score": results[best_candidate_name]["validation_metrics"][
                    "brier_score"
                ],
                "test_accuracy": test_metrics.accuracy,
                "test_macro_precision": test_metrics.macro_precision,
                "test_macro_recall": test_metrics.macro_recall,
                "test_macro_f1": test_metrics.macro_f1,
                "test_worst_recall": test_metrics.worst_recall,
                "test_worst_class": test_metrics.worst_class,
                "test_brier_score": test_metrics.brier_score,
            },
        )
        logger.info(f"Production model bundle saved to: {prod_bundle_path}")

        # Verify bundle loading in a fresh adapter
        test_adapter = SklearnSignClassifierAdapter(prod_bundle_path)
        assert test_adapter.classes == list(classes)
        logger.info("Verified: Production bundle successfully loaded into adapter.")

        # Latency Benchmark on 3 separate stages
        logger.info("Executing 3-stage standardized latency benchmarking...")
        sample_hand = _make_benchmark_hand()
        use_case = RecognizeSignUseCase(
            feature_extractor=feature_extractor, classifier=test_adapter
        )

        # Stage A: Feature Extraction Latency
        for _ in range(warmup_runs):
            _ = feature_extractor.extract_features_array(sample_hand)
        feat_times = []
        for _ in range(measure_runs):
            t0 = time.perf_counter_ns()
            _ = feature_extractor.extract_features_array(sample_hand)
            t1 = time.perf_counter_ns()
            feat_times.append((t1 - t0) / 1e6)

        # Stage B: Classifier Inference Latency
        sample_feat_arr = splits.X_test[0:1]
        for _ in range(warmup_runs):
            _ = best_pipeline.predict_proba(sample_feat_arr)
        infer_times = []
        for _ in range(measure_runs):
            t0 = time.perf_counter_ns()
            _ = best_pipeline.predict_proba(sample_feat_arr)
            t1 = time.perf_counter_ns()
            infer_times.append((t1 - t0) / 1e6)

        # Stage C: Combined Recognition Use Case Latency
        for _ in range(warmup_runs):
            _ = use_case.execute(sample_hand)
        comb_times = []
        for _ in range(measure_runs):
            t0 = time.perf_counter_ns()
            _ = use_case.execute(sample_hand)
            t1 = time.perf_counter_ns()
            comb_times.append((t1 - t0) / 1e6)

        e2e_latency_report = {
            "hardware": {
                "processor": platform.processor(),
                "platform": platform.platform(),
                "python_version": sys.version,
                "sklearn_version": sklearn.__version__,
            },
            "protocol": {
                "warmup_runs": warmup_runs,
                "measure_runs": measure_runs,
                "batch_size": 1,
            },
            "feature_extraction_ms": {
                "mean": float(np.mean(feat_times)),
                "median": float(np.median(feat_times)),
                "p95": float(np.percentile(feat_times, 95)),
                "min": float(np.min(feat_times)),
                "max": float(np.max(feat_times)),
            },
            "classifier_inference_ms": {
                "mean": float(np.mean(infer_times)),
                "median": float(np.median(infer_times)),
                "p95": float(np.percentile(infer_times, 95)),
                "min": float(np.min(infer_times)),
                "max": float(np.max(infer_times)),
            },
            "combined_recognition_ms": {
                "mean": float(np.mean(comb_times)),
                "median": float(np.median(comb_times)),
                "p95": float(np.percentile(comb_times, 95)),
                "min": float(np.min(comb_times)),
                "max": float(np.max(comb_times)),
            },
        }

        selected_model_info = {
            "name": best_candidate_name,
            "artifact_path": str(prod_bundle_path),
            "bundle_size_mb": round(prod_bundle_path.stat().st_size / (1024.0 * 1024.0), 2),
            "test_metrics": {
                "accuracy": test_metrics.accuracy,
                "macro_precision": test_metrics.macro_precision,
                "macro_recall": test_metrics.macro_recall,
                "macro_f1": test_metrics.macro_f1,
                "worst_recall": test_metrics.worst_recall,
                "worst_class": test_metrics.worst_class,
                "brier_score": test_metrics.brier_score,
                "per_class_metrics": test_metrics.per_class_metrics,
                "confusion_matrix": test_metrics.confusion_matrix,
            },
            "latency_breakdown": e2e_latency_report,
        }
    else:
        logger.warning(
            "REJECTION POLICY ENFORCED: No candidate model satisfied all "
            "mandatory production thresholds."
        )

    summary_report = {
        "status": final_status,
        "feature_version": feature_version,
        "schema_version": feature_extractor.schema_version,
        "feature_dim": feature_extractor.feature_dim,
        "classes": classes,
        "sample_counts": {
            "train": len(splits.y_train),
            "val": len(splits.y_val),
            "test": len(splits.y_test),
        },
        "signer_assignments": {
            "train": train_signers_list,
            "val": val_signers_list,
            "test": test_signers_list,
        },
        "candidates": results,
        "selected_production_model": selected_model_info,
    }

    report_path = output_path / "training_evaluation_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)
    logger.info(f"Evaluation report written to: {report_path}")

    return summary_report


def main() -> None:
    parser = argparse.ArgumentParser(description="ASL Sign Recognition Training Pipeline")
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to landmark dataset CSV/parquet file (defaults to Settings.dataset_path)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Directory to save models and evaluation report",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--extended-digits",
        action="store_true",
        default=False,
        help="Include digits 0-9 (34 classes total)",
    )
    parser.add_argument(
        "--feature-version",
        type=str,
        choices=["v1", "v2"],
        default="v2",
        help="Feature representation version ('v1'=107-dim, 'v2'=111-dim)",
    )

    args = parser.parse_args()

    settings = get_settings()
    dataset_path = Path(args.dataset_path or settings.dataset_path)

    if not dataset_path.exists():
        logger.error(
            f"DATASET INTEGRITY RULE: Physical dataset file not found at '{dataset_path}'. "
            f"Per Stage 3 specification, training data must never be fabricated. "
            f"Please verify dataset file placement before executing training."
        )
        sys.exit(1)

    train_and_evaluate_candidates(
        dataset_path=dataset_path,
        output_dir=args.output_dir,
        random_state=args.random_state,
        allow_extended_digits=args.extended_digits,
        feature_version=args.feature_version,
    )


if __name__ == "__main__":
    main()
