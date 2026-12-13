"""Controlled ablation experiment: Feature Representation V1 (107-dim) vs V2 (111-dim).

Compares all five candidate architectures under identical:
- Real Pugeault & Bowden 60,000-sample dataset
- Signer-aware split (Train: A, C, E; Val: B; Test: D sequestered)
- 2-fold symmetrical signer-grouped CV
- Model architectures and hyperparameters
- Random seed (42)
- Calibration policy
- Evaluation and latency benchmarking methodology
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scripts.train_recognition_model import (
    build_candidate_pipelines,
    build_signer_grouped_cv_splits,
    measure_inference_latency,
)
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

from asl_translator.infrastructure.ml.dataset import create_dataset_splits, load_dataset
from asl_translator.infrastructure.ml.evaluation import (
    TARGET_MAX_SIZE_MB,
    TARGET_MEAN_LATENCY_MS,
    TARGET_P95_LATENCY_MS,
    evaluate_model_performance,
)
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    GeometricFeatureExtractorV1,
    GeometricFeatureExtractorV2,
)
from asl_translator.infrastructure.ml.model_bundle import save_model_bundle

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_feature_ablation")


def run_candidate_evaluation(
    candidate_name: str,
    pipeline: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    signers_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    classes: list[str],
    feature_names: list[str],
    schema_version: str,
    output_dir: Path,
    cv_splits: Sequence[tuple[np.ndarray, np.ndarray, str, list[str]]],
) -> dict[str, Any]:
    """Train and evaluate a single candidate under grouped CV and validation set."""
    logger.info(f"  Evaluating candidate '{candidate_name}' ({schema_version})...")

    # 1. Signer-Grouped Cross Validation
    fold_f1s: list[float] = []
    fold_accs: list[float] = []
    fold_details: list[dict[str, Any]] = []

    t_cv_start = time.perf_counter()
    for fold_idx, (tr_idx, val_idx, _s_val, _s_train) in enumerate(cv_splits, start=1):
        fold_pipe = clone(pipeline)
        fold_pipe.fit(X_train[tr_idx], y_train[tr_idx])
        fold_preds = fold_pipe.predict(X_train[val_idx])

        fold_f1 = float(f1_score(y_train[val_idx], fold_preds, average="macro", zero_division=0))
        fold_acc = float(accuracy_score(y_train[val_idx], fold_preds))

        fold_f1s.append(fold_f1)
        fold_accs.append(fold_acc)
        fold_details.append(
            {
                "fold": fold_idx,
                "macro_f1": fold_f1,
                "accuracy": fold_acc,
            }
        )
    cv_time_sec = time.perf_counter() - t_cv_start

    # 2. Fit on Full Training Partition
    t_fit_start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time_sec = time.perf_counter() - t_fit_start

    # 3. Evaluate on Unseen Validation Signer (Signer B)
    y_val_pred = pipeline.predict(X_val)
    y_val_proba = pipeline.predict_proba(X_val)
    val_perf = evaluate_model_performance(y_val, y_val_pred, y_val_proba, classes=classes)

    # 4. Latency Benchmark
    latency = measure_inference_latency(pipeline, X_val[0], warmup_runs=50, measure_runs=200)

    # 5. Serialized Size
    temp_path = output_dir / f"temp_{candidate_name}_{schema_version}.joblib"
    save_model_bundle(
        pipeline=pipeline,
        feature_names=feature_names,
        classes=classes,
        file_path=temp_path,
        feature_schema_version=schema_version,
    )
    size_mb = temp_path.stat().st_size / (1024.0 * 1024.0)
    temp_path.unlink(missing_ok=True)

    # 6. Threshold Validation
    failures = list(val_perf.threshold_failures)
    if latency["mean_ms"] >= TARGET_MEAN_LATENCY_MS:
        failures.append(
            f"Mean latency {latency['mean_ms']:.2f}ms exceeds {TARGET_MEAN_LATENCY_MS}ms"
        )
    if latency["p95_ms"] >= TARGET_P95_LATENCY_MS:
        failures.append(f"P95 latency {latency['p95_ms']:.2f}ms exceeds {TARGET_P95_LATENCY_MS}ms")
    if size_mb >= TARGET_MAX_SIZE_MB:
        failures.append(f"Size {size_mb:.2f}MB exceeds {TARGET_MAX_SIZE_MB}MB")

    return {
        "candidate": candidate_name,
        "schema_version": schema_version,
        "cv_fold_1_f1": fold_f1s[0],
        "cv_fold_2_f1": fold_f1s[1],
        "cv_macro_f1_mean": float(np.mean(fold_f1s)),
        "cv_macro_f1_std": float(np.std(fold_f1s)),
        "cv_time_sec": cv_time_sec,
        "fit_time_sec": fit_time_sec,
        "val_accuracy": val_perf.accuracy,
        "val_macro_f1": val_perf.macro_f1,
        "val_macro_precision": val_perf.macro_precision,
        "val_macro_recall": val_perf.macro_recall,
        "val_worst_recall": val_perf.worst_recall,
        "val_worst_class": val_perf.worst_class,
        "val_brier_score": val_perf.brier_score,
        "latency_mean_ms": latency["mean_ms"],
        "latency_p95_ms": latency["p95_ms"],
        "artifact_size_mb": size_mb,
        "threshold_passes": len(failures) == 0,
        "threshold_failures": failures,
        "per_class": {
            cls: {
                "precision": val_perf.per_class_metrics[cls]["precision"],
                "recall": val_perf.per_class_metrics[cls]["recall"],
                "f1": val_perf.per_class_metrics[cls]["f1"],
                "support": val_perf.per_class_metrics[cls]["support"],
            }
            for cls in ["T", "A", "S", "R", "U", "V"]
        },
        "confusion_matrix": val_perf.confusion_matrix,
    }


def main() -> None:
    output_dir = Path("models")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = Path("data/asl_static_landmarks.parquet")

    if not dataset_path.exists():
        logger.error(f"Dataset not found at {dataset_path}")
        return

    logger.info("================================================================================")
    logger.info("STARTING CONTROLLED ABLATION EXPERIMENT: V1 (107-dim) vs V2 (111-dim)")
    logger.info("================================================================================")

    # ---------------------------------------------------------
    # 1. Load Dataset under V1 (107 features)
    # ---------------------------------------------------------
    logger.info("Loading dataset with FeatureExtractorV1 (107 features)...")
    fe_v1 = GeometricFeatureExtractorV1()
    X_v1, y_v1, signers_v1, summary_v1 = load_dataset(dataset_path, fe_v1)
    splits_v1 = create_dataset_splits(
        X_v1, y_v1, signers_v1, fe_v1.get_feature_names(), random_state=42
    )

    cv_splits_v1 = build_signer_grouped_cv_splits(
        splits_v1.y_train, splits_v1.signers_train, random_state=42
    )
    classes = sorted(set(splits_v1.y_train))

    # ---------------------------------------------------------
    # 2. Load Dataset under V2 (111 features)
    # ---------------------------------------------------------
    logger.info("Loading dataset with FeatureExtractorV2 (111 features)...")
    fe_v2 = GeometricFeatureExtractorV2()
    X_v2, y_v2, signers_v2, summary_v2 = load_dataset(dataset_path, fe_v2)
    splits_v2 = create_dataset_splits(
        X_v2, y_v2, signers_v2, fe_v2.get_feature_names(), random_state=42
    )

    cv_splits_v2 = build_signer_grouped_cv_splits(
        splits_v2.y_train, splits_v2.signers_train, random_state=42
    )

    candidates_list = [
        "logistic_regression",
        "linear_svc",
        "svc_rbf",
        "random_forest",
        "hist_gradient_boosting",
    ]

    results_v1: dict[str, Any] = {}
    results_v2: dict[str, Any] = {}

    for cand_name in candidates_list:
        logger.info(f"\n--- Running Ablation for Candidate: {cand_name} ---")

        # Run V1
        pipe_v1 = build_candidate_pipelines(random_state=42)[cand_name]
        res_v1 = run_candidate_evaluation(
            candidate_name=cand_name,
            pipeline=pipe_v1,
            X_train=splits_v1.X_train,
            y_train=splits_v1.y_train,
            signers_train=splits_v1.signers_train,
            X_val=splits_v1.X_val,
            y_val=splits_v1.y_val,
            classes=classes,
            feature_names=splits_v1.feature_names,
            schema_version=fe_v1.schema_version,
            output_dir=output_dir,
            cv_splits=cv_splits_v1,
        )
        results_v1[cand_name] = res_v1

        # Run V2
        pipe_v2 = build_candidate_pipelines(random_state=42)[cand_name]
        res_v2 = run_candidate_evaluation(
            candidate_name=cand_name,
            pipeline=pipe_v2,
            X_train=splits_v2.X_train,
            y_train=splits_v2.y_train,
            signers_train=splits_v2.signers_train,
            X_val=splits_v2.X_val,
            y_val=splits_v2.y_val,
            classes=classes,
            feature_names=splits_v2.feature_names,
            schema_version=fe_v2.schema_version,
            output_dir=output_dir,
            cv_splits=cv_splits_v2,
        )
        results_v2[cand_name] = res_v2

    # ---------------------------------------------------------
    # 3. Compute Delta and Build Report
    # ---------------------------------------------------------
    comparison: dict[str, Any] = {}
    for cand_name in candidates_list:
        r1 = results_v1[cand_name]
        r2 = results_v2[cand_name]

        comparison[cand_name] = {
            "v1": r1,
            "v2": r2,
            "delta": {
                "cv_macro_f1": r2["cv_macro_f1_mean"] - r1["cv_macro_f1_mean"],
                "val_accuracy": r2["val_accuracy"] - r1["val_accuracy"],
                "val_macro_f1": r2["val_macro_f1"] - r1["val_macro_f1"],
                "val_worst_recall": r2["val_worst_recall"] - r1["val_worst_recall"],
                "brier_score": r2["val_brier_score"] - r1["val_brier_score"],
                "recall_T": r2["per_class"]["T"]["recall"] - r1["per_class"]["T"]["recall"],
                "recall_A": r2["per_class"]["A"]["recall"] - r1["per_class"]["A"]["recall"],
                "recall_S": r2["per_class"]["S"]["recall"] - r1["per_class"]["S"]["recall"],
                "recall_R": r2["per_class"]["R"]["recall"] - r1["per_class"]["R"]["recall"],
                "recall_U": r2["per_class"]["U"]["recall"] - r1["per_class"]["U"]["recall"],
                "recall_V": r2["per_class"]["V"]["recall"] - r1["per_class"]["V"]["recall"],
            },
        }

    ablation_report = {
        "experiment": "Feature Representation Ablation: V1 (107-dim) vs V2 (111-dim)",
        "dataset_samples": {
            "train": len(splits_v1.y_train),
            "val": len(splits_v1.y_val),
            "test_sequestered": len(splits_v1.y_test),
        },
        "signer_partitions": {
            "train": sorted(set(splits_v1.signers_train)),
            "val": sorted(set(splits_v1.signers_val)),
            "test": sorted(set(splits_v1.signers_test)),
        },
        "classes": classes,
        "results": comparison,
    }

    report_file = output_dir / "feature_v1_vs_v2_ablation_report.json"
    with report_file.open("w", encoding="utf-8") as f:
        json.dump(ablation_report, f, indent=2)
    logger.info(f"\nAblation report written to: {report_file}")

    # ---------------------------------------------------------
    # 4. Print Formatted Comparison Table
    # ---------------------------------------------------------
    print("\n" + "=" * 110)
    print("FEATURE REPRESENTATION ABLATION RESULTS: V1 (107-dim) vs V2 (111-dim)")
    print("=" * 110)
    print(
        f"{'Candidate':<24} | {'Vers':<4} | {'CV F1 (Mean)':<12} | {'Val Acc':<9} | "
        f"{'Val Macro F1':<13} | {'Worst Recall (Class)':<22} | {'Brier':<7} | {'Pass?'}"
    )
    print("-" * 110)
    for cand_name in candidates_list:
        r1 = results_v1[cand_name]
        r2 = results_v2[cand_name]
        p1 = "PASS" if r1["threshold_passes"] else "FAIL"
        p2 = "PASS" if r2["threshold_passes"] else "FAIL"

        r1_line = (
            f"{cand_name:<24} | {'V1':<4} | {r1['cv_macro_f1_mean']:<12.4f} | "
            f"{r1['val_accuracy']*100:<7.2f}% | {r1['val_macro_f1']:<13.4f} | "
            f"{r1['val_worst_recall']*100:5.2f}% ({r1['val_worst_class']:<2}) | "
            f"{r1['val_brier_score']:<7.4f} | {p1}"
        )
        r2_line = (
            f"{cand_name:<24} | {'V2':<4} | {r2['cv_macro_f1_mean']:<12.4f} | "
            f"{r2['val_accuracy']*100:<7.2f}% | {r2['val_macro_f1']:<13.4f} | "
            f"{r2['val_worst_recall']*100:5.2f}% ({r2['val_worst_class']:<2}) | "
            f"{r2['val_brier_score']:<7.4f} | {p2}"
        )
        print(r1_line)
        print(r2_line)
        delta_f1 = (r2["val_macro_f1"] - r1["val_macro_f1"]) * 100
        delta_worst = (r2["val_worst_recall"] - r1["val_worst_recall"]) * 100
        print(
            f"  --> Delta (V2 - V1): Val Macro F1: {delta_f1:+.2f}%, "
            f"Worst Recall: {delta_worst:+.2f}%"
        )
        print("-" * 110)

    print("\n" + "=" * 110)
    print("PER-CLASS RECALL ABLATION: T, A, S and R, U, V (Validation Signer B)")
    print("=" * 110)
    print(f"{'Candidate':<24} | {'Class':<5} | {'V1 Recall':<10} | {'V2 Recall':<10} | {'Delta'}")
    print("-" * 70)
    for cand_name in candidates_list:
        for c in ["T", "A", "S", "R", "U", "V"]:
            rec_v1 = results_v1[cand_name]["per_class"][c]["recall"] * 100
            rec_v2 = results_v2[cand_name]["per_class"][c]["recall"] * 100
            delta_rec = rec_v2 - rec_v1
            print(
                f"{cand_name:<24} | {c:<5} | {rec_v1:8.2f}% | "
                f"{rec_v2:8.2f}% | {delta_rec:+6.2f}%"
            )
        print("-" * 70)


if __name__ == "__main__":
    main()
