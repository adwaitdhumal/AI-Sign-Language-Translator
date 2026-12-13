"""Controlled Model-Capacity Experiment: Compact 2-Layer MLP on Feature Representation V3.

Evaluates the approved compact 2-layer MLP (111 -> 64 -> 32 -> 24) against V3 baselines:
- Dataset: Real Pugeault & Bowden 60,000-sample dataset (24 classes)
- Feature Representation: V3 (111-dim intrinsic hand-coordinate representation)
- Train: Signers A, C, E (33,357 samples)
- Validation: Signer B (13,809 samples)
- Test: Signer D (12,834 samples) — STRICTLY SEQUESTERED AND UNTOUCHED
- CV: 2-fold symmetrical signer-grouped CV on training set
- Latency: Standardized single-sample benchmark (50 warmup, 1000 measurement runs)
- Calibration: Multiclass Brier score evaluation via evaluate_model_performance
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Ensure backend root is in sys.path
backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

# ruff: noqa: E402
import numpy as np
from scripts.train_recognition_model import (
    build_signer_grouped_cv_splits,
    measure_inference_latency,
)
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

from asl_translator.infrastructure.ml.compact_mlp import (
    build_compact_mlp_pipeline,
    get_fitted_mlp_parameter_count,
    get_mlp_architecture_metadata,
)
from asl_translator.infrastructure.ml.dataset import create_dataset_splits, load_dataset
from asl_translator.infrastructure.ml.evaluation import (
    TARGET_MAX_SIZE_MB,
    TARGET_MEAN_LATENCY_MS,
    TARGET_P95_LATENCY_MS,
    evaluate_model_performance,
)
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    GeometricFeatureExtractorV3,
)
from asl_translator.infrastructure.ml.model_bundle import save_model_bundle

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_model_capacity_experiment")


def evaluate_mlp_candidate(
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
    """Train and evaluate the compact MLP under grouped CV and unseen validation signer."""
    logger.info("  Starting 2-Fold Symmetrical Signer-Grouped Cross-Validation...")

    fold_f1s: list[float] = []
    fold_accs: list[float] = []
    fold_details: list[dict[str, Any]] = []

    t_cv_start = time.perf_counter()
    for fold_idx, (tr_idx, val_idx, val_signer, tr_signers) in enumerate(cv_splits, start=1):
        logger.info(f"    Fold {fold_idx}: Train on {tr_signers}, Validate on {val_signer}...")
        fold_pipe = clone(pipeline)
        t_fstart = time.perf_counter()
        fold_pipe.fit(X_train[tr_idx], y_train[tr_idx])
        f_train_sec = time.perf_counter() - t_fstart

        fold_preds = fold_pipe.predict(X_train[val_idx])
        fold_f1 = float(f1_score(y_train[val_idx], fold_preds, average="macro", zero_division=0))
        fold_acc = float(accuracy_score(y_train[val_idx], fold_preds))

        fold_f1s.append(fold_f1)
        fold_accs.append(fold_acc)
        fold_details.append(
            {
                "fold": fold_idx,
                "train_signers": tr_signers,
                "val_signer": val_signer,
                "fit_time_sec": f_train_sec,
                "macro_f1": fold_f1,
                "accuracy": fold_acc,
            }
        )
        logger.info(
            f"    Fold {fold_idx} result: F1={fold_f1:.4f}, Acc={fold_acc*100:.2f}% (in {f_train_sec:.2f}s)"
        )

    cv_time_sec = time.perf_counter() - t_cv_start
    cv_macro_f1_mean = float(np.mean(fold_f1s))
    cv_macro_f1_std = float(np.std(fold_f1s))
    logger.info(
        f"  Grouped CV complete: Mean F1 = {cv_macro_f1_mean:.4f} +/- {cv_macro_f1_std:.4f}"
    )

    # 2. Fit on Full Training Partition (Signers A, C, E)
    logger.info("  Fitting compact MLP on full training partition (Signers A, C, E)...")
    t_fit_start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time_sec = time.perf_counter() - t_fit_start
    logger.info(f"  Fit complete in {fit_time_sec:.2f}s.")

    # 3. Evaluate on Unseen Validation Signer (Signer B)
    logger.info("  Evaluating predictions on unseen Validation Signer B...")
    y_val_pred = pipeline.predict(X_val)
    y_val_proba = pipeline.predict_proba(X_val)
    val_perf = evaluate_model_performance(y_val, y_val_pred, y_val_proba, classes=classes)

    # 4. Latency Benchmark (50 warmup, 1000 measurement runs)
    logger.info("  Executing single-sample inference latency benchmark (Protocol Section 17)...")
    latency = measure_inference_latency(pipeline, X_val[0], warmup_runs=50, measure_runs=1000)
    logger.info(
        f"  Latency benchmark: Mean={latency['mean_ms']:.4f}ms, Median={latency['median_ms']:.4f}ms, "
        f"P95={latency['p95_ms']:.4f}ms"
    )

    # 5. Serialized Size
    temp_path = output_dir / f"temp_compact_mlp_{schema_version}.joblib"
    save_model_bundle(
        pipeline=pipeline,
        feature_names=feature_names,
        classes=classes,
        file_path=temp_path,
        feature_schema_version=schema_version,
    )
    size_mb = temp_path.stat().st_size / (1024.0 * 1024.0)
    temp_path.unlink(missing_ok=True)
    logger.info(f"  Serialized artifact size: {size_mb:.4f} MB")

    # 6. Parameter count
    param_count = get_fitted_mlp_parameter_count(pipeline)
    logger.info(f"  Fitted parameter count: {param_count:,}")

    # 7. Threshold Audit
    failures: list[str] = list(val_perf.threshold_failures)
    if latency["mean_ms"] >= TARGET_MEAN_LATENCY_MS:
        failures.append(
            f"Mean latency {latency['mean_ms']:.2f}ms exceeds threshold {TARGET_MEAN_LATENCY_MS}ms"
        )
    if latency["p95_ms"] >= TARGET_P95_LATENCY_MS:
        failures.append(
            f"P95 latency {latency['p95_ms']:.2f}ms exceeds threshold {TARGET_P95_LATENCY_MS}ms"
        )
    if size_mb >= TARGET_MAX_SIZE_MB:
        failures.append(
            f"Model artifact size {size_mb:.2f}MB exceeds threshold {TARGET_MAX_SIZE_MB}MB"
        )

    passes_all = len(failures) == 0

    threshold_checks = {
        "macro_f1": bool(val_perf.macro_f1 >= 0.90),
        "worst_class_recall": bool(val_perf.worst_recall >= 0.80),
        "mean_latency": bool(latency["mean_ms"] < TARGET_MEAN_LATENCY_MS),
        "p95_latency": bool(latency["p95_ms"] < TARGET_P95_LATENCY_MS),
        "brier_score": bool(val_perf.brier_score <= 0.15),
        "artifact_size": bool(size_mb < TARGET_MAX_SIZE_MB),
    }

    return {
        "candidate": "compact_mlp",
        "architecture_metadata": get_mlp_architecture_metadata(),
        "fitted_parameter_count": param_count,
        "schema_version": schema_version,
        "cv_fold_1_f1": fold_f1s[0],
        "cv_fold_2_f1": fold_f1s[1],
        "cv_macro_f1_mean": cv_macro_f1_mean,
        "cv_macro_f1_std": cv_macro_f1_std,
        "cv_details": fold_details,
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
        "latency_median_ms": latency["median_ms"],
        "latency_p95_ms": latency["p95_ms"],
        "artifact_size_mb": size_mb,
        "threshold_passes": passes_all,
        "threshold_failures": failures,
        "threshold_checks": threshold_checks,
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
    output_dir = Path("models")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = Path("data/asl_static_landmarks.parquet")

    if not dataset_path.exists():
        logger.error(f"Dataset not found at {dataset_path}")
        return

    logger.info("================================================================================")
    logger.info("STAGE 3: CONTROLLED MODEL-CAPACITY EXPERIMENT (COMPACT 2-LAYER MLP)")
    logger.info("================================================================================")

    # 1. Load V3 Baselines for Direct Comparison
    ablation_3way_file = output_dir / "feature_v1_v2_v3_ablation_report.json"
    if not ablation_3way_file.exists():
        logger.error("3-way ablation report not found!")
        return

    with ablation_3way_file.open("r", encoding="utf-8") as f:
        ablation_data = json.load(f)

    v3_baselines = {cand: data["v3"] for cand, data in ablation_data["results"].items()}

    # 2. Load Dataset under Feature Representation V3
    logger.info("Loading dataset with FeatureExtractorV3 (111 intrinsic features)...")
    fe_v3 = GeometricFeatureExtractorV3()
    X_v3, y_v3, signers_v3, summary_v3 = load_dataset(dataset_path, fe_v3)
    splits_v3 = create_dataset_splits(
        X_v3, y_v3, signers_v3, fe_v3.get_feature_names(), random_state=42
    )

    # Strict Signer D Sequestration Verification
    assert "D" not in set(splits_v3.signers_train), "CRITICAL LEAKAGE: Signer D in train!"
    assert "D" not in set(splits_v3.signers_val), "CRITICAL LEAKAGE: Signer D in val!"
    assert set(splits_v3.signers_test) == {"D"}, "Test set must contain only Signer D!"
    logger.info("Signer D isolation verified: strictly sequestered and untouched.")

    # 3. Setup Symmetrical 2-Fold Grouped CV
    cv_splits_v3 = build_signer_grouped_cv_splits(
        splits_v3.y_train, splits_v3.signers_train, random_state=42
    )
    classes = sorted(set(splits_v3.y_train))

    # 4. Construct and Evaluate Compact MLP Pipeline
    mlp_pipeline = build_compact_mlp_pipeline(random_state=42, max_iter=150)
    mlp_results = evaluate_mlp_candidate(
        pipeline=mlp_pipeline,
        X_train=splits_v3.X_train,
        y_train=splits_v3.y_train,
        signers_train=splits_v3.signers_train,
        X_val=splits_v3.X_val,
        y_val=splits_v3.y_val,
        classes=classes,
        feature_names=splits_v3.feature_names,
        schema_version=fe_v3.schema_version,
        output_dir=output_dir,
        cv_splits=cv_splits_v3,
    )

    # 5. Compute Deltas vs V3 Baselines
    deltas_vs_baselines: dict[str, Any] = {}
    for cand_name, base_res in v3_baselines.items():
        deltas_vs_baselines[cand_name] = {
            "delta_accuracy": mlp_results["val_accuracy"] - base_res["val_accuracy"],
            "delta_macro_f1": mlp_results["val_macro_f1"] - base_res["val_macro_f1"],
            "delta_worst_recall": mlp_results["val_worst_recall"] - base_res["val_worst_recall"],
            "delta_brier": mlp_results["val_brier_score"] - base_res["val_brier_score"],
            "delta_latency_mean_ms": mlp_results["latency_mean_ms"] - base_res["latency_mean_ms"],
            "delta_recall_T": mlp_results["per_class"]["T"]["recall"]
            - base_res["per_class"]["T"]["recall"],
            "delta_recall_A": mlp_results["per_class"]["A"]["recall"]
            - base_res["per_class"]["A"]["recall"],
            "delta_recall_S": mlp_results["per_class"]["S"]["recall"]
            - base_res["per_class"]["S"]["recall"],
            "delta_recall_R": mlp_results["per_class"]["R"]["recall"]
            - base_res["per_class"]["R"]["recall"],
            "delta_recall_U": mlp_results["per_class"]["U"]["recall"]
            - base_res["per_class"]["U"]["recall"],
            "delta_recall_V": mlp_results["per_class"]["V"]["recall"]
            - base_res["per_class"]["V"]["recall"],
        }

    # 6. Save Comprehensive Report
    report_payload = {
        "experiment": "Controlled Model-Capacity Experiment: Compact 2-Layer MLP on Feature V3",
        "dataset_samples": {
            "train": len(splits_v3.y_train),
            "val": len(splits_v3.y_val),
            "test_sequestered": len(splits_v3.y_test),
        },
        "signer_partitions": {
            "train": sorted(set(splits_v3.signers_train)),
            "val": sorted(set(splits_v3.signers_val)),
            "test": sorted(set(splits_v3.signers_test)),
        },
        "classes": classes,
        "compact_mlp": mlp_results,
        "v3_baselines": v3_baselines,
        "deltas_vs_baselines": deltas_vs_baselines,
    }

    report_file = output_dir / "model_capacity_mlp_report.json"
    with report_file.open("w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)
    logger.info(f"Report successfully written to {report_file}")

    # 7. Print Master Summary Table
    print("\n" + "=" * 135)
    print("CONTROLLED MODEL-CAPACITY EXPERIMENT: COMPACT 2-LAYER MLP vs V3 BASELINES")
    print("=" * 135)
    print(
        f"{'Model Architecture':<25} | {'CV F1 (Mean)':<12} | {'Val Acc':<8} | {'Val F1':<8} | "
        f"{'Worst Recall (Class)':<22} | {'Brier':<7} | {'Mean Lat':<9} | {'P95 Lat':<9} | {'Pass?'}"
    )
    print("-" * 135)

    # Print V3 Baselines
    for cand_name, r in v3_baselines.items():
        pass_str = "PASS" if r["threshold_passes"] else "FAIL"
        print(
            f"{cand_name:<25} | {r['cv_macro_f1_mean']:<12.4f} | {r['val_accuracy']*100:<6.2f}% | "
            f"{r['val_macro_f1']:<8.4f} | {r['val_worst_recall']*100:5.2f}% ({r['val_worst_class']:<2}) | "
            f"{r['val_brier_score']:<7.4f} | {r['latency_mean_ms']:<6.2f}ms | {r['latency_p95_ms']:<6.2f}ms | {pass_str}"
        )

    print("-" * 135)
    # Print Compact MLP
    mlp_pass = "PASS" if mlp_results["threshold_passes"] else "FAIL"
    print(
        f"{'compact_mlp (111->64->32->24)':<25} | {mlp_results['cv_macro_f1_mean']:<12.4f} | "
        f"{mlp_results['val_accuracy']*100:<6.2f}% | {mlp_results['val_macro_f1']:<8.4f} | "
        f"{mlp_results['val_worst_recall']*100:5.2f}% ({mlp_results['val_worst_class']:<2}) | "
        f"{mlp_results['val_brier_score']:<7.4f} | {mlp_results['latency_mean_ms']:<6.2f}ms | "
        f"{mlp_results['latency_p95_ms']:<6.2f}ms | {mlp_pass}"
    )
    print("=" * 135)


if __name__ == "__main__":
    main()
