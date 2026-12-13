"""Controlled 3-way ablation experiment: Feature Representation V1 vs V2 vs V3.

Compares all five candidate architectures under identical:
- Real Pugeault & Bowden 60,000-sample dataset
- Signer-aware split (Train: A, C, E; Val: B; Test: D strictly sequestered)
- 2-fold symmetrical signer-grouped CV
- Model architectures and default hyperparameters
- Random seed (42)
- Calibration policy
- Evaluation and latency benchmarking methodology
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
from scipy.stats import wasserstein_distance  # type: ignore[import-untyped]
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
    GeometricFeatureExtractorV3,
)
from asl_translator.infrastructure.ml.model_bundle import save_model_bundle

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_feature_ablation_v3")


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
        failures.append(f"Model size {size_mb:.2f}MB exceeds {TARGET_MAX_SIZE_MB}MB")

    passes_all = len(failures) == 0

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
        "latency_median_ms": latency["median_ms"],
        "latency_p95_ms": latency["p95_ms"],
        "artifact_size_mb": size_mb,
        "threshold_passes": passes_all,
        "threshold_failures": failures,
        "threshold_checks": {
            "macro_f1": bool(val_perf.macro_f1 >= 0.90),
            "worst_class_recall": bool(val_perf.worst_recall >= 0.80),
            "mean_latency": bool(latency["mean_ms"] < TARGET_MEAN_LATENCY_MS),
            "p95_latency": bool(latency["p95_ms"] < TARGET_P95_LATENCY_MS),
            "brier_score": bool(val_perf.brier_score <= 0.15),
            "artifact_size": bool(size_mb < TARGET_MAX_SIZE_MB),
        },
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
    logger.info("STARTING CONTROLLED 3-WAY ABLATION: V1 (107) vs V2 (111) vs V3 (111 Intrinsic)")
    logger.info("================================================================================")

    # 1. Load precomputed V1 and V2 results from existing ablation report to ensure exact parity
    existing_ablation_file = output_dir / "feature_v1_vs_v2_ablation_report.json"
    if not existing_ablation_file.exists():
        logger.error("Existing V1 vs V2 ablation report not found!")
        return

    with existing_ablation_file.open("r", encoding="utf-8") as f:
        existing_data = json.load(f)

    results_v1 = {k: v["v1"] for k, v in existing_data["results"].items()}
    results_v2 = {k: v["v2"] for k, v in existing_data["results"].items()}

    # 2. Load Dataset under V3 (111 intrinsic features)
    logger.info("Loading dataset with FeatureExtractorV3 (111 intrinsic features)...")
    fe_v3 = GeometricFeatureExtractorV3()
    X_v3, y_v3, signers_v3, summary_v3 = load_dataset(dataset_path, fe_v3)
    splits_v3 = create_dataset_splits(
        X_v3, y_v3, signers_v3, fe_v3.get_feature_names(), random_state=42
    )

    # Strict isolation check
    assert "D" not in set(splits_v3.signers_train), "CRITICAL LEAKAGE: Signer D in train!"
    assert "D" not in set(splits_v3.signers_val), "CRITICAL LEAKAGE: Signer D in val!"
    logger.info("Signer D isolation verified: strictly sequestered.")

    cv_splits_v3 = build_signer_grouped_cv_splits(
        splits_v3.y_train, splits_v3.signers_train, random_state=42
    )

    classes = sorted(set(splits_v3.y_train))
    candidates_list = [
        "logistic_regression",
        "linear_svc",
        "svc_rbf",
        "random_forest",
        "hist_gradient_boosting",
    ]

    results_v3: dict[str, Any] = {}
    checkpoint_file = output_dir / "temp_v3_results_checkpoint.json"
    if checkpoint_file.exists():
        try:
            with checkpoint_file.open("r", encoding="utf-8") as cf:
                results_v3 = json.load(cf)
            logger.info(f"Loaded {len(results_v3)} cached V3 candidate results from checkpoint.")
        except Exception as e:
            logger.warning(f"Could not load checkpoint: {e}")

    for cand_name in candidates_list:
        if cand_name in results_v3:
            logger.info(f"Skipping already computed V3 candidate: {cand_name}")
            continue

        logger.info(f"\n--- Running V3 Evaluation for Candidate: {cand_name} ---")
        pipe_v3 = build_candidate_pipelines(random_state=42)[cand_name]
        res_v3 = run_candidate_evaluation(
            candidate_name=cand_name,
            pipeline=pipe_v3,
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
        results_v3[cand_name] = res_v3
        with checkpoint_file.open("w", encoding="utf-8") as cf:
            json.dump(results_v3, cf, indent=2)

    # 3. Compute V3 Domain Shift vs V2 vs V1
    logger.info("\nComputing V3 Cross-Signer Domain Shift...")
    domain_shift_v3 = {}
    for c in ["T", "A", "S", "R", "U", "V"]:
        tr_c = splits_v3.X_train[splits_v3.y_train == c]
        val_c = splits_v3.X_val[splits_v3.y_val == c]
        w_all = [float(wasserstein_distance(tr_c[:, j], val_c[:, j])) for j in range(111)]
        domain_shift_v3[c] = {
            "mean_w1": float(np.mean(w_all)),
            "coords_mean_w1": float(np.mean(w_all[:63])),
            "distances_mean_w1": float(np.mean(w_all[63:89])),
        }

    # 4. Build 3-Way Comparison Structure
    comparison_3way: dict[str, Any] = {}
    for cand_name in candidates_list:
        r1 = results_v1[cand_name]
        r2 = results_v2[cand_name]
        r3 = results_v3[cand_name]

        for _ver_key, r in [("v1", r1), ("v2", r2)]:
            if "threshold_checks" not in r:
                r["threshold_checks"] = {
                    "macro_f1": bool(r["val_macro_f1"] >= 0.90),
                    "worst_class_recall": bool(r["val_worst_recall"] >= 0.80),
                    "mean_latency": bool(r["latency_mean_ms"] < TARGET_MEAN_LATENCY_MS),
                    "p95_latency": bool(r["latency_p95_ms"] < TARGET_P95_LATENCY_MS),
                    "brier_score": bool(r["val_brier_score"] <= 0.15),
                    "artifact_size": bool(r["artifact_size_mb"] < TARGET_MAX_SIZE_MB),
                }

        comparison_3way[cand_name] = {
            "v1": r1,
            "v2": r2,
            "v3": r3,
            "delta_v2_vs_v1": {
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
            "delta_v3_vs_v2": {
                "cv_macro_f1": r3["cv_macro_f1_mean"] - r2["cv_macro_f1_mean"],
                "val_accuracy": r3["val_accuracy"] - r2["val_accuracy"],
                "val_macro_f1": r3["val_macro_f1"] - r2["val_macro_f1"],
                "val_worst_recall": r3["val_worst_recall"] - r2["val_worst_recall"],
                "brier_score": r3["val_brier_score"] - r2["val_brier_score"],
                "recall_T": r3["per_class"]["T"]["recall"] - r2["per_class"]["T"]["recall"],
                "recall_A": r3["per_class"]["A"]["recall"] - r2["per_class"]["A"]["recall"],
                "recall_S": r3["per_class"]["S"]["recall"] - r2["per_class"]["S"]["recall"],
                "recall_R": r3["per_class"]["R"]["recall"] - r2["per_class"]["R"]["recall"],
                "recall_U": r3["per_class"]["U"]["recall"] - r2["per_class"]["U"]["recall"],
                "recall_V": r3["per_class"]["V"]["recall"] - r2["per_class"]["V"]["recall"],
            },
            "delta_v3_vs_v1": {
                "cv_macro_f1": r3["cv_macro_f1_mean"] - r1["cv_macro_f1_mean"],
                "val_accuracy": r3["val_accuracy"] - r1["val_accuracy"],
                "val_macro_f1": r3["val_macro_f1"] - r1["val_macro_f1"],
                "val_worst_recall": r3["val_worst_recall"] - r1["val_worst_recall"],
                "brier_score": r3["val_brier_score"] - r1["val_brier_score"],
                "recall_T": r3["per_class"]["T"]["recall"] - r1["per_class"]["T"]["recall"],
                "recall_A": r3["per_class"]["A"]["recall"] - r1["per_class"]["A"]["recall"],
                "recall_S": r3["per_class"]["S"]["recall"] - r1["per_class"]["S"]["recall"],
                "recall_R": r3["per_class"]["R"]["recall"] - r1["per_class"]["R"]["recall"],
                "recall_U": r3["per_class"]["U"]["recall"] - r1["per_class"]["U"]["recall"],
                "recall_V": r3["per_class"]["V"]["recall"] - r1["per_class"]["V"]["recall"],
            },
        }

    report_data = {
        "experiment": (
            "Feature Representation 3-Way Ablation: V1 (107) vs V2 (111) vs V3 (111 Intrinsic)"
        ),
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
        "domain_shift_v3": domain_shift_v3,
        "results": comparison_3way,
    }

    report_file = output_dir / "feature_v1_v2_v3_ablation_report.json"
    with report_file.open("w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    logger.info(f"\n3-Way Ablation report written to: {report_file}")

    # 5. Print Formatted Comparison Table
    print("\n" + "=" * 125)
    print("CONTROLLED 3-WAY FEATURE ABLATION RESULTS: V1 (107) vs V2 (111) vs V3 (111 Intrinsic)")
    print("=" * 125)
    print(
        f"{'Candidate':<24} | {'Vers':<4} | {'CV F1 (Mean)':<12} | {'Val Acc':<9} | "
        f"{'Val Macro F1':<13} | {'Worst Recall (Class)':<22} | {'Brier':<7} | {'Pass?'}"
    )
    print("-" * 125)
    for cand_name in candidates_list:
        for ver_key, label in [("v1", "V1"), ("v2", "V2"), ("v3", "V3")]:
            r = comparison_3way[cand_name][ver_key]
            pass_str = "PASS" if r["threshold_passes"] else "FAIL"
            print(
                f"{cand_name:<24} | {label:<4} | {r['cv_macro_f1_mean']:<12.4f} | "
                f"{r['val_accuracy']*100:<7.2f}% | {r['val_macro_f1']:<13.4f} | "
                f"{r['val_worst_recall']*100:5.2f}% ({r['val_worst_class']:<2}) | "
                f"{r['val_brier_score']:<7.4f} | {pass_str}"
            )
        print("-" * 125)


if __name__ == "__main__":
    main()
