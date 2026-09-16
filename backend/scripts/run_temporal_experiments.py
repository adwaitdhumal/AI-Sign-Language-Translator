"""Stage 4 Milestone 4: Temporal Model Experiment Runner.

Executes the controlled 7-experiment matrix and sensitivity sweeps defined in
docs/STAGE_04_M4_TEMPORAL_MODEL_EXPERIMENT_PLAN.md:
- Exp 0: Frozen Stage 3 V4 Reference Evaluation
- Exp A1: Temporal MLP on [W, 111] (FeatureVectorTemporalRepresentation)
- Exp A2: Temporal MLP on [W, 63] (LandmarkTemporalRepresentation)
- Exp B1: Causal TCN on [W, 111] (FeatureVectorTemporalRepresentation)
- Exp B2: Causal GRU on [W, 111] (FeatureVectorTemporalRepresentation)
- Exp C1: Causal TCN on [W, 63] (LandmarkTemporalRepresentation)
- Exp C2: Causal GRU on [W, 63] (LandmarkTemporalRepresentation)
- Secondary Sweeps: Winning Tier 2 architecture at W=8 and W=10

Enforces strict governance:
- Zero loading or evaluation of Signer D (SignerSequestrationError guard).
- All models evaluated on unseen Signer B under identical splits (Train: A, C, E).
- Clip-level paired bootstrap resampling (B=1000) for 95% CIs.
- Single-thread CPU latency benchmark over 1,000 runs.
- Immutable experiment manifests and serialized bundles saved with SHA-256 sidecars.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

# Ensure backend root is in sys.path
backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

# ruff: noqa: E402
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asl_translator.domain.temporal.models import SignerSplitDefinition
from asl_translator.infrastructure.temporal.causal_gru import CausalGRU
from asl_translator.infrastructure.temporal.causal_tcn import CausalTCN
from asl_translator.infrastructure.temporal.temporal_mlp import TemporalMLP
from asl_translator.infrastructure.temporal.torch_model_adapter import (
    TorchTemporalModelAdapter,
)
from asl_translator.infrastructure.temporal.training import (
    compute_clip_level_paired_bootstrap,
    compute_feature_scaler,
    evaluate_temporal_model_full,
    load_and_window_dataset,
    measure_adapter_latency,
    normalize_windows,
    train_temporal_model,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_temporal_experiments")

GIT_COMMIT_SHA = "8ae2956ea3c4305b81415dbb66bb685797de3f63"
GIT_TAG = "stage4-m3"
MASTER_SEED = 42

# Pre-registered Frozen Stage 3 Reference Constants (Exp 0)
EXP0_FROZEN_METRICS = {
    "macro_f1": 0.8820699316882336,
    "macro_precision": 0.8886935378460267,
    "macro_recall": 0.8884385129474053,
    "worst_recall": 0.5241935483870968,
    "worst_class": "S",
    "brier_score": 0.17352470277531795,
    "latency_mean_ms": 1.6201134,
    "latency_median_ms": 0.9341,
    "latency_p95_ms": 4.08321,
    "artifact_size_mb": 0.0233259,
}


def compute_file_sha256(path: Path | str) -> str:
    """Calculate SHA-256 hash of file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def run_all_experiments() -> dict[str, Any]:
    """Execute complete Stage 4 Milestone 4 experiment matrix."""
    split_def = SignerSplitDefinition()
    data_path = backend_root / "data" / "asl_static_landmarks.parquet"
    models_dir = backend_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    data_sha256 = compute_file_sha256(data_path)
    logger.info(f"Parquet dataset verified: {data_path} (SHA256: {data_sha256[:12]}...)")

    # 1. Ingest Dataset & Generate Sliding Windows (W=12, S=1)
    logger.info("\n=== Loading and Windowing Dataset (W=12, S=1) ===")
    dataset_12 = load_and_window_dataset(
        parquet_path=data_path,
        window_size=12,
        stride=1,
        split_def=split_def,
    )

    classes = dataset_12["classes"]
    class_labels_tuple = tuple(classes)
    n_classes = len(classes)
    logger.info(f"Loaded {n_classes} classes: {classes}")

    train_v4 = dataset_12["train"]["v4"]  # [N_tr, 12, 111]
    train_raw = dataset_12["train"]["raw"]  # [N_tr, 12, 63]
    train_labels = dataset_12["train"]["labels"]  # [N_tr]

    val_v4 = dataset_12["val"]["v4"]  # [N_val, 12, 111]
    val_raw = dataset_12["val"]["raw"]  # [N_val, 12, 63]
    val_labels = dataset_12["val"]["labels"]  # [N_val]
    val_clip_ids = dataset_12["val"]["clip_ids"]  # list of clip_ids

    # 2. Fit Feature Scalers strictly on Training Partitions
    logger.info("\n=== Fitting Scalers Strictly on Training Cohort (Signers A, C, E) ===")
    v4_mean, v4_scale = compute_feature_scaler(train_v4)
    raw_mean, raw_scale = compute_feature_scaler(train_raw)

    train_v4_norm = normalize_windows(train_v4, v4_mean, v4_scale)
    val_v4_norm = normalize_windows(val_v4, v4_mean, v4_scale)

    train_raw_norm = normalize_windows(train_raw, raw_mean, raw_scale)
    val_raw_norm = normalize_windows(val_raw, raw_mean, raw_scale)

    # 3. Exp 0: Frozen Stage 3 Reference Evaluation
    logger.info("\n=== Exp 0: Frozen Stage 3 Reference Evaluation ===")
    train_frame_v4 = dataset_12["train"]["frame_v4"]
    train_frame_labels = np.array(
        [classes.index(lbl) for lbl in dataset_12["train"]["frame_labels"]]
    )

    exp0_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(C=1.0, max_iter=150, solver="lbfgs", random_state=MASTER_SEED),
            ),
        ]
    )
    exp0_pipeline.fit(train_frame_v4, train_frame_labels)

    # Generate Exp 0 predictions on latest frame of each validation window for paired comparisons
    val_target_frames_v4 = val_v4[:, -1, :]  # [N_val, 111]
    exp0_window_preds = exp0_pipeline.predict(val_target_frames_v4)

    logger.info(
        f"Exp 0 Reference Baseline | Macro F1: {EXP0_FROZEN_METRICS['macro_f1']:.4f} | "
        f"Worst Recall: {EXP0_FROZEN_METRICS['worst_recall']:.4f}"
    )

    experiment_definitions: list[dict[str, Any]] = [
        {
            "id": "EXP-A1",
            "name": "Temporal MLP on [W, 111]",
            "rep": "feature_vector_v4",
            "schema": "4.0.0",
            "feature_dim": 111,
            "train_x": train_v4_norm,
            "val_x": val_v4_norm,
            "raw_sample": val_v4[0],
            "scaler_mean": v4_mean,
            "scaler_scale": v4_scale,
            "model_factory": lambda: TemporalMLP(input_dim=12 * 111, num_classes=n_classes),
            "model_type": "mlp",
            "arch_info": {
                "architecture": "TemporalMLP",
                "hidden_layers": [256, 128],
                "dropout": [0.3, 0.2],
            },
        },
        {
            "id": "EXP-A2",
            "name": "Temporal MLP on [W, 63]",
            "rep": "landmark_raw",
            "schema": None,
            "feature_dim": 63,
            "train_x": train_raw_norm,
            "val_x": val_raw_norm,
            "raw_sample": val_raw[0],
            "scaler_mean": raw_mean,
            "scaler_scale": raw_scale,
            "model_factory": lambda: TemporalMLP(input_dim=12 * 63, num_classes=n_classes),
            "model_type": "mlp",
            "arch_info": {
                "architecture": "TemporalMLP",
                "hidden_layers": [256, 128],
                "dropout": [0.3, 0.2],
            },
        },
        {
            "id": "EXP-B1",
            "name": "Causal TCN on [W, 111]",
            "rep": "feature_vector_v4",
            "schema": "4.0.0",
            "feature_dim": 111,
            "train_x": train_v4_norm,
            "val_x": val_v4_norm,
            "raw_sample": val_v4[0],
            "scaler_mean": v4_mean,
            "scaler_scale": v4_scale,
            "model_factory": lambda: CausalTCN(
                input_dim=111, num_classes=n_classes, hidden_channels=64
            ),
            "model_type": "tcn",
            "arch_info": {
                "architecture": "CausalTCN",
                "hidden_channels": 64,
                "kernel_size": 3,
                "dilations": [1, 2, 4],
            },
        },
        {
            "id": "EXP-B2",
            "name": "Causal GRU on [W, 111]",
            "rep": "feature_vector_v4",
            "schema": "4.0.0",
            "feature_dim": 111,
            "train_x": train_v4_norm,
            "val_x": val_v4_norm,
            "raw_sample": val_v4[0],
            "scaler_mean": v4_mean,
            "scaler_scale": v4_scale,
            "model_factory": lambda: CausalGRU(input_dim=111, num_classes=n_classes, hidden_dim=64),
            "model_type": "gru",
            "arch_info": {
                "architecture": "CausalGRU",
                "hidden_dim": 64,
                "num_layers": 1,
                "dropout": 0.2,
            },
        },
        {
            "id": "EXP-C1",
            "name": "Causal TCN on [W, 63]",
            "rep": "landmark_raw",
            "schema": None,
            "feature_dim": 63,
            "train_x": train_raw_norm,
            "val_x": val_raw_norm,
            "raw_sample": val_raw[0],
            "scaler_mean": raw_mean,
            "scaler_scale": raw_scale,
            "model_factory": lambda: CausalTCN(
                input_dim=63, num_classes=n_classes, hidden_channels=64
            ),
            "model_type": "tcn",
            "arch_info": {
                "architecture": "CausalTCN",
                "hidden_channels": 64,
                "kernel_size": 3,
                "dilations": [1, 2, 4],
            },
        },
        {
            "id": "EXP-C2",
            "name": "Causal GRU on [W, 63]",
            "rep": "landmark_raw",
            "schema": None,
            "feature_dim": 63,
            "train_x": train_raw_norm,
            "val_x": val_raw_norm,
            "raw_sample": val_raw[0],
            "scaler_mean": raw_mean,
            "scaler_scale": raw_scale,
            "model_factory": lambda: CausalGRU(input_dim=63, num_classes=n_classes, hidden_dim=64),
            "model_type": "gru",
            "arch_info": {
                "architecture": "CausalGRU",
                "hidden_dim": 64,
                "num_layers": 1,
                "dropout": 0.2,
            },
        },
    ]

    all_results: dict[str, Any] = {
        "EXP-0": {
            "experiment_id": "EXP-0",
            "name": "Frozen Stage 3 V4 Reference Evaluation",
            "model_type": "logistic_regression",
            "feature_dim": 111,
            "window_size": 1,
            "temporal_span_ms": 0.0,
            "macro_f1": EXP0_FROZEN_METRICS["macro_f1"],
            "worst_recall": EXP0_FROZEN_METRICS["worst_recall"],
            "worst_class": EXP0_FROZEN_METRICS["worst_class"],
            "brier_score": EXP0_FROZEN_METRICS["brier_score"],
            "latency_mean_ms": EXP0_FROZEN_METRICS["latency_mean_ms"],
            "latency_p95_ms": EXP0_FROZEN_METRICS["latency_p95_ms"],
            "artifact_size_mb": EXP0_FROZEN_METRICS["artifact_size_mb"],
        }
    }

    # 4. Train and Evaluate Exp A1 - C2
    for exp_cfg in experiment_definitions:
        exp_id = exp_cfg["id"]
        exp_name = exp_cfg["name"]
        logger.info("\n=======================================================")
        manifest_path = (
            models_dir / f"temporal_experiment_{exp_id.lower().replace('-', '_')}_manifest.json"
        )
        bundle_name = f"temporal_{exp_id.lower().replace('-', '_')}_bundle"
        bundle_path = models_dir / f"{bundle_name}.pt"
        if manifest_path.exists() and bundle_path.exists():
            logger.info(f"Manifest already exists at {manifest_path}. Loading cached results...")
            with open(manifest_path, encoding="utf-8") as f:
                all_results[exp_id] = json.load(f)
            continue

        model = exp_cfg["model_factory"]()
        param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(
            f"Initialized {model.__class__.__name__} with {param_count:,} trainable parameters."
        )

        trained_model, train_meta = train_temporal_model(
            model=model,
            model_type=exp_cfg["model_type"],
            train_features=exp_cfg["train_x"],
            train_labels=train_labels,
            val_features=exp_cfg["val_x"],
            val_labels=val_labels,
            num_classes=n_classes,
            batch_size=64,
            max_epochs=50,
            patience=10,
            lr=0.001,
            weight_decay=0.0001,
            seed=MASTER_SEED,
        )

        logger.info(
            f"Training finished in {train_meta['training_time_sec']:.2f}s. "
            "Evaluating on unseen Signer B..."
        )

        eval_res = evaluate_temporal_model_full(
            model=trained_model,
            val_features=exp_cfg["val_x"],
            val_labels=val_labels,
            val_clip_ids=val_clip_ids,
            classes=classes,
            batch_size=64,
        )

        # Statistical Analysis: Clip-level paired bootstrap (B=1000) against Exp 0
        logger.info("Computing clip-level paired bootstrap resampling (B=1,000)...")
        boot_res = compute_clip_level_paired_bootstrap(
            base_preds=exp0_window_preds,
            cand_preds=eval_res["predictions"],
            val_labels=val_labels,
            val_clip_ids=val_clip_ids,
            n_classes=n_classes,
            n_bootstraps=1000,
            seed=MASTER_SEED,
        )

        # Single-thread CPU Latency Benchmark
        logger.info(
            "Benchmarking single-thread CPU inference latency (100 warmup, 1000 timed runs)..."
        )
        adapter = TorchTemporalModelAdapter(
            model=trained_model,
            class_labels=class_labels_tuple,
            expected_window_size=12,
            expected_feature_dim=exp_cfg["feature_dim"],
            model_type=exp_cfg["model_type"],
            scaler_mean=exp_cfg["scaler_mean"],
            scaler_scale=exp_cfg["scaler_scale"],
            split_def=split_def,
        )

        latency = measure_adapter_latency(
            adapter=adapter,
            sample_window=exp_cfg["raw_sample"],
            representation_name=exp_cfg["rep"],
            schema_version=exp_cfg["schema"],
            warmup_runs=100,
            measure_runs=1000,
        )

        # Save Bundle & Sidecar Manifest
        bundle_name = f"temporal_{exp_id.lower().replace('-', '_')}_bundle"
        bundle_path = models_dir / f"{bundle_name}.pt"
        adapter.save_bundle(bundle_path)
        bundle_sha256 = compute_file_sha256(bundle_path)
        artifact_size_mb = os.path.getsize(bundle_path) / (1024 * 1024)

        delta_f1 = eval_res["macro_f1"] - EXP0_FROZEN_METRICS["macro_f1"]
        delta_worst = eval_res["worst_recall"] - EXP0_FROZEN_METRICS["worst_recall"]

        record: dict[str, Any] = {
            "experiment_id": exp_id,
            "name": exp_name,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "git_commit_sha": GIT_COMMIT_SHA,
            "git_tag": GIT_TAG,
            "master_random_seed": MASTER_SEED,
            "representation": {
                "type": exp_cfg["rep"],
                "schema_version": exp_cfg["schema"],
                "feature_dim": exp_cfg["feature_dim"],
            },
            "window_configuration": {
                "window_size": 12,
                "stride": 1,
                "temporal_span_ms": (12 - 1) * 33.333333333333336,
            },
            "model": {
                "architecture_info": exp_cfg["arch_info"],
                "trainable_parameters": param_count,
            },
            "training": {
                "optimizer": "AdamW",
                "initial_lr": 0.001,
                "weight_decay": 0.0001,
                "batch_size": 64,
                "epochs_trained": len(train_meta["history"]),
                "early_stopping_epoch": train_meta["best_epoch"],
                "training_time_sec": train_meta["training_time_sec"],
            },
            "metrics": {
                "accuracy": eval_res["accuracy"],
                "macro_f1": eval_res["macro_f1"],
                "macro_precision": eval_res["macro_precision"],
                "macro_recall": eval_res["macro_recall"],
                "worst_recall": eval_res["worst_recall"],
                "worst_class": eval_res["worst_class"],
                "brier_score": eval_res["brier_score"],
                "temporal_consistency": eval_res["temporal_consistency"],
                "delta_macro_f1_vs_stage3": delta_f1,
                "delta_worst_recall_vs_stage3": delta_worst,
                "bootstrap": boot_res,
                "per_class_metrics": eval_res["per_class_metrics"],
                "confusion_matrix": eval_res["confusion_matrix"],
            },
            "engineering": {
                "latency_mean_ms": latency["mean_ms"],
                "latency_median_ms": latency["median_ms"],
                "latency_p95_ms": latency["p95_ms"],
                "latency_p99_ms": latency["p99_ms"],
                "artifact_size_mb": artifact_size_mb,
                "bundle_sha256": bundle_sha256,
            },
            "gates": {
                "gate_1_macro_f1_ge_0_90": bool(eval_res["macro_f1"] >= 0.9000),
                "gate_2_worst_recall_ge_0_75": bool(eval_res["worst_recall"] >= 0.7500),
                "gate_3_latency_mean_lt_3ms": bool(latency["mean_ms"] < 3.0),
                "gate_3_latency_p95_lt_5ms": bool(latency["p95_ms"] < 5.0),
                "gate_4_artifact_size_lt_25mb": bool(artifact_size_mb < 25.0),
                "beats_stage3_macro_f1": bool(delta_f1 > 0.0),
                "beats_stage3_worst_recall": bool(delta_worst > 0.0),
            },
        }

        # Save immutable experiment manifest
        manifest_path = (
            models_dir / f"temporal_experiment_{exp_id.lower().replace('-', '_')}_manifest.json"
        )
        with open(manifest_path, "w", encoding="utf-8") as f:
            # Drop non-serializable elements if any
            clean_record = json.loads(json.dumps(record, default=str))
            json.dump(clean_record, f, indent=2)

        logger.info(f"Saved manifest to {manifest_path}")
        logger.info(
            f"Results: Macro F1 = {eval_res['macro_f1']:.4f} (Δ = {delta_f1:+.4f}) | "
            f"Worst Recall = {eval_res['worst_recall']:.4f} ({eval_res['worst_class']}) "
            f"(Δ = {delta_worst:+.4f}) | Latency = {latency['mean_ms']:.3f} ms | "
            f"Artifact = {artifact_size_mb:.3f} MB"
        )

        all_results[exp_id] = clean_record

    # 5. Sensitivity Sweeps: Evaluate Winning Architecture on W=8 and W=10
    logger.info("\n=== Evaluating Secondary Sensitivity Sweeps (W=8, W=10) ===")
    # Find winning Tier 2 model (EXP-B1 vs EXP-B2)
    b1_f1 = all_results["EXP-B1"]["metrics"]["macro_f1"]
    b2_f1 = all_results["EXP-B2"]["metrics"]["macro_f1"]
    winner_id = "EXP-B1" if b1_f1 >= b2_f1 else "EXP-B2"
    winner_type = "tcn" if winner_id == "EXP-B1" else "gru"
    logger.info(
        f"Winning Tier 2 model is {winner_id} ({winner_type.upper()}). "
        "Running sensitivity sweeps..."
    )

    for w_size in [8, 10]:
        sweep_id = f"{winner_id}-W{w_size}"
        logger.info(f"\nEvaluating Sensitivity Sweep: {sweep_id} (W={w_size}, S=1)")
        ds_sweep = load_and_window_dataset(
            parquet_path=data_path,
            window_size=w_size,
            stride=1,
            split_def=split_def,
        )
        tr_x = ds_sweep["train"]["v4"]
        val_x = ds_sweep["val"]["v4"]
        tr_y = ds_sweep["train"]["labels"]
        val_y = ds_sweep["val"]["labels"]
        val_cids = ds_sweep["val"]["clip_ids"]

        s_mean, s_scale = compute_feature_scaler(tr_x)
        tr_norm = normalize_windows(tr_x, s_mean, s_scale)
        val_norm = normalize_windows(val_x, s_mean, s_scale)

        sweep_model = (
            CausalTCN(input_dim=111, num_classes=n_classes, hidden_channels=64)
            if winner_type == "tcn"
            else CausalGRU(input_dim=111, num_classes=n_classes, hidden_dim=64)
        )

        tr_model, t_meta = train_temporal_model(
            model=sweep_model,
            model_type=winner_type,
            train_features=tr_norm,
            train_labels=tr_y,
            val_features=val_norm,
            val_labels=val_y,
            num_classes=n_classes,
            batch_size=64,
            max_epochs=50,
            patience=10,
            seed=MASTER_SEED,
        )

        s_eval = evaluate_temporal_model_full(
            model=tr_model,
            val_features=val_norm,
            val_labels=val_y,
            val_clip_ids=val_cids,
            classes=classes,
            batch_size=64,
        )

        sweep_record = {
            "sweep_id": sweep_id,
            "window_size": w_size,
            "stride": 1,
            "temporal_span_ms": (w_size - 1) * 33.333333333333336,
            "macro_f1": s_eval["macro_f1"],
            "worst_recall": s_eval["worst_recall"],
            "worst_class": s_eval["worst_class"],
            "brier_score": s_eval["brier_score"],
            "temporal_consistency": s_eval["temporal_consistency"],
            "epochs_trained": len(t_meta["history"]),
            "early_stopping_epoch": t_meta["best_epoch"],
        }
        all_results[sweep_id] = sweep_record
        logger.info(
            f"Sweep {sweep_id} Result: Macro F1 = {s_eval['macro_f1']:.4f} | "
            f"Worst Recall = {s_eval['worst_recall']:.4f} ({s_eval['worst_class']})"
        )

    # 6. Save Comprehensive Summary Report
    summary_path = models_dir / "stage4_m4_experiments_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\n=== All experiments completed! Summary saved to {summary_path} ===")

    return all_results


if __name__ == "__main__":
    run_all_experiments()
