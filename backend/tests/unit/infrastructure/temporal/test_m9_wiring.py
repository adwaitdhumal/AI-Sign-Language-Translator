"""Unit tests for M9 continuous benchmark execution wiring and synthetic pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from asl_translator.domain.temporal.models import SignerSplitDefinition
from asl_translator.infrastructure.ml.dataset import PRIMARY_CLASSES
from asl_translator.infrastructure.ml.temporal.manifest import ExperimentManifestGenerator
from asl_translator.infrastructure.temporal.torch_model_adapter import (
    TorchTemporalModelAdapter,
)
from asl_translator.infrastructure.temporal.training import (
    compute_feature_scaler,
    evaluate_temporal_model_full,
    measure_adapter_latency,
    normalize_windows,
    train_temporal_model,
)
from backend.scripts.run_m8_continuous_benchmark import (
    build_model_candidate,
    parse_args,
    verify_dataset_c_preconditions,
)


def test_m9_cli_parser_options() -> None:
    """CLI parser must accept M9 validation session and training configuration flags."""
    import sys
    from unittest.mock import patch

    test_args = [
        "run_m8_continuous_benchmark.py",
        "--model", "tcn",
        "--window-size", "12",
        "--seed", "42",
        "--val-session", "SES03",
        "--epochs", "5",
        "--batch-size", "16",
        "--learning-rate", "0.005",
        "--patience", "2",
        "--manifest-only",
    ]
    with patch.object(sys, "argv", test_args):
        args = parse_args()
        assert args.model == "tcn"
        assert args.window_size == 12
        assert args.seed == 42
        assert args.val_session == "SES03"
        assert args.epochs == 5
        assert args.batch_size == 16
        assert args.learning_rate == 0.005
        assert args.patience == 2
        assert args.manifest_only is True


def test_m9_preconditions_fail_closed_when_unadmitted(tmp_path: Path) -> None:
    """Precondition verification must reject unadmitted or missing Dataset C."""
    # 1. Non-existent root
    is_valid, errors = verify_dataset_c_preconditions(
        data_root=tmp_path / "nonexistent",
        manifest_path=tmp_path / "nonexistent" / "manifest.json",
    )
    assert is_valid is False
    assert any("does not exist" in e for e in errors)

    # 2. Manifest with pending admission
    data_dir = tmp_path / "dataset_c"
    data_dir.mkdir(parents=True)
    manifest_file = data_dir / "dataset_c_manifest.json"
    manifest_file.write_text(
        json.dumps({
            "dataset_id": "DATASET_C_TEST",
            "admission_status": "PENDING_ADMISSION",
            "qc_state": "PENDING_AUDIT",
        }),
        encoding="utf-8",
    )

    is_valid, errors = verify_dataset_c_preconditions(
        data_root=data_dir,
        manifest_path=manifest_file,
    )
    assert is_valid is False
    assert any("must be 'ADMITTED'" in e for e in errors)


def test_m9_synthetic_pipeline_execution_and_bundle_emission(tmp_path: Path) -> None:
    """Small synthetic dataset verifies tensors execute through training, val, test, bundle, and manifest."""
    classes = sorted(PRIMARY_CLASSES)
    n_classes = len(classes)
    W = 12
    D = 111

    # Synthetic training, validation, and test windows
    rng = np.random.default_rng(42)
    n_train, n_val, n_test = 20, 10, 10

    train_x = rng.normal(loc=0.5, scale=1.0, size=(n_train, W, D)).astype(np.float32)
    train_y = rng.integers(low=0, high=n_classes, size=(n_train,)).astype(np.int64)

    val_x = rng.normal(loc=0.5, scale=1.0, size=(n_val, W, D)).astype(np.float32)
    val_y = rng.integers(low=0, high=n_classes, size=(n_val,)).astype(np.int64)
    val_clips = [f"val_clip_{i}" for i in range(n_val)]

    test_x = rng.normal(loc=0.5, scale=1.0, size=(n_test, W, D)).astype(np.float32)
    test_y = rng.integers(low=0, high=n_classes, size=(n_test,)).astype(np.int64)
    test_clips = [f"test_clip_{i}" for i in range(n_test)]

    # 1. Feature scaler fitted strictly on training windows
    mean, scale = compute_feature_scaler(train_x)
    train_norm = normalize_windows(train_x, mean, scale)
    val_norm = normalize_windows(val_x, mean, scale)
    test_norm = normalize_windows(test_x, mean, scale)

    # 2. Build model candidate
    model = build_model_candidate("mlp", window_size=W, feature_dim=D, num_classes=n_classes)

    # 3. Train temporal model
    trained_model, train_meta = train_temporal_model(
        model=model,
        model_type="mlp",
        train_features=train_norm,
        train_labels=train_y,
        val_features=val_norm,
        val_labels=val_y,
        num_classes=n_classes,
        batch_size=8,
        max_epochs=2,
        patience=2,
        lr=0.01,
        seed=42,
    )
    assert "best_epoch" in train_meta
    assert "training_time_sec" in train_meta

    # 4. Evaluate on validation
    val_metrics = evaluate_temporal_model_full(
        model=trained_model,
        val_features=val_norm,
        val_labels=val_y,
        val_clip_ids=val_clips,
        classes=classes,
        batch_size=8,
    )
    assert 0.0 <= val_metrics["macro_f1"] <= 1.0
    assert 0.0 <= val_metrics["accuracy"] <= 1.0
    assert len(val_metrics["per_class_metrics"]) == n_classes
    assert len(val_metrics["confusion_matrix"]) == n_classes

    # 5. Evaluate on test (held-out C-S010)
    test_metrics = evaluate_temporal_model_full(
        model=trained_model,
        val_features=test_norm,
        val_labels=test_y,
        val_clip_ids=test_clips,
        classes=classes,
        batch_size=8,
    )
    assert 0.0 <= test_metrics["macro_f1"] <= 1.0

    # 6. Adapter latency measurement
    adapter = TorchTemporalModelAdapter(
        model=trained_model,
        class_labels=tuple(classes),
        expected_window_size=W,
        expected_feature_dim=D,
        model_type="mlp",
        scaler_mean=mean,
        scaler_scale=scale,
    )
    latency_metrics = measure_adapter_latency(
        adapter=adapter,
        sample_window=val_norm[0],
        warmup_runs=5,
        measure_runs=10,
    )
    assert "median_ms" in latency_metrics
    assert latency_metrics["median_ms"] > 0.0

    # 7. Persist model bundle
    bundle_path = tmp_path / "model_bundle_mlp_w12_s42.pt"
    adapter.save_bundle(
        bundle_path,
        metadata={"seed": 42, "val_macro_f1": val_metrics["macro_f1"]},
    )
    assert bundle_path.exists()
    sidecar_json = bundle_path.with_suffix(".json")
    assert sidecar_json.exists()
    sidecar_data = json.loads(sidecar_json.read_text(encoding="utf-8"))
    assert sidecar_data["model_type"] == "mlp"
    assert "sha256" in sidecar_data

    # 8. Manifest emission
    generator = ExperimentManifestGenerator(repo_root=tmp_path)
    manifest = generator.create_manifest(
        model_name="MLP",
        model_configuration={"architecture": "TemporalMLP"},
        window_size=W,
        random_seed=42,
        training_configuration={"epochs": 2, "batch_size": 8},
        evaluation_configuration={
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "latency_metrics": latency_metrics,
        },
    )
    manifest_file = tmp_path / "manifest_mlp_w12_s42.json"
    manifest.save(manifest_file)
    assert manifest_file.exists()
    m_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert m_data["random_seed"] == 42
    assert "evaluation_configuration" in m_data
