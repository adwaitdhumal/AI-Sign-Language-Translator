"""Unit tests for Stage 4 M4 temporal training and evaluation pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from asl_translator.domain.temporal.errors import SignerSequestrationError
from asl_translator.domain.temporal.models import SignerSplitDefinition
from asl_translator.domain.vision.models import Handedness
from asl_translator.infrastructure.temporal.temporal_mlp import TemporalMLP
from asl_translator.infrastructure.temporal.torch_model_adapter import (
    TorchTemporalModelAdapter,
)
from asl_translator.infrastructure.temporal.training import (
    WindowTensorDataset,
    compute_clip_level_paired_bootstrap,
    compute_feature_scaler,
    evaluate_temporal_model_full,
    load_and_window_dataset,
    measure_adapter_latency,
    normalize_windows,
    row_to_normalized_hand,
    row_to_raw_landmarks_array,
    train_temporal_model,
)


class TestWindowTensorDataset:
    """Test WindowTensorDataset wrapping."""

    def test_dataset_len_and_getitem(self) -> None:
        features = np.zeros((10, 12, 111), dtype=np.float32)
        labels = np.arange(10, dtype=np.int64)
        ds = WindowTensorDataset(features, labels)

        assert len(ds) == 10
        feat, lbl = ds[0]
        assert isinstance(feat, torch.Tensor)
        assert isinstance(lbl, torch.Tensor)
        assert feat.shape == (12, 111)
        assert lbl.item() == 0


class TestFeatureScaler:
    """Test feature scaler fitting and normalization."""

    def test_compute_feature_scaler_and_normalize(self) -> None:
        rng = np.random.default_rng(42)
        # N=50, W=12, D=10
        data = rng.normal(loc=5.0, scale=2.0, size=(50, 12, 10)).astype(np.float32)
        # Set one constant feature
        data[:, :, 0] = 3.0

        mean, scale = compute_feature_scaler(data)
        assert mean.shape == (10,)
        assert scale.shape == (10,)
        assert np.isclose(mean[0], 3.0, atol=1e-5)
        assert scale[0] == 1.0  # Constant feature guarded against zero division

        norm = normalize_windows(data, mean, scale)
        assert norm.shape == (50, 12, 10)
        assert np.allclose(norm[:, :, 0], 0.0, atol=1e-5)
        # Normalized mean should be near 0 for active features
        for d in range(1, 10):
            assert np.isclose(np.mean(norm[:, :, d]), 0.0, atol=1e-2)
            assert np.isclose(np.std(norm[:, :, d]), 1.0, atol=1e-1)


class TestParquetRowExtraction:
    """Test converting parquet row to NormalizedHand and raw landmarks array."""

    def test_row_to_normalized_hand(self) -> None:
        row: dict[str, Any] = {"handedness": "Right"}
        for i in range(21):
            row[f"landmark_{i}_x"] = float(i * 0.01)
            row[f"landmark_{i}_y"] = float(i * 0.02)
            row[f"landmark_{i}_z"] = float(i * 0.03)

        hand = row_to_normalized_hand(row)
        assert len(hand.landmarks) == 21
        assert hand.handedness == Handedness.RIGHT
        assert hand.landmarks[5].x == pytest.approx(0.05)
        assert hand.landmarks[5].y == pytest.approx(0.10)
        assert hand.landmarks[5].z == pytest.approx(0.15)

    def test_row_to_raw_landmarks_array(self) -> None:
        row: dict[str, Any] = {}
        for i in range(21):
            row[f"landmark_{i}_x"] = 0.1
            row[f"landmark_{i}_y"] = 0.2
            row[f"landmark_{i}_z"] = 0.3

        raw = row_to_raw_landmarks_array(row)
        assert raw.shape == (63,)
        assert raw[0] == pytest.approx(0.1)
        assert raw[1] == pytest.approx(0.2)
        assert raw[2] == pytest.approx(0.3)


class TestLoadAndWindowDataset:
    """Test loading and windowing from parquet file."""

    def test_signer_d_sequestration_rejection(self, tmp_path: Path) -> None:
        """Loading data containing sealed signers must raise SignerSequestrationError."""
        parquet_file = tmp_path / "leak_d.parquet"
        schema_fields = [
            pa.field("sample_id", pa.string()),
            pa.field("signer_id", pa.string()),
            pa.field("label", pa.string()),
            pa.field("handedness", pa.string()),
        ]
        for i in range(21):
            schema_fields.extend(
                [
                    pa.field(f"landmark_{i}_x", pa.float32()),
                    pa.field(f"landmark_{i}_y", pa.float32()),
                    pa.field(f"landmark_{i}_z", pa.float32()),
                ]
            )

        schema = pa.schema(schema_fields)
        data = {
            "sample_id": ["B_a_color_1_0001"],
            "signer_id": ["B"],
            "label": ["A"],
            "handedness": ["Right"],
        }
        for i in range(21):
            data[f"landmark_{i}_x"] = [0.1]
            data[f"landmark_{i}_y"] = [0.2]
            data[f"landmark_{i}_z"] = [0.3]

        table = pa.Table.from_pydict(data, schema=schema)
        pq.write_table(table, str(parquet_file))

        # Test with custom split def where B is sealed to verify split.is_signer_sealed() check.
        custom_split = SignerSplitDefinition(sealed_signers=frozenset({"B"}))
        with pytest.raises(SignerSequestrationError, match="Sealed signer detected"):
            load_and_window_dataset(parquet_file, split_def=custom_split)

    def test_synthetic_window_creation(self, tmp_path: Path) -> None:
        """Verify window extraction without cross-clip leakage."""
        parquet_file = tmp_path / "valid_data.parquet"
        schema_fields = [
            pa.field("sample_id", pa.string()),
            pa.field("signer_id", pa.string()),
            pa.field("label", pa.string()),
            pa.field("handedness", pa.string()),
        ]
        for i in range(21):
            schema_fields.extend(
                [
                    pa.field(f"landmark_{i}_x", pa.float32()),
                    pa.field(f"landmark_{i}_y", pa.float32()),
                    pa.field(f"landmark_{i}_z", pa.float32()),
                ]
            )
        schema = pa.schema(schema_fields)

        # Create 2 clips for Signer A, 1 clip for Signer B
        # Clip 1: A_A_color_1 (15 frames -> 15 - 12 + 1 = 4 windows)
        # Clip 2: A_B_color_1 (10 frames -> < 12, 0 windows)
        # Clip 3: B_A_color_1 (14 frames -> 14 - 12 + 1 = 3 windows)
        rows: list[dict[str, Any]] = []
        for f in range(15):
            r = {
                "sample_id": f"A_A_color_1_{f:04d}",
                "signer_id": "A",
                "label": "A",
                "handedness": "Right",
            }
            for i in range(21):
                r[f"landmark_{i}_x"] = float(f * 0.01)
                r[f"landmark_{i}_y"] = float(f * 0.01)
                r[f"landmark_{i}_z"] = float(f * 0.01)
            rows.append(r)

        for f in range(10):
            r = {
                "sample_id": f"A_B_color_1_{f:04d}",
                "signer_id": "A",
                "label": "B",
                "handedness": "Right",
            }
            for i in range(21):
                r[f"landmark_{i}_x"] = 0.0
                r[f"landmark_{i}_y"] = 0.0
                r[f"landmark_{i}_z"] = 0.0
            rows.append(r)

        for f in range(14):
            r = {
                "sample_id": f"B_A_color_1_{f:04d}",
                "signer_id": "B",
                "label": "A",
                "handedness": "Right",
            }
            for i in range(21):
                r[f"landmark_{i}_x"] = 0.5
                r[f"landmark_{i}_y"] = 0.5
                r[f"landmark_{i}_z"] = 0.5
            rows.append(r)

        col_data: dict[str, list[Any]] = {k: [row[k] for row in rows] for k in rows[0]}
        table = pa.Table.from_pydict(col_data, schema=schema)
        pq.write_table(table, str(parquet_file))

        res = load_and_window_dataset(parquet_file, window_size=12, stride=1)
        assert len(res["train"]["v4"]) == 4
        assert res["train"]["v4"].shape == (4, 12, 111)
        assert res["train"]["raw"].shape == (4, 12, 63)
        assert len(res["val"]["v4"]) == 3
        assert res["val"]["v4"].shape == (3, 12, 111)
        assert res["val"]["raw"].shape == (3, 12, 63)


class TestTrainingAndEvaluation:
    """Test PyTorch training loop and full evaluation functions."""

    def test_train_temporal_mlp_toy(self) -> None:
        """Verify train_temporal_model executes and stops properly."""
        model = TemporalMLP(input_dim=12 * 111, num_classes=2)
        # Synthetic data: 40 train, 20 val
        train_x = np.random.randn(40, 12, 111).astype(np.float32)
        train_y = np.random.randint(0, 2, size=40).astype(np.int64)
        val_x = np.random.randn(20, 12, 111).astype(np.float32)
        val_y = np.random.randint(0, 2, size=20).astype(np.int64)

        trained_model, meta = train_temporal_model(
            model=model,
            model_type="temporal_mlp",
            train_features=train_x,
            train_labels=train_y,
            val_features=val_x,
            val_labels=val_y,
            num_classes=2,
            batch_size=16,
            max_epochs=2,
            patience=2,
        )

        assert meta["best_epoch"] in (1, 2)
        assert "best_val_macro_f1" in meta
        assert "history" in meta
        assert len(meta["history"]) == 2

    def test_evaluate_temporal_model_full(self) -> None:
        model = TemporalMLP(input_dim=12 * 111, num_classes=3)
        val_x = np.random.randn(30, 12, 111).astype(np.float32)
        val_y = np.array([0] * 10 + [1] * 10 + [2] * 10, dtype=np.int64)
        clip_ids = ["clip_1"] * 15 + ["clip_2"] * 15
        classes = ["A", "B", "C"]

        eval_res = evaluate_temporal_model_full(
            model=model,
            val_features=val_x,
            val_labels=val_y,
            val_clip_ids=clip_ids,
            classes=classes,
            batch_size=16,
        )

        assert "accuracy" in eval_res
        assert "macro_f1" in eval_res
        assert "worst_recall" in eval_res
        assert "worst_class" in eval_res
        assert "brier_score" in eval_res
        assert "temporal_consistency" in eval_res
        assert "confusion_matrix" in eval_res
        assert len(eval_res["confusion_matrix"]) == 3
        assert eval_res["temporal_consistency"] >= 0.0

    def test_compute_clip_level_paired_bootstrap(self) -> None:
        """Verify paired clip-level bootstrap resampling."""
        val_labels = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0], dtype=np.int64)
        base_preds = np.array([0, 1, 1, 0, 2, 2, 0, 1, 1, 0], dtype=np.int64)
        cand_preds = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0], dtype=np.int64)  # Perfect
        val_clip_ids = ["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4", "c5", "c5"]

        boot_res = compute_clip_level_paired_bootstrap(
            base_preds=base_preds,
            cand_preds=cand_preds,
            val_labels=val_labels,
            val_clip_ids=val_clip_ids,
            n_classes=3,
            n_bootstraps=50,
            seed=42,
        )

        assert "delta_macro_f1_mean" in boot_res
        assert "delta_macro_f1_ci_lower" in boot_res
        assert "delta_macro_f1_ci_upper" in boot_res
        assert "delta_worst_recall_mean" in boot_res
        assert boot_res["delta_macro_f1_mean"] >= 0.0  # Candidate was better
        assert boot_res["n_bootstraps"] == 50
        assert boot_res["n_clips"] == 5


class TestLatencyMeasurement:
    """Test adapter latency measurement function."""

    def test_measure_adapter_latency(self) -> None:
        model = TemporalMLP(input_dim=12 * 111, num_classes=24)
        adapter = TorchTemporalModelAdapter(
            model=model,
            expected_window_size=12,
            expected_feature_dim=111,
            class_labels=tuple(chr(ord("A") + i) for i in range(24)),
            model_type="mlp",
        )
        sample = np.zeros((12, 111), dtype=np.float32)

        lat = measure_adapter_latency(
            adapter=adapter,
            sample_window=sample,
            representation_name="feature_vector_v4",
            schema_version="4.0.0",
            warmup_runs=5,
            measure_runs=10,
        )

        assert "mean_ms" in lat
        assert "p95_ms" in lat
        assert "p99_ms" in lat
        assert lat["mean_ms"] > 0.0
