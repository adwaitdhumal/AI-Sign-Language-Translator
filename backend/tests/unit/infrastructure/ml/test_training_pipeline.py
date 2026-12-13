"""Unit tests for the reproducible training and candidate evaluation pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scripts.train_recognition_model import (
    build_candidate_pipelines,
    measure_inference_latency,
    train_and_evaluate_candidates,
)

from asl_translator.infrastructure.ml.dataset import ALL_SCHEMA_COLUMNS
from asl_translator.infrastructure.ml.geometric_feature_extractor import TOTAL_FEATURE_DIM


def test_build_candidate_pipelines() -> None:
    """Verifies all five candidate architectures are defined in the pipeline factory."""
    pipelines = build_candidate_pipelines(random_state=42)
    expected_names = {
        "logistic_regression",
        "linear_svc",
        "svc_rbf",
        "random_forest",
        "hist_gradient_boosting",
    }
    assert set(pipelines.keys()) == expected_names


def test_measure_inference_latency() -> None:
    """Inference latency measurement runs warmups and returns distribution statistics."""
    pipelines = build_candidate_pipelines(random_state=42)
    lr = pipelines["logistic_regression"]

    rng = np.random.RandomState(42)
    X = rng.randn(30, TOTAL_FEATURE_DIM)
    y = np.array(["A", "B", "C"] * 10)
    lr.fit(X, y)

    stats = measure_inference_latency(lr, X[0], warmup_runs=5, measure_runs=20)

    for key in ("mean_ms", "median_ms", "p95_ms", "p99_ms", "min_ms", "max_ms"):
        assert key in stats
        assert stats[key] >= 0.0


def test_train_and_evaluate_candidates_execution(tmp_path: Path) -> None:
    """Pipeline executes end-to-end and outputs structured evaluation report."""
    csv_path = tmp_path / "synthetic_test_dataset.csv"
    output_dir = tmp_path / "model_output"

    # Generate small valid CSV with 3 classes, 3 signers, 60 samples
    classes = ["A", "B", "C"]
    signers = ["signer_1", "signer_2", "signer_3"]

    sample_idx = 0
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(ALL_SCHEMA_COLUMNS)

        for signer in signers:
            for cls_idx, cls in enumerate(classes):
                for rep in range(10):
                    row = [
                        f"sample_{sample_idx}",
                        signer,
                        cls,
                        "Right",
                    ]
                    # 21 landmarks x,y,z
                    for lm_idx in range(21):
                        offset = cls_idx * 0.1 + rep * 0.001
                        row.extend(
                            [
                                str(0.1 * lm_idx + offset),
                                str(0.2 * lm_idx + offset),
                                str(0.01 * lm_idx),
                            ]
                        )
                    writer.writerow(row)
                    sample_idx += 1

    report = train_and_evaluate_candidates(
        dataset_path=csv_path,
        output_dir=output_dir,
        random_state=42,
        allow_extended_digits=False,
        warmup_runs=5,
        measure_runs=10,
    )

    assert "status" in report
    assert "candidates" in report
    assert len(report["candidates"]) == 5

    report_file = output_dir / "training_evaluation_report.json"
    assert report_file.exists()

    with report_file.open("r", encoding="utf-8") as f:
        saved_data = json.load(f)
        assert saved_data["status"] == report["status"]
