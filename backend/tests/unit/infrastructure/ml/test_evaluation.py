"""Unit tests for evaluation metrics and Multiclass Brier score."""

from __future__ import annotations

import numpy as np
import pytest

from asl_translator.infrastructure.ml.evaluation import (
    compute_multiclass_brier_score,
    evaluate_model_performance,
)


def test_brier_score_perfect_predictions() -> None:
    """Perfect 1.0 probability assignments yield a Brier score of 0.0."""
    classes = ["A", "B", "C"]
    y_true = np.array(["A", "B", "C"])
    y_proba = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    score = compute_multiclass_brier_score(y_true, y_proba, classes)
    assert pytest.approx(score, abs=1e-6) == 0.0


def test_brier_score_completely_wrong_predictions() -> None:
    """100% confident wrong predictions yield a Brier score of 2.0."""
    classes = ["A", "B"]
    y_true = np.array(["A", "A"])
    y_proba = np.array(
        [
            [0.0, 1.0],
            [0.0, 1.0],
        ]
    )

    score = compute_multiclass_brier_score(y_true, y_proba, classes)
    assert pytest.approx(score, abs=1e-6) == 2.0


def test_evaluate_model_performance_passing_thresholds() -> None:
    """High-performing model passes all thresholds."""
    classes = ["A", "B"]
    y_true = np.array(["A", "A", "B", "B"])
    y_pred = np.array(["A", "A", "B", "B"])
    y_proba = np.array(
        [
            [0.95, 0.05],
            [0.90, 0.10],
            [0.05, 0.95],
            [0.10, 0.90],
        ]
    )

    metrics = evaluate_model_performance(y_true, y_pred, y_proba, classes)

    assert metrics.accuracy == 1.0
    assert metrics.macro_f1 == 1.0
    assert metrics.worst_recall == 1.0
    assert metrics.brier_score < 0.05
    assert metrics.thresholds_passed is True
    assert metrics.threshold_failures == []


def test_evaluate_model_performance_failing_thresholds() -> None:
    """Poorly performing model fails thresholds with informative messages."""
    classes = ["A", "B"]
    y_true = np.array(["A", "A", "B", "B"])
    y_pred = np.array(["B", "B", "B", "B"])  # Misses all 'A's
    y_proba = np.array(
        [
            [0.40, 0.60],
            [0.45, 0.55],
            [0.10, 0.90],
            [0.15, 0.85],
        ]
    )

    metrics = evaluate_model_performance(y_true, y_pred, y_proba, classes)

    assert metrics.thresholds_passed is False
    assert any("Worst class recall" in f for f in metrics.threshold_failures)
    assert any("Macro F1" in f for f in metrics.threshold_failures)
