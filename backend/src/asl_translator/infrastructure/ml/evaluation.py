"""Evaluation metrics and benchmark scoring for sign recognition models.

Implements standard macro metrics, per-class breakdown, worst-case class recall,
and the Multiclass Brier Score calibration metric.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

TARGET_MACRO_F1 = 0.90
TARGET_WORST_RECALL = 0.80
TARGET_MAX_BRIER = 0.15
TARGET_MEAN_LATENCY_MS = 3.0
TARGET_P95_LATENCY_MS = 5.0
TARGET_MAX_SIZE_MB = 25.0


@dataclass(frozen=True, slots=True)
class ModelEvaluationMetrics:
    """Quantitative performance and calibration metrics for a candidate model."""

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    worst_recall: float
    worst_class: str
    brier_score: float
    per_class_metrics: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    classes: list[str]
    thresholds_passed: bool
    threshold_failures: list[str]


def compute_multiclass_brier_score(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: list[str],
) -> float:
    """Compute the Multiclass Brier Score across N samples and K classes.

    Formula:
        BS = (1 / N) * sum_{i=1}^N sum_{k=1}^K (p_{ik} - y_{ik})^2

    Scale: 0.0 <= BS <= 2.0 (lower is better, 0.0 is perfect calibration and 100% accuracy).
    """
    n_samples = len(y_true)
    if n_samples == 0:
        return 0.0

    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_one_hot = np.zeros_like(y_proba, dtype=np.float64)

    for i, label in enumerate(y_true):
        idx = class_to_idx.get(label)
        if idx is not None and idx < y_proba.shape[1]:
            y_one_hot[i, idx] = 1.0

    brier = np.sum((y_proba - y_one_hot) ** 2) / float(n_samples)
    return float(brier)


def evaluate_model_performance(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    classes: list[str],
) -> ModelEvaluationMetrics:
    """Compute complete classification and calibration metrics against ground truth.

    Evaluates mandatory Stage 3 thresholds:
        - Macro F1 >= 0.90
        - Worst-case class recall >= 0.80
        - Multiclass Brier Score <= 0.15
    """
    acc = float(accuracy_score(y_true, y_pred))

    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )

    macro_prec = float(np.mean(precisions))
    macro_rec = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))

    per_class: dict[str, dict[str, float]] = {}
    worst_recall = 1.0
    worst_class = classes[0] if classes else "unknown"

    for i, cls_name in enumerate(classes):
        r = float(recalls[i])
        per_class[cls_name] = {
            "precision": float(precisions[i]),
            "recall": r,
            "f1": float(f1s[i]),
            "support": int(supports[i]),
        }
        if r < worst_recall:
            worst_recall = r
            worst_class = cls_name

    brier = compute_multiclass_brier_score(y_true, y_proba, classes)
    conf_mat = confusion_matrix(y_true, y_pred, labels=classes).tolist()

    failures: list[str] = []
    if macro_f1 < TARGET_MACRO_F1:
        failures.append(f"Macro F1 {macro_f1:.4f} below threshold {TARGET_MACRO_F1:.2f}")
    if worst_recall < TARGET_WORST_RECALL:
        failures.append(
            f"Worst class recall ({worst_class}: {worst_recall:.4f}) "
            f"below threshold {TARGET_WORST_RECALL:.2f}"
        )
    if brier > TARGET_MAX_BRIER:
        failures.append(
            f"Multiclass Brier Score {brier:.4f} exceeds threshold {TARGET_MAX_BRIER:.2f}"
        )

    return ModelEvaluationMetrics(
        accuracy=acc,
        macro_precision=macro_prec,
        macro_recall=macro_rec,
        macro_f1=macro_f1,
        worst_recall=worst_recall,
        worst_class=worst_class,
        brier_score=brier,
        per_class_metrics=per_class,
        confusion_matrix=conf_mat,
        classes=classes,
        thresholds_passed=len(failures) == 0,
        threshold_failures=failures,
    )
