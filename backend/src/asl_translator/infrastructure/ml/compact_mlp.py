"""Compact 2-layer Multi-Layer Perceptron (MLP) for Stage 3 ASL fingerspelling recognition.

Architecture:
    Input: 111 dimensions (V3 intrinsic hand-coordinate representation)
    Hidden Layer 1: 64 units, ReLU activation
    Hidden Layer 2: 32 units, ReLU activation
    Output Layer: 24 units, Softmax activation (cross-entropy / log-loss)
Trainable Parameters:
    W1: 111 x 64 = 7,104
    b1: 64
    W2: 64 x 32 = 2,048
    b2: 32
    W3: 32 x 24 = 768
    b3: 24
    Total: 10,040 parameters (~40.16 KB float32, ~80.32 KB float64)
"""

from __future__ import annotations

from typing import Any

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Architecture hyperparameter constants
MLP_INPUT_DIM: int = 111
MLP_HIDDEN_LAYERS: tuple[int, int] = (64, 32)
MLP_OUTPUT_CLASSES: int = 24
MLP_ACTIVATION: str = "relu"
MLP_SOLVER: str = "adam"
MLP_ALPHA: float = 0.01  # L2 regularization weight
MLP_LEARNING_RATE_INIT: float = 0.001
MLP_DEFAULT_MAX_ITER: int = 150
MLP_EARLY_STOPPING: bool = True
MLP_VALIDATION_FRACTION: float = 0.1
MLP_N_ITER_NO_CHANGE: int = 10


def build_compact_mlp_pipeline(
    random_state: int = 42,
    max_iter: int = MLP_DEFAULT_MAX_ITER,
) -> Pipeline:
    """Construct the standardized compact 2-layer MLP pipeline with StandardScaler.

    Args:
        random_state: Deterministic seed for reproducible weight initialization and data shuffling.
        max_iter: Maximum optimization iterations for the Adam optimizer.

    Returns:
        Configured Scikit-learn Pipeline instance.
    """
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=MLP_HIDDEN_LAYERS,
                    activation=MLP_ACTIVATION,
                    solver=MLP_SOLVER,
                    alpha=MLP_ALPHA,
                    learning_rate_init=MLP_LEARNING_RATE_INIT,
                    max_iter=max_iter,
                    random_state=random_state,
                    early_stopping=MLP_EARLY_STOPPING,
                    validation_fraction=MLP_VALIDATION_FRACTION,
                    n_iter_no_change=MLP_N_ITER_NO_CHANGE,
                ),
            ),
        ]
    )


def count_mlp_parameters(
    input_dim: int = MLP_INPUT_DIM,
    hidden_layers: tuple[int, int] = MLP_HIDDEN_LAYERS,
    output_classes: int = MLP_OUTPUT_CLASSES,
) -> int:
    """Calculate the exact theoretical number of trainable parameters in the MLP architecture.

    Returns:
        Total parameter count (weights + biases across all layers).
    """
    w1 = input_dim * hidden_layers[0]
    b1 = hidden_layers[0]
    w2 = hidden_layers[0] * hidden_layers[1]
    b2 = hidden_layers[1]
    w3 = hidden_layers[1] * output_classes
    b3 = output_classes
    return w1 + b1 + w2 + b2 + w3 + b3


def get_fitted_mlp_parameter_count(pipeline: Pipeline) -> int:
    """Inspect a fitted Pipeline and count its actual learned weights and intercepts.

    Args:
        pipeline: Fitted pipeline containing an MLPClassifier at step 'classifier'.

    Returns:
        Actual total number of scalar parameters in the fitted model.
    """
    mlp: MLPClassifier = pipeline.named_steps["classifier"]
    total = 0
    for coef in mlp.coefs_:
        total += int(coef.size)
    for intercept in mlp.intercepts_:
        total += int(intercept.size)
    return total


def get_mlp_architecture_metadata() -> dict[str, Any]:
    """Return an auditable dictionary of MLP architectural constants and complexity metrics."""
    return {
        "architecture": "Compact 2-Layer MLP",
        "input_dim": MLP_INPUT_DIM,
        "hidden_layers": list(MLP_HIDDEN_LAYERS),
        "output_classes": MLP_OUTPUT_CLASSES,
        "activation": MLP_ACTIVATION,
        "solver": MLP_SOLVER,
        "l2_alpha": MLP_ALPHA,
        "learning_rate_init": MLP_LEARNING_RATE_INIT,
        "early_stopping": MLP_EARLY_STOPPING,
        "theoretical_parameter_count": count_mlp_parameters(),
        "estimated_weights_bytes_float32": count_mlp_parameters() * 4,
        "estimated_weights_bytes_float64": count_mlp_parameters() * 8,
    }
