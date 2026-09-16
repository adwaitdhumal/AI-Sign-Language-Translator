"""PyTorch implementation of the Lightweight Temporal MLP baseline.

Conforms strictly to Section 7.1 of docs/STAGE_04_M4_TEMPORAL_MODEL_EXPERIMENT_PLAN.md:
- Input: Flattened tensor [B, W * D] (1332-D for V4 [12, 111]; 756-D for Raw [12, 63]).
- Layers: Linear(D_in, 256) -> BatchNorm1d -> ReLU -> Dropout(0.3)
          -> Linear(256, 128) -> ReLU -> Dropout(0.2)
          -> Linear(128, 24).
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn


class TemporalMLP(nn.Module):
    """Lightweight 2-layer MLP for temporal window classification."""

    def __init__(
        self,
        input_dim: int = 1332,
        num_classes: int = 24,
        dropout_1: float = 0.3,
        dropout_2: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Accepts:
            x: Tensor of shape [B, input_dim], or [B, W, D] which will be flattened to [B, W * D].
        Returns:
            Logits of shape [B, num_classes].
        """
        if x.dim() > 2:
            x = x.reshape(x.size(0), -1)
        if x.size(1) != self.input_dim:
            raise ValueError(f"Expected input dimension {self.input_dim}, got {x.size(1)}.")
        return cast(torch.Tensor, self.net(x))
