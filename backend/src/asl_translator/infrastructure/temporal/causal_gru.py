"""PyTorch implementation of the Causal Gated Recurrent Unit (GRU).

Conforms strictly to Section 7.3 of docs/STAGE_04_M4_TEMPORAL_MODEL_EXPERIMENT_PLAN.md:
- Input: Sequence tensor [B, W, D_in] (D_in in {111, 63}, W=12).
- Dropout: Input dropout 0.2.
- GRU: 1-layer unidirectional GRU with hidden dimension H=64.
- Head: Final step hidden state h_W -> Linear(64, num_classes=24).
- Unidirectional formulation guarantees causal processing.
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn


class CausalGRU(nn.Module):
    """1-layer Unidirectional GRU for causal temporal window classification."""

    def __init__(
        self,
        input_dim: int = 111,
        num_classes: int = 24,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim

        self.input_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Accepts:
            x: Tensor of shape [B, W, D_in]. If [B, D_in, W], auto-transposed to [B, W, D_in].
        Returns:
            Logits of shape [B, num_classes].
        """
        # If [B, D_in, W] where dim 1 == input_dim and dim 2 != input_dim, transpose
        if x.dim() == 3 and x.size(1) == self.input_dim and x.size(-1) != self.input_dim:
            x = x.transpose(1, 2)

        if x.size(-1) != self.input_dim:
            raise ValueError(f"Expected feature dimension {self.input_dim}, got {x.size(-1)}.")

        dropped = self.input_dropout(x)
        # out: [B, W, hidden_dim], h_n: [1, B, hidden_dim]
        _, h_n = self.gru(dropped)
        final_h = h_n[-1]  # [B, hidden_dim]
        logits = self.head(final_h)  # [B, num_classes]
        return cast(torch.Tensor, logits)
