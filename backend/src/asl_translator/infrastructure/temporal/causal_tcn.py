"""PyTorch implementation of the 1D Causal Temporal Convolutional Network (TCN).

Conforms strictly to Section 7.2 of docs/STAGE_04_M4_TEMPORAL_MODEL_EXPERIMENT_PLAN.md:
- Input: Sequence tensor [B, D_in, W] (D_in in {111, 63}, W=12).
- 3 residual blocks with causal dilated 1D convolutions:
    Block 1: Channels 64, Kernel 3, Dilation 1 (receptive field 3 frames).
    Block 2: Channels 64, Kernel 3, Dilation 2 (receptive field 7 frames).
    Block 3: Channels 64, Kernel 3, Dilation 4 (receptive field 15 frames > W).
- Head: Global average pooling over time -> Linear(64, num_classes=24).
- Causal padding guarantees zero future-frame leakage.
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1dBlock(nn.Module):
    """Single causal 1D convolution with left-padding to prevent future leakage."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = (kernel_size - 1) * dilation

        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Causal left padding: pad (left, right)
        x_padded = F.pad(x, (self.padding, 0))
        out = self.conv(x_padded)
        out = self.bn(out)
        out = self.relu(out)
        out = self.dropout(out)
        return cast(torch.Tensor, out)


class TemporalResidualBlock(nn.Module):
    """Residual block comprising two causal conv layers with residual projection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1dBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            dropout=dropout,
        )
        self.conv2 = CausalConv1dBlock(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            dropout=dropout,
        )

        self.residual_proj: nn.Module
        if in_channels != out_channels:
            self.residual_proj = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_proj = nn.Identity()

        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.residual_proj(x)
        out = self.conv1(x)
        out = self.conv2(out)
        return cast(torch.Tensor, self.relu(res + out))


class CausalTCN(nn.Module):
    """3-layer Causal Temporal Convolutional Network for ASL temporal windows."""

    def __init__(
        self,
        input_dim: int = 111,
        num_classes: int = 24,
        hidden_channels: int = 64,
        num_channels: int | None = None,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_channels is not None:
            hidden_channels = num_channels
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_channels = hidden_channels
        self.dilations = dilations

        blocks: list[nn.Module] = []
        in_ch = input_dim
        for d in dilations:
            blocks.append(
                TemporalResidualBlock(
                    in_channels=in_ch,
                    out_channels=hidden_channels,
                    kernel_size=kernel_size,
                    dilation=d,
                    dropout=dropout,
                )
            )
            in_ch = hidden_channels

        self.network = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Accepts:
            x: Tensor of shape [B, D_in, W] or [B, W, D_in] (auto-transposed).
        Returns:
            Logits of shape [B, num_classes].
        """
        # If [B, W, D_in] where last dim == input_dim, transpose to [B, D_in, W]
        if x.dim() == 3 and x.size(-1) == self.input_dim and x.size(1) != self.input_dim:
            x = x.transpose(1, 2)

        if x.size(1) != self.input_dim:
            raise ValueError(f"Expected input channel dimension {self.input_dim}, got {x.size(1)}.")

        feat_maps = self.network(x)  # [B, hidden_channels, W]
        pooled = feat_maps.mean(dim=2)  # Global average pooling -> [B, hidden_channels]
        logits = self.head(pooled)  # [B, num_classes]
        return cast(torch.Tensor, logits)
