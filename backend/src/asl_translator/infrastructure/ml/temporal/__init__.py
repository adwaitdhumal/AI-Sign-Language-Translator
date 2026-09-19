"""Stage 4 M8 Temporal Sequence Model Infrastructure.

Provides the three approved candidate model architectures for continuous ASL temporal
recognition (TemporalMLP, CausalTCN, CausalGRU) conforming to TemporalModelPort,
along with experiment manifest generation and reproducibility infrastructure.
"""

from __future__ import annotations

from asl_translator.infrastructure.ml.temporal.causal_gru import CausalGRU
from asl_translator.infrastructure.ml.temporal.causal_tcn import CausalTCN
from asl_translator.infrastructure.ml.temporal.manifest import (
    ExperimentManifest,
    ExperimentManifestGenerator,
)
from asl_translator.infrastructure.ml.temporal.temporal_mlp import TemporalMLP

SUPPORTED_WINDOW_SIZES: tuple[int, ...] = (8, 12, 16, 24)
PRE_REGISTERED_SEEDS: tuple[int, ...] = (42, 1337, 2026)
DEFAULT_FEATURE_DIM: int = 111
DEFAULT_CLASS_LABELS: tuple[str, ...] = (
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
)

__all__ = [
    "DEFAULT_CLASS_LABELS",
    "DEFAULT_FEATURE_DIM",
    "PRE_REGISTERED_SEEDS",
    "SUPPORTED_WINDOW_SIZES",
    "CausalGRU",
    "CausalTCN",
    "ExperimentManifest",
    "ExperimentManifestGenerator",
    "TemporalMLP",
]
