"""Application port for temporal sequence windowing.

Defines the interface for transforming validated continuous temporal sequences
into model-ready fixed-size temporal windows.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from asl_translator.domain.temporal.models import (
    TemporalSequence,
    TemporalWindow,
    TemporalWindowConfig,
)


class TemporalWindowingPort(ABC):
    """Port for slicing validated temporal sequences into model-ready windows."""

    @abstractmethod
    def window_sequence(
        self,
        sequence: TemporalSequence,
        config: TemporalWindowConfig | None = None,
    ) -> list[TemporalWindow]:
        """Convert a validated continuous temporal sequence into fixed-size windows.

        Args:
            sequence: Validated continuous sequence.
            config: Optional windowing configuration override.

        Returns:
            List of validated TemporalWindow instances.

        Raises:
            SignerSequestrationError: If sequence belongs to a sealed signer.
            TemporalValidationError: If sequence or window invariants fail.
        """
        ...

    @abstractmethod
    def window_dataset(
        self,
        sequences: Sequence[TemporalSequence],
        config: TemporalWindowConfig | None = None,
    ) -> list[TemporalWindow]:
        """Convert multiple sequences into windows, guaranteeing zero cross-sequence leakage.

        Args:
            sequences: Collection of validated continuous sequences.
            config: Optional windowing configuration override.

        Returns:
            Flat list of validated TemporalWindow instances in deterministic sequence order.

        Raises:
            SignerSequestrationError: If any sequence belongs to a sealed signer.
            TemporalValidationError: If any sequence violates invariants.
        """
        ...
