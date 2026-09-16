"""Port for transforming a validated TemporalWindow into a model-ready TemporalModelInput.

Defines the application-level interface for deterministic temporal representation extraction.
Decoupled from ML frameworks and runtime implementations.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from asl_translator.domain.temporal.models import TemporalModelInput, TemporalWindow


@runtime_checkable
class TemporalRepresentationPort(Protocol):
    """Transforms a validated TemporalWindow into a model-ready TemporalModelInput."""

    def transform(self, window: TemporalWindow) -> TemporalModelInput:
        """Extract a dense, model-ready tensor from a validated temporal window.

        Args:
            window: Validated TemporalWindow instance.

        Returns:
            Validated TemporalModelInput of uniform shape [W, D].

        Raises:
            UnresolvedMissingHandError: If any frame in the window lacks required features.
            IncompatibleRepresentationError: If schema or dimensions do not match.
            SignerSequestrationError: If window belongs to a sealed signer.
            TemporalValidationError: If window structure violates invariants.
        """
        ...
