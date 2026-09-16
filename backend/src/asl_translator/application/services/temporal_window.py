"""Application service for orchestrating temporal window extraction.

Coordinates temporal window construction across continuous sequences,
strictly enforcing signer isolation and sequestration (blocking Signer D).
"""

from __future__ import annotations

from collections.abc import Sequence

from asl_translator.application.ports.temporal_window import TemporalWindowingPort
from asl_translator.domain.temporal.builder import TemporalWindowBuilder
from asl_translator.domain.temporal.errors import SignerSequestrationError
from asl_translator.domain.temporal.models import (
    TemporalSequence,
    TemporalWindow,
    TemporalWindowConfig,
)


class TemporalWindowingService(TemporalWindowingPort):
    """Application service providing deterministic temporal window construction."""

    def __init__(self, sealed_signers: frozenset[str] = frozenset({"D"})) -> None:
        self._sealed_signers = sealed_signers

    def window_sequence(
        self,
        sequence: TemporalSequence,
        config: TemporalWindowConfig | None = None,
    ) -> list[TemporalWindow]:
        """Convert a single validated temporal sequence into fixed-size windows.

        Raises:
            SignerSequestrationError: If sequence belongs to a sealed signer.
            TemporalValidationError: If domain validation fails.
        """
        signer = sequence.metadata.signer_id
        if signer in self._sealed_signers:
            raise SignerSequestrationError(
                f"Signer '{signer}' is strictly sealed. Windowing sequences for sealed signers "
                f"is prohibited in M2 (sequence: {sequence.metadata.sequence_id})."
            )

        builder = TemporalWindowBuilder(config=config)
        return builder.build_windows(sequence)

    def window_dataset(
        self,
        sequences: Sequence[TemporalSequence],
        config: TemporalWindowConfig | None = None,
    ) -> list[TemporalWindow]:
        """Convert multiple sequences into windows with strict per-sequence isolation.

        Guarantees:
        1. Windows are never constructed across sequence, session, or signer boundaries.
        2. Sequence order and window order are strictly deterministic.
        3. Sealed signers trigger an immediate SignerSequestrationError.

        Raises:
            SignerSequestrationError: If any sequence belongs to a sealed signer.
            TemporalValidationError: If domain validation fails.
        """
        builder = TemporalWindowBuilder(config=config)
        all_windows: list[TemporalWindow] = []

        for seq in sequences:
            signer = seq.metadata.signer_id
            if signer in self._sealed_signers:
                raise SignerSequestrationError(
                    f"Signer '{signer}' is strictly sealed. Windowing sequences for sealed signers "
                    f"is prohibited in M2 (sequence: {seq.metadata.sequence_id})."
                )
            seq_windows = builder.build_windows(seq)
            all_windows.extend(seq_windows)

        return all_windows
