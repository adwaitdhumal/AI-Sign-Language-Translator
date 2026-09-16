"""Application ports for temporal dataset ingestion and partitioning.

Decouples domain business logic from specific local filesystem formats,
vendor datasets, or storage backends.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence

from asl_translator.domain.temporal.models import (
    SignerPartition,
    SignerSplitDefinition,
    TemporalSequence,
    TemporalSequenceMetadata,
)


class TemporalDatasetReaderPort(ABC):
    """Port for reading contiguous temporal sequences and metadata."""

    @abstractmethod
    def list_sequences(self) -> Sequence[TemporalSequenceMetadata]:
        """Enumerate metadata for all available temporal sequences in the dataset."""
        ...

    @abstractmethod
    def read_sequence(self, sequence_id: str) -> TemporalSequence:
        """Read and validate a complete contiguous temporal sequence by ID.

        Raises:
            KeyError: If sequence_id does not exist.
            TemporalValidationError: If the sequence violates domain invariants.
        """
        ...

    @abstractmethod
    def iter_sequences(self) -> Iterator[TemporalSequence]:
        """Stream or iterate through all validated sequences."""
        ...


class TemporalSplitterPort(ABC):
    """Port for partitioning sequences into signer-disjoint splits."""

    @abstractmethod
    def split_sequences(
        self,
        sequences: Sequence[TemporalSequenceMetadata],
        split_def: SignerSplitDefinition,
    ) -> dict[SignerPartition, list[TemporalSequenceMetadata]]:
        """Partition sequence metadata into Train, Validation, and Test partitions.

        Args:
            sequences: Sequence metadata to partition.
            split_def: Disjoint signer split definition.

        Raises:
            SignerPartitionOverlapError: If partitions share signers.
            SignerSequestrationError: If sealed signers are accessed in any partition.
        """
        ...
