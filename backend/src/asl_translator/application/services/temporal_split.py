"""Service for signer-aware partitioning of temporal sequences.

Enforces strict signer isolation and seals designated test signers (Signer D)
from accidental ingestion or inspection.
"""

from __future__ import annotations

from collections.abc import Sequence

from asl_translator.application.ports.temporal_dataset import TemporalSplitterPort
from asl_translator.domain.temporal.errors import (
    SignerPartitionOverlapError,
    SignerSequestrationError,
)
from asl_translator.domain.temporal.models import (
    SignerPartition,
    SignerSplitDefinition,
    TemporalSequenceMetadata,
)
from asl_translator.domain.temporal.validation import validate_signer_split


class TemporalSplitService(TemporalSplitterPort):
    """Concrete implementation of signer-disjoint sequence partitioning."""

    def split_sequences(
        self,
        sequences: Sequence[TemporalSequenceMetadata],
        split_def: SignerSplitDefinition,
    ) -> dict[SignerPartition, list[TemporalSequenceMetadata]]:
        """Partition sequence metadata by signer into disjoint subsets.

        Guarantees:
        1. Train, Validation, and Test partitions contain mutually exclusive signers.
        2. Every sequence belongs exclusively to the partition assigned to its signer.
        3. No individual sequence or clip is fragmented across partitions.
        4. Sealed signers (e.g. Signer D) are unconditionally rejected from all partitions.

        Raises:
            SignerPartitionOverlapError: If partitions share signers.
            SignerSequestrationError: If sealed signers are accessed in any partition.
        """
        # 1. Deterministic domain validation of split definition and sequence mappings
        validate_signer_split(split_def, sequences=sequences)

        partitioned: dict[SignerPartition, list[TemporalSequenceMetadata]] = {
            SignerPartition.TRAIN: [],
            SignerPartition.VALIDATION: [],
            SignerPartition.TEST: [],
        }

        for seq in sequences:
            signer = seq.signer_id

            if split_def.is_signer_sealed(signer):
                raise SignerSequestrationError(
                    f"Signer '{signer}' is strictly sealed. Accessing or splitting sequences "
                    f"for sealed signers is prohibited in M1 (sequence: {seq.sequence_id})."
                )

            if signer in split_def.train_signers:
                if split_def.is_signer_sealed(signer):
                    raise SignerSequestrationError(
                        f"Sealed signer '{signer}' cannot be included in Train partition"
                    )
                partitioned[SignerPartition.TRAIN].append(seq)

            elif signer in split_def.val_signers:
                if split_def.is_signer_sealed(signer):
                    raise SignerSequestrationError(
                        f"Sealed signer '{signer}' cannot be included in Validation partition"
                    )
                partitioned[SignerPartition.VALIDATION].append(seq)

            elif signer in split_def.test_signers:
                if split_def.is_signer_sealed(signer):
                    raise SignerSequestrationError(
                        f"Signer '{signer}' is strictly sealed. Accessing or splitting test "
                        f"sequences for sealed signers is prohibited in M1 "
                        f"(sequence: {seq.sequence_id})."
                    )
                partitioned[SignerPartition.TEST].append(seq)

        # 2. Verify post-split signer disjointness
        train_signers = {s.signer_id for s in partitioned[SignerPartition.TRAIN]}
        val_signers = {s.signer_id for s in partitioned[SignerPartition.VALIDATION]}
        test_signers = {s.signer_id for s in partitioned[SignerPartition.TEST]}

        if train_signers & val_signers:
            raise SignerPartitionOverlapError("Train and Validation share signers after split")
        if train_signers & test_signers:
            raise SignerPartitionOverlapError("Train and Test share signers after split")
        if val_signers & test_signers:
            raise SignerPartitionOverlapError("Validation and Test share signers after split")

        return partitioned
