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
    TemporalValidationError,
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

    def split_train_sequences_by_session(
        self,
        sequences: Sequence[TemporalSequenceMetadata],
        val_session_id: str,
        target_signer: str = "C-S009",
    ) -> tuple[list[TemporalSequenceMetadata], list[TemporalSequenceMetadata]]:
        """Delegate to split_train_sequences_by_session."""
        return split_train_sequences_by_session(
            sequences=sequences,
            val_session_id=val_session_id,
            target_signer=target_signer,
        )

    def partition_sequences_with_session_val(
        self,
        sequences: Sequence[TemporalSequenceMetadata],
        split_def: SignerSplitDefinition,
        val_session_id: str,
        target_train_signer: str = "C-S009",
    ) -> dict[SignerPartition, list[TemporalSequenceMetadata]]:
        """Partition sequences using a signer split where validation is carved from target_train_signer by session.

        Guarantees:
        1. Base signer split is respected (test signers like C-S010 remain strictly in TEST).
        2. Sealed signers (e.g. Signer D) are unconditionally rejected.
        3. Train partition is partitioned into Train and Validation by session_id.
        4. Signer disjointness and session disjointness are verified.
        """
        partitioned = self.split_sequences(sequences, split_def)

        train_seqs = partitioned[SignerPartition.TRAIN]
        if not train_seqs:
            raise TemporalValidationError(
                f"No sequences found in TRAIN partition for signer '{target_train_signer}'."
            )

        new_train, new_val = split_train_sequences_by_session(
            sequences=train_seqs,
            val_session_id=val_session_id,
            target_signer=target_train_signer,
        )

        partitioned[SignerPartition.TRAIN] = new_train
        partitioned[SignerPartition.VALIDATION] = new_val

        # Verify disjointness
        train_sessions = {s.session_id for s in new_train}
        val_sessions = {s.session_id for s in new_val}
        if train_sessions & val_sessions:
            raise SignerPartitionOverlapError("Train and Validation share sessions after split")

        return partitioned


def split_train_sequences_by_session(
    sequences: Sequence[TemporalSequenceMetadata],
    val_session_id: str,
    target_signer: str = "C-S009",
) -> tuple[list[TemporalSequenceMetadata], list[TemporalSequenceMetadata]]:
    """Partition training sequences for a specific signer into train and validation by session.

    Guarantees:
    1. Only sequences belonging to `target_signer` are partitioned.
    2. Sealed signers (e.g. Signer D) or other signers raise appropriate errors.
    3. The validation session must exist in the provided sequences; nonexistent session raises KeyError.
    4. Train and validation sessions are strictly disjoint.
    5. The resulting train partition cannot be empty (requires at least one train session).

    Returns:
        tuple[train_sequences, val_sequences]
    """
    if not val_session_id or not val_session_id.strip():
        raise ValueError("val_session_id cannot be empty")

    split_def = SignerSplitDefinition()
    for seq in sequences:
        if split_def.is_signer_sealed(seq.signer_id):
            raise SignerSequestrationError(
                f"Signer '{seq.signer_id}' is strictly sealed. Accessing or splitting sequences "
                f"for sealed signers is prohibited (sequence: {seq.sequence_id})."
            )
        if seq.signer_id != target_signer:
            raise TemporalValidationError(
                f"split_train_sequences_by_session expected signer '{target_signer}', "
                f"got '{seq.signer_id}' for sequence '{seq.sequence_id}'."
            )

    available_sessions = {seq.session_id for seq in sequences}
    if val_session_id not in available_sessions:
        raise KeyError(
            f"Validation session '{val_session_id}' not found among eligible sequences "
            f"for signer '{target_signer}'. Available sessions: {sorted(available_sessions)}"
        )

    train_seqs: list[TemporalSequenceMetadata] = []
    val_seqs: list[TemporalSequenceMetadata] = []

    for seq in sequences:
        if seq.session_id == val_session_id:
            val_seqs.append(seq)
        else:
            train_seqs.append(seq)

    if not train_seqs:
        raise TemporalValidationError(
            f"No training sequences remain for '{target_signer}' after reserving "
            f"session '{val_session_id}' for validation. At least one separate training session is required."
        )

    train_sessions = {s.session_id for s in train_seqs}
    val_sessions = {s.session_id for s in val_seqs}
    if train_sessions & val_sessions:
        raise SignerPartitionOverlapError(
            f"Train and validation share session(s): {train_sessions & val_sessions}"
        )

    return train_seqs, val_seqs
