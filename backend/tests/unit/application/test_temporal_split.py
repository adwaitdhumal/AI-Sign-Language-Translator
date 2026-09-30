"""Unit tests for TemporalSplitService and signer-aware partitioning."""

from __future__ import annotations

import inspect
import pytest

from asl_translator.application.services.temporal_split import (
    TemporalSplitService,
    split_train_sequences_by_session,
)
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


def _make_seq(signer: str, seq_id: str) -> TemporalSequenceMetadata:
    return TemporalSequenceMetadata(
        signer_id=signer,
        session_id=f"Session_{signer}",
        sequence_id=seq_id,
        total_frames=50,
        fps=30.0,
    )


def test_temporal_split_service_partitions_disjoint_signers() -> None:
    """Sequences must partition strictly by signer with zero sequence fragmentation."""
    split_def = SignerSplitDefinition(
        train_signers=frozenset({"Signer1", "Signer2"}),
        val_signers=frozenset({"Signer3"}),
        test_signers=frozenset({"Signer4"}),
        sealed_signers=frozenset({"Signer4"}),
    )

    sequences = [
        _make_seq("Signer1", "seq1_a"),
        _make_seq("Signer1", "seq1_b"),
        _make_seq("Signer2", "seq2_a"),
        _make_seq("Signer3", "seq3_a"),
    ]

    service = TemporalSplitService()
    splits = service.split_sequences(sequences, split_def)

    assert len(splits[SignerPartition.TRAIN]) == 3
    assert len(splits[SignerPartition.VALIDATION]) == 1
    assert len(splits[SignerPartition.TEST]) == 0

    train_seq_ids = {s.sequence_id for s in splits[SignerPartition.TRAIN]}
    assert train_seq_ids == {"seq1_a", "seq1_b", "seq2_a"}

    val_seq_ids = {s.sequence_id for s in splits[SignerPartition.VALIDATION]}
    assert val_seq_ids == {"seq3_a"}


def test_temporal_split_service_blocks_sealed_signer_access() -> None:
    """Attempting to access or partition sequences for sealed signers must unconditionally fail."""
    # 1. Sealed signer sequence in test partition -> rejected
    split_def_test = SignerSplitDefinition(
        train_signers=frozenset({"Signer1"}),
        val_signers=frozenset({"Signer2"}),
        test_signers=frozenset({"SealedSigner"}),
        sealed_signers=frozenset({"SealedSigner"}),
    )

    sequences_test = [
        _make_seq("Signer1", "seq1"),
        _make_seq("SealedSigner", "seq_sealed"),
    ]
    service = TemporalSplitService()
    with pytest.raises(SignerSequestrationError, match="strictly sealed|belongs to sealed signer"):
        service.split_sequences(sequences_test, split_def_test)

    # 2. Sealed signer in train partition -> rejected
    split_def_train = SignerSplitDefinition(
        train_signers=frozenset({"SealedSigner"}),
        val_signers=frozenset({"Signer2"}),
        test_signers=frozenset({"Signer3"}),
        sealed_signers=frozenset({"SealedSigner"}),
    )
    with pytest.raises(
        SignerSequestrationError, match="cannot be allocated to the Train partition"
    ):
        service.split_sequences([_make_seq("Signer2", "seq2")], split_def_train)

    # 3. Sealed signer in validation partition -> rejected
    split_def_val = SignerSplitDefinition(
        train_signers=frozenset({"Signer1"}),
        val_signers=frozenset({"SealedSigner"}),
        test_signers=frozenset({"Signer3"}),
        sealed_signers=frozenset({"SealedSigner"}),
    )
    with pytest.raises(
        SignerSequestrationError, match="cannot be allocated to the Validation partition"
    ):
        service.split_sequences([_make_seq("Signer1", "seq1")], split_def_val)


def test_temporal_split_service_no_bypass_parameter() -> None:
    """Ensure split_sequences API has no bypass parameter (like include_sealed_test)."""
    service = TemporalSplitService()
    sig = inspect.signature(service.split_sequences)
    assert "include_sealed_test" not in sig.parameters
    assert list(sig.parameters.keys()) == ["sequences", "split_def"]


def test_temporal_split_service_rejects_overlapping_partitions() -> None:
    """Overlapping signer partitions must be rejected at domain boundary."""
    split_def = SignerSplitDefinition(
        train_signers=frozenset({"Signer1", "Signer2"}),
        val_signers=frozenset({"Signer2", "Signer3"}),
        test_signers=frozenset({"Signer4"}),
    )

    sequences = [_make_seq("Signer1", "seq1")]
    service = TemporalSplitService()

    with pytest.raises(SignerPartitionOverlapError):
        service.split_sequences(sequences, split_def)


def _make_seq_with_session(signer: str, session: str, seq_id: str) -> TemporalSequenceMetadata:
    return TemporalSequenceMetadata(
        signer_id=signer,
        session_id=session,
        sequence_id=seq_id,
        total_frames=50,
        fps=30.0,
    )


def test_split_train_sequences_by_session_success() -> None:
    """C-S009 sequences are correctly partitioned into train and validation by session."""
    sequences = [
        _make_seq_with_session("C-S009", "SES01", "clip1"),
        _make_seq_with_session("C-S009", "SES01", "clip2"),
        _make_seq_with_session("C-S009", "SES02", "clip3"),
        _make_seq_with_session("C-S009", "SES03", "clip4"),
    ]

    train_seqs, val_seqs = split_train_sequences_by_session(
        sequences=sequences,
        val_session_id="SES03",
        target_signer="C-S009",
    )

    assert len(train_seqs) == 3
    assert len(val_seqs) == 1
    assert {s.sequence_id for s in train_seqs} == {"clip1", "clip2", "clip3"}
    assert {s.sequence_id for s in val_seqs} == {"clip4"}

    # Verify session disjointness
    train_sessions = {s.session_id for s in train_seqs}
    val_sessions = {s.session_id for s in val_seqs}
    assert train_sessions == {"SES01", "SES02"}
    assert val_sessions == {"SES03"}
    assert not (train_sessions & val_sessions)


def test_split_train_sequences_by_session_missing_val_session() -> None:
    """Non-existent validation session must raise KeyError."""
    sequences = [
        _make_seq_with_session("C-S009", "SES01", "clip1"),
        _make_seq_with_session("C-S009", "SES02", "clip2"),
    ]
    with pytest.raises(KeyError, match="Validation session 'SES99' not found"):
        split_train_sequences_by_session(
            sequences=sequences,
            val_session_id="SES99",
            target_signer="C-S009",
        )


def test_split_train_sequences_by_session_empty_train_raises() -> None:
    """Carving all sequences into validation leaves empty train, raising TemporalValidationError."""
    sequences = [
        _make_seq_with_session("C-S009", "SES03", "clip1"),
        _make_seq_with_session("C-S009", "SES03", "clip2"),
    ]
    with pytest.raises(TemporalValidationError, match="No training sequences remain"):
        split_train_sequences_by_session(
            sequences=sequences,
            val_session_id="SES03",
            target_signer="C-S009",
        )


def test_split_train_sequences_by_session_rejects_foreign_signer() -> None:
    """Passing non-target signers (e.g. C-S010) must be rejected."""
    sequences = [
        _make_seq_with_session("C-S009", "SES01", "clip1"),
        _make_seq_with_session("C-S010", "SES01", "clip2"),
    ]
    with pytest.raises(TemporalValidationError, match="expected signer 'C-S009'"):
        split_train_sequences_by_session(
            sequences=sequences,
            val_session_id="SES01",
            target_signer="C-S009",
        )


def test_split_train_sequences_by_session_rejects_sealed_signer_d() -> None:
    """Sequestered Signer D must raise SignerSequestrationError."""
    sequences = [
        _make_seq_with_session("C-S009", "SES01", "clip1"),
        _make_seq_with_session("D", "SES01", "clip_sealed"),
    ]
    with pytest.raises(SignerSequestrationError, match="strictly sealed"):
        split_train_sequences_by_session(
            sequences=sequences,
            val_session_id="SES01",
            target_signer="C-S009",
        )


def test_partition_sequences_with_session_val_integration() -> None:
    """Full integration partition with C-S009 train/val and C-S010 test."""
    split_def = SignerSplitDefinition(
        train_signers=frozenset({"C-S009"}),
        val_signers=frozenset(),
        test_signers=frozenset({"C-S010"}),
        sealed_signers=frozenset({"D"}),
    )

    sequences = [
        _make_seq_with_session("C-S009", "SES01", "clip1"),
        _make_seq_with_session("C-S009", "SES02", "clip2"),
        _make_seq_with_session("C-S009", "SES03", "clip3"),
        _make_seq_with_session("C-S010", "SES01", "test_clip1"),
    ]

    service = TemporalSplitService()
    partitioned = service.partition_sequences_with_session_val(
        sequences=sequences,
        split_def=split_def,
        val_session_id="SES03",
        target_train_signer="C-S009",
    )

    assert len(partitioned[SignerPartition.TRAIN]) == 2
    assert len(partitioned[SignerPartition.VALIDATION]) == 1
    assert len(partitioned[SignerPartition.TEST]) == 1

    assert {s.sequence_id for s in partitioned[SignerPartition.TRAIN]} == {"clip1", "clip2"}
    assert {s.sequence_id for s in partitioned[SignerPartition.VALIDATION]} == {"clip3"}
    assert {s.sequence_id for s in partitioned[SignerPartition.TEST]} == {"test_clip1"}

