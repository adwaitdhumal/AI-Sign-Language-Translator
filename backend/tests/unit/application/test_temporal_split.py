"""Unit tests for TemporalSplitService and signer-aware partitioning."""

from __future__ import annotations

import inspect
import pytest

from asl_translator.application.services.temporal_split import TemporalSplitService
from asl_translator.domain.temporal.errors import (
    SignerPartitionOverlapError,
    SignerSequestrationError,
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
