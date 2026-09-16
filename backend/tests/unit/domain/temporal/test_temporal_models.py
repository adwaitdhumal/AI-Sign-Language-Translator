"""Unit tests for Stage 4 temporal domain models and immutability."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from asl_translator.domain.temporal.models import (
    SignerPartition,
    SignerSplitDefinition,
    TemporalFrameInput,
    TemporalFrameState,
    TemporalSegment,
    TemporalSegmentType,
    TemporalSequence,
    TemporalSequenceMetadata,
)
from asl_translator.domain.vision.models import Handedness


def test_temporal_segment_construction_and_immutability() -> None:
    """TemporalSegment must be frozen and compute frame_count and duration_ms correctly."""
    seg = TemporalSegment(
        segment_type=TemporalSegmentType.STEADY_STATE,
        label="A",
        start_frame=10,
        end_frame=25,
        start_timestamp_ns=1_000_000_000,
        end_timestamp_ns=1_500_000_000,
        confidence=0.95,
        source="TEST",
    )

    assert seg.segment_type == TemporalSegmentType.STEADY_STATE
    assert seg.label == "A"
    assert seg.frame_count == 16  # 25 - 10 + 1
    assert pytest.approx(seg.duration_ms, 0.01) == 500.0  # 500 million ns = 500 ms

    with pytest.raises(FrozenInstanceError):
        seg.label = "B"  # type: ignore[misc]


def test_temporal_frame_input_defaults_and_immutability() -> None:
    """TemporalFrameInput must default non-detected state cleanly and enforce immutability."""
    frame = TemporalFrameInput(
        frame_index=0,
        timestamp_ns=100_000,
        delta_time_ms=0.0,
        is_hand_detected=False,
        landmark_confidence=0.0,
    )

    assert frame.frame_index == 0
    assert frame.hand is None
    assert frame.handedness == Handedness.UNKNOWN
    assert frame.feature_vector is None
    assert frame.feature_schema_version is None
    assert frame.frame_state == TemporalFrameState.VALID

    with pytest.raises(FrozenInstanceError):
        frame.frame_index = 1  # type: ignore[misc]


def test_temporal_sequence_metadata_and_sequence_properties() -> None:
    """TemporalSequence must report frame_count and is_empty correctly."""
    meta = TemporalSequenceMetadata(
        signer_id="SignerX",
        session_id="SessionY",
        sequence_id="Seq01",
        total_frames=2,
        fps=30.0,
        start_timestamp_ns=1000,
        end_timestamp_ns=2000,
        extra_metadata=(("camera", "rgb"),),
    )

    f1 = TemporalFrameInput(
        frame_index=0,
        timestamp_ns=1000,
        delta_time_ms=0.0,
        is_hand_detected=True,
        landmark_confidence=0.9,
        handedness=Handedness.RIGHT,
    )
    f2 = TemporalFrameInput(
        frame_index=1,
        timestamp_ns=2000,
        delta_time_ms=1.0,
        is_hand_detected=True,
        landmark_confidence=0.9,
        handedness=Handedness.RIGHT,
    )

    seq = TemporalSequence(metadata=meta, frames=(f1, f2))
    assert seq.frame_count == 2
    assert not seq.is_empty
    assert seq.metadata.signer_id == "SignerX"

    empty_seq = TemporalSequence(metadata=meta, frames=())
    assert empty_seq.is_empty
    assert empty_seq.frame_count == 0


def test_signer_split_definition_helpers() -> None:
    """SignerSplitDefinition must partition signers and track sealed signers."""
    split_def = SignerSplitDefinition(
        train_signers=frozenset({"A", "C", "E"}),
        val_signers=frozenset({"B"}),
        test_signers=frozenset({"D"}),
        sealed_signers=frozenset({"D"}),
    )

    assert split_def.is_signer_sealed("D")
    assert not split_def.is_signer_sealed("A")
    assert not split_def.is_signer_sealed("B")

    assert split_def.get_partition_for_signer("A") == SignerPartition.TRAIN
    assert split_def.get_partition_for_signer("B") == SignerPartition.VALIDATION
    assert split_def.get_partition_for_signer("D") == SignerPartition.TEST
    assert split_def.get_partition_for_signer("Unknown") is None
