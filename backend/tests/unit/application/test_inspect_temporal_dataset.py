"""Unit tests for InspectTemporalDatasetService and feasibility reporting."""

from __future__ import annotations

from asl_translator.application.services.inspect_temporal_dataset import (
    InspectTemporalDatasetService,
)
from asl_translator.domain.temporal.models import (
    TemporalFrameInput,
    TemporalSegment,
    TemporalSegmentType,
    TemporalSequence,
    TemporalSequenceMetadata,
)
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark


def _make_dummy_hand() -> NormalizedHand:
    landmarks = tuple(NormalizedLandmark(0.0, 0.0, 0.0) for _ in range(21))
    return NormalizedHand(landmarks=landmarks, handedness=Handedness.RIGHT)


def test_inspect_empty_dataset() -> None:
    """Empty sequence list must return EMPTY_DATASET verdict cleanly."""
    service = InspectTemporalDatasetService()
    report = service.inspect_sequences([])
    assert report.total_sequences == 0
    assert report.total_frames == 0
    assert report.feasibility_verdict == "EMPTY_DATASET"


def test_inspect_dataset_without_transitions() -> None:
    """Dataset with only static single-letter clips must yield INSUFFICIENT_NO_TRANSITIONS."""
    dummy_hand = _make_dummy_hand()
    frames = tuple(
        TemporalFrameInput(
            frame_index=i,
            timestamp_ns=1000 + i * 33_333_333,
            delta_time_ms=33.33 if i > 0 else 0.0,
            is_hand_detected=True,
            landmark_confidence=0.95,
            hand=dummy_hand,
            handedness=Handedness.RIGHT,
            feature_vector=tuple(0.1 for _ in range(111)),
            feature_schema_version="4.0.0",
        )
        for i in range(30)
    )
    # Clip 1: Only sign 'A'
    seq1 = TemporalSequence(
        metadata=TemporalSequenceMetadata(
            "SignerA",
            "S1",
            "seq_A",
            30,
            fps=30.0,
            start_timestamp_ns=1000,
            end_timestamp_ns=1000 + 29 * 33_333_333,
        ),
        frames=frames,
        segments=(
            TemporalSegment(
                segment_type=TemporalSegmentType.STEADY_STATE,
                label="A",
                start_frame=0,
                end_frame=29,
                start_timestamp_ns=1000,
                end_timestamp_ns=1000 + 29 * 33_333_333,
            ),
        ),
    )

    service = InspectTemporalDatasetService()
    report = service.inspect_sequences([seq1])

    assert report.total_sequences == 1
    assert report.total_frames == 30
    assert report.has_inter_sign_transitions is False
    assert report.feasibility_verdict == "INSUFFICIENT_NO_TRANSITIONS"
    assert "No letter-to-letter transitions observed" in report.feasibility_notes[0] or any(
        "No letter-to-letter transitions" in note for note in report.feasibility_notes
    )


def test_inspect_dataset_with_transitions_and_multiple_signers() -> None:
    """Dataset with 3+ signers and inter-sign transitions must report FEASIBLE."""
    dummy_hand = _make_dummy_hand()

    def make_multi_sign_sequence(signer: str, seq_id: str) -> TemporalSequence:
        frames = tuple(
            TemporalFrameInput(
                frame_index=i,
                timestamp_ns=1000 + i * 33_333_333,
                delta_time_ms=33.33 if i > 0 else 0.0,
                is_hand_detected=True,
                landmark_confidence=0.95,
                hand=dummy_hand,
                handedness=Handedness.RIGHT,
                feature_vector=tuple(0.1 for _ in range(111)),
                feature_schema_version="4.0.0",
            )
            for i in range(60)
        )
        segments = (
            TemporalSegment(
                segment_type=TemporalSegmentType.STEADY_STATE,
                label="A",
                start_frame=0,
                end_frame=25,
                start_timestamp_ns=1000,
                end_timestamp_ns=1000 + 25 * 33_333_333,
            ),
            TemporalSegment(
                segment_type=TemporalSegmentType.TRANSITION,
                label=None,
                start_frame=26,
                end_frame=35,
                start_timestamp_ns=1000 + 26 * 33_333_333,
                end_timestamp_ns=1000 + 35 * 33_333_333,
            ),
            TemporalSegment(
                segment_type=TemporalSegmentType.STEADY_STATE,
                label="B",
                start_frame=36,
                end_frame=59,
                start_timestamp_ns=1000 + 36 * 33_333_333,
                end_timestamp_ns=1000 + 59 * 33_333_333,
            ),
        )
        return TemporalSequence(
            metadata=TemporalSequenceMetadata(
                signer,
                "Sess",
                seq_id,
                60,
                fps=30.0,
                start_timestamp_ns=1000,
                end_timestamp_ns=1000 + 59 * 33_333_333,
            ),
            frames=frames,
            segments=segments,
        )

    seqs = [
        make_multi_sign_sequence("Signer1", "seq_1"),
        make_multi_sign_sequence("Signer2", "seq_2"),
        make_multi_sign_sequence("Signer3", "seq_3"),
    ]

    service = InspectTemporalDatasetService()
    report = service.inspect_sequences(seqs)

    assert report.total_signers == 3
    assert report.total_sequences == 3
    assert report.total_frames == 180
    assert report.has_inter_sign_transitions is True
    assert ("A", "B") in report.transition_pairs
    assert report.feasibility_verdict == "FEASIBLE_FOR_TEMPORAL_MODELING"
