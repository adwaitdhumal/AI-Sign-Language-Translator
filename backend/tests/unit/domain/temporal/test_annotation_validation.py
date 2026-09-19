"""Unit tests for Stage 4 M8-A annotation validation rules."""

import pytest

from asl_translator.domain.temporal.annotation_models import (
    UNASSIGNED_LABEL,
    UNVERIFIED_TARGET,
    AnnotationProvenance,
    FrameAccountedState,
    Tier1FrameRecord,
    Tier2SignEvent,
    Tier3Transition,
    Tier4SequenceAnnotation,
    TransitionType,
)
from asl_translator.domain.temporal.annotation_validation import (
    validate_provenance,
    validate_sign_event,
    validate_tier4_sequence_annotation,
    validate_transition,
)
from asl_translator.domain.temporal.errors import (
    AnnotationValidationError,
    FrameAccountingError,
    InvalidSegmentBoundaryError,
    InvalidTransitionError,
    OverlappingSegmentsError,
    RepeatedSignPulseMissingError,
)

SAMPLE_SHA256 = "b51f96a9fa7d43ddf16121718676ddcd958a65a60b23d556792f85e5a065dffa"
SAMPLE_COMMIT = "3c78d9ab433f02d43197489edf849f5cde7351aa"


def make_provenance(clip_id: str = "C-S001-SES03-CLIP001") -> AnnotationProvenance:
    return AnnotationProvenance(
        schema_version="1.1.0",
        created_at_utc="2026-09-19T12:00:00Z",
        primary_annotator_id="annotator_01",
        audit_pass_stage="PASS_1_PENDING",
        source_clip_id=clip_id,
        source_clip_sha256=SAMPLE_SHA256,
        git_commit_sha=SAMPLE_COMMIT,
    )


def test_sign_event_boundary_validation() -> None:
    # Valid event
    ev = Tier2SignEvent(
        sign_id="sign_0001",
        clip_id="C-S001-SES03-CLIP001",
        label="A",
        start_frame=10,
        end_frame=20,
        start_timestamp_ms=300.0,
        end_timestamp_ms=600.0,
        hold_duration_ms=300.0,
    )
    validate_sign_event(ev, total_frames=100)

    # Inverted frame indices
    with pytest.raises(InvalidSegmentBoundaryError):
        bad_ev = Tier2SignEvent(
            sign_id="sign_0001",
            clip_id="C-S001-SES03-CLIP001",
            label="A",
            start_frame=25,
            end_frame=20,
            start_timestamp_ms=300.0,
            end_timestamp_ms=600.0,
            hold_duration_ms=300.0,
        )
        validate_sign_event(bad_ev, total_frames=100)

    # Inverted timestamps
    with pytest.raises(InvalidSegmentBoundaryError):
        bad_ts = Tier2SignEvent(
            sign_id="sign_0001",
            clip_id="C-S001-SES03-CLIP001",
            label="A",
            start_frame=10,
            end_frame=20,
            start_timestamp_ms=700.0,
            end_timestamp_ms=600.0,
            hold_duration_ms=300.0,
        )
        validate_sign_event(bad_ts, total_frames=100)

    # Frame exceeding total_frames
    with pytest.raises(InvalidSegmentBoundaryError):
        validate_sign_event(ev, total_frames=15)


def test_transition_topology_validation() -> None:
    # Valid INTER_SIGN
    tr = Tier3Transition(
        transition_id="trans_0001",
        clip_id="C-S001-SES03-CLIP001",
        start_frame=21,
        end_frame=25,
        start_timestamp_ms=633.0,
        end_timestamp_ms=750.0,
        duration_ms=117.0,
        preceding_sign_id="sign_0001",
        succeeding_sign_id="sign_0002",
        transition_type=TransitionType.INTER_SIGN,
    )
    validate_transition(tr, total_frames=100)

    # INTER_SIGN missing preceding_sign_id
    with pytest.raises(InvalidTransitionError):
        bad_tr = Tier3Transition(
            transition_id="trans_0001",
            clip_id="C-S001-SES03-CLIP001",
            start_frame=21,
            end_frame=25,
            start_timestamp_ms=633.0,
            end_timestamp_ms=750.0,
            duration_ms=117.0,
            preceding_sign_id=None,
            succeeding_sign_id="sign_0002",
            transition_type=TransitionType.INTER_SIGN,
        )
        validate_transition(bad_tr)

    # ENTRY_FROM_REST missing succeeding_sign_id
    with pytest.raises(InvalidTransitionError):
        bad_entry = Tier3Transition(
            transition_id="trans_entry",
            clip_id="C-S001-SES03-CLIP001",
            start_frame=0,
            end_frame=9,
            start_timestamp_ms=0.0,
            end_timestamp_ms=300.0,
            duration_ms=300.0,
            preceding_sign_id=None,
            succeeding_sign_id=None,
            transition_type=TransitionType.ENTRY_FROM_REST,
        )
        validate_transition(bad_entry)


def test_provenance_validation() -> None:
    prov = make_provenance()
    validate_provenance(prov)

    # Bad SHA-256 format
    with pytest.raises(AnnotationValidationError):
        bad_sha = AnnotationProvenance(
            schema_version="1.1.0",
            created_at_utc="2026-09-19T12:00:00Z",
            primary_annotator_id="annotator_01",
            audit_pass_stage="PASS_1_PENDING",
            source_clip_id="C-S001-SES03-CLIP001",
            source_clip_sha256="not-a-valid-sha256",
            git_commit_sha=SAMPLE_COMMIT,
        )
        validate_provenance(bad_sha)


def test_repeated_sign_pulse_invariant_enforcement() -> None:
    clip_id = "C-S001-SES03-CLIP001"
    prov = make_provenance(clip_id)

    ev1 = Tier2SignEvent(
        sign_id="sign_0001",
        clip_id=clip_id,
        label="L",
        start_frame=10,
        end_frame=20,
        start_timestamp_ms=300.0,
        end_timestamp_ms=600.0,
        hold_duration_ms=300.0,
    )
    ev2 = Tier2SignEvent(
        sign_id="sign_0002",
        clip_id=clip_id,
        label="L",
        start_frame=26,
        end_frame=36,
        start_timestamp_ms=780.0,
        end_timestamp_ms=1080.0,
        hold_duration_ms=300.0,
    )

    # Case A: Same sign ('L' -> 'L') WITHOUT intervening pulse transition -> REJECT
    bad_seq = Tier4SequenceAnnotation(
        sequence_id=clip_id,
        clip_id=clip_id,
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=("sign_0001", "sign_0002"),
        ordered_sign_labels=("L", "L"),
        lexical_target="LL",
        total_frames=50,
        total_duration_ms=1500.0,
        nominal_fps=30.0,
        video_sha256=SAMPLE_SHA256,
        provenance=prov,
        sign_events=(ev1, ev2),
        transitions=(),
    )
    with pytest.raises(RepeatedSignPulseMissingError):
        validate_tier4_sequence_annotation(bad_seq)

    # Case B: Intervening transition is wrong type -> REJECT
    # (INTER_SIGN instead of REPEATED_SIGN_PULSE)
    wrong_type_tr = Tier3Transition(
        transition_id="trans_0001",
        clip_id=clip_id,
        start_frame=21,
        end_frame=25,
        start_timestamp_ms=630.0,
        end_timestamp_ms=750.0,
        duration_ms=120.0,
        preceding_sign_id="sign_0001",
        succeeding_sign_id="sign_0002",
        transition_type=TransitionType.INTER_SIGN,
    )
    bad_type_seq = Tier4SequenceAnnotation(
        sequence_id=clip_id,
        clip_id=clip_id,
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=("sign_0001", "sign_0002"),
        ordered_sign_labels=("L", "L"),
        lexical_target="LL",
        total_frames=50,
        total_duration_ms=1500.0,
        nominal_fps=30.0,
        video_sha256=SAMPLE_SHA256,
        provenance=prov,
        sign_events=(ev1, ev2),
        transitions=(wrong_type_tr,),
    )
    with pytest.raises(RepeatedSignPulseMissingError):
        validate_tier4_sequence_annotation(bad_type_seq)

    # Case C: Proper REPEATED_SIGN_PULSE transition -> ACCEPT
    valid_pulse = Tier3Transition(
        transition_id="trans_0001",
        clip_id=clip_id,
        start_frame=21,
        end_frame=25,
        start_timestamp_ms=630.0,
        end_timestamp_ms=750.0,
        duration_ms=120.0,
        preceding_sign_id="sign_0001",
        succeeding_sign_id="sign_0002",
        transition_type=TransitionType.REPEATED_SIGN_PULSE,
    )
    valid_seq = Tier4SequenceAnnotation(
        sequence_id=clip_id,
        clip_id=clip_id,
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=("sign_0001", "sign_0002"),
        ordered_sign_labels=("L", "L"),
        lexical_target="LL",
        total_frames=50,
        total_duration_ms=1500.0,
        nominal_fps=30.0,
        video_sha256=SAMPLE_SHA256,
        provenance=prov,
        sign_events=(ev1, ev2),
        transitions=(valid_pulse,),
    )
    validate_tier4_sequence_annotation(valid_seq)


def test_overlapping_intervals_rejected() -> None:
    clip_id = "C-S001-SES03-CLIP001"
    prov = make_provenance(clip_id)

    ev1 = Tier2SignEvent(
        sign_id="sign_0001",
        clip_id=clip_id,
        label="A",
        start_frame=10,
        end_frame=20,
        start_timestamp_ms=300.0,
        end_timestamp_ms=600.0,
        hold_duration_ms=300.0,
    )
    # Overlaps with ev1 at frame 20
    bad_ev2 = Tier2SignEvent(
        sign_id="sign_0002",
        clip_id=clip_id,
        label="B",
        start_frame=20,
        end_frame=30,
        start_timestamp_ms=600.0,
        end_timestamp_ms=900.0,
        hold_duration_ms=300.0,
    )

    seq = Tier4SequenceAnnotation(
        sequence_id=clip_id,
        clip_id=clip_id,
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=("sign_0001", "sign_0002"),
        ordered_sign_labels=("A", "B"),
        lexical_target="AB",
        total_frames=50,
        total_duration_ms=1500.0,
        nominal_fps=30.0,
        video_sha256=SAMPLE_SHA256,
        provenance=prov,
        sign_events=(ev1, bad_ev2),
        transitions=(),
    )
    with pytest.raises(OverlappingSegmentsError):
        validate_tier4_sequence_annotation(seq)


def test_complete_frame_accounting_validation() -> None:
    clip_id = "C-S001-SES03-CLIP001"
    prov = make_provenance(clip_id)
    total_frames = 10

    ev = Tier2SignEvent(
        sign_id="sign_0001",
        clip_id=clip_id,
        label=UNASSIGNED_LABEL,
        start_frame=3,
        end_frame=6,
        start_timestamp_ms=100.0,
        end_timestamp_ms=200.0,
        hold_duration_ms=100.0,
    )
    seq = Tier4SequenceAnnotation(
        sequence_id=clip_id,
        clip_id=clip_id,
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=("sign_0001",),
        ordered_sign_labels=(UNASSIGNED_LABEL,),
        lexical_target=UNVERIFIED_TARGET,
        total_frames=total_frames,
        total_duration_ms=333.33,
        nominal_fps=30.0,
        video_sha256=SAMPLE_SHA256,
        provenance=prov,
        sign_events=(ev,),
        transitions=(),
    )

    # Valid accounting: frames 0..2 are REST, frames 3..6 are SIGN, frames 7..9 are NO_HAND
    valid_recs = []
    for i in range(total_frames):
        if 3 <= i <= 6:
            valid_recs.append(
                Tier1FrameRecord(
                    clip_id=clip_id,
                    frame_index=i,
                    timestamp_ms=float(i * 33.3),
                    hand_detected=True,
                    landmark_tracking_confidence=0.95,
                    active_tier2_sign_id="sign_0001",
                    frame_class_label="SIGN",
                )
            )
        elif i < 3:
            valid_recs.append(
                Tier1FrameRecord(
                    clip_id=clip_id,
                    frame_index=i,
                    timestamp_ms=float(i * 33.3),
                    hand_detected=False,
                    landmark_tracking_confidence=0.0,
                    frame_class_label=FrameAccountedState.REST.value,
                )
            )
        else:
            valid_recs.append(
                Tier1FrameRecord(
                    clip_id=clip_id,
                    frame_index=i,
                    timestamp_ms=float(i * 33.3),
                    hand_detected=False,
                    landmark_tracking_confidence=0.0,
                    frame_class_label=FrameAccountedState.NO_HAND.value,
                )
            )
    validate_tier4_sequence_annotation(seq, frame_records=valid_recs)

    # Frame accounting failure: frame 1 has an unclassified gap label
    bad_recs = list(valid_recs)
    bad_recs[1] = Tier1FrameRecord(
        clip_id=clip_id,
        frame_index=1,
        timestamp_ms=33.3,
        hand_detected=False,
        landmark_tracking_confidence=0.0,
        frame_class_label="UNKNOWN_MYSTERY_STATE",
        frame_qc_state="UNSPECIFIED",
    )
    with pytest.raises(FrameAccountingError):
        validate_tier4_sequence_annotation(seq, frame_records=bad_recs)
