"""Unit tests for Stage 4 M8-A annotation domain models."""

from dataclasses import FrozenInstanceError
import pytest

from asl_translator.domain.temporal.annotation_models import (
    UNASSIGNED_LABEL,
    UNVERIFIED_TARGET,
    AnnotationProvenance,
    AnnotationRevision,
    SignEventQCStatus,
    Tier1FrameRecord,
    Tier2SignEvent,
    Tier3Transition,
    Tier4SequenceAnnotation,
    TransitionType,
)


def test_tier1_frame_record_immutability() -> None:
    rec = Tier1FrameRecord(
        clip_id="C-S001-SES03-CLIP001",
        frame_index=10,
        timestamp_ms=333.33,
        hand_detected=True,
        landmark_tracking_confidence=0.98,
        active_tier2_sign_id="sign_0001",
        frame_class_label="L",
        is_transition=False,
    )
    assert rec.frame_index == 10
    assert rec.hand_detected is True
    with pytest.raises(FrozenInstanceError):
        rec.frame_index = 11  # type: ignore[misc]


def test_tier2_sign_event_properties_and_immutability() -> None:
    event = Tier2SignEvent(
        sign_id="sign_0001",
        clip_id="C-S001-SES03-CLIP001",
        label="L",
        start_frame=20,
        end_frame=35,
        start_timestamp_ms=666.67,
        end_timestamp_ms=1166.67,
        hold_duration_ms=500.0,
        qc_status=SignEventQCStatus.CANDIDATE,
    )
    assert event.frame_count == 16
    assert event.is_unassigned is False

    with pytest.raises(FrozenInstanceError):
        event.label = "A"  # type: ignore[misc]


def test_tier2_sign_event_unassigned_semantic_uncertainty() -> None:
    event = Tier2SignEvent(
        sign_id="sign_0001",
        clip_id="C-S001-SES03-CLIP001",
        label=UNASSIGNED_LABEL,
        start_frame=10,
        end_frame=25,
        start_timestamp_ms=333.33,
        end_timestamp_ms=833.33,
        hold_duration_ms=500.0,
    )
    assert event.is_unassigned is True
    assert event.label == "[UNASSIGNED]"


def test_tier3_transition_properties_and_immutability() -> None:
    trans = Tier3Transition(
        transition_id="trans_0001",
        clip_id="C-S001-SES03-CLIP001",
        start_frame=36,
        end_frame=42,
        start_timestamp_ms=1200.0,
        end_timestamp_ms=1400.0,
        duration_ms=200.0,
        preceding_sign_id="sign_0001",
        succeeding_sign_id="sign_0002",
        transition_type=TransitionType.REPEATED_SIGN_PULSE,
        preceding_label="L",
        succeeding_label="L",
    )
    assert trans.frame_count == 7
    assert trans.transition_type == TransitionType.REPEATED_SIGN_PULSE

    with pytest.raises(FrozenInstanceError):
        trans.duration_ms = 250.0  # type: ignore[misc]


def test_provenance_and_revision_history() -> None:
    rev = AnnotationRevision(
        revision_id="rev_0001",
        timestamp_utc="2026-09-19T12:00:00Z",
        reviewer_id="lead_reviewer",
        previous_state="CANDIDATE",
        new_state="VERIFIED_CONSENSUS",
        delta_summary="Boundary shifted +1 frame to align with velocity minimum",
        rationale="Linguistic audit consensus",
    )
    prov = AnnotationProvenance(
        schema_version="1.1.0",
        created_at_utc="2026-09-19T10:00:00Z",
        primary_annotator_id="annotator_01",
        audit_pass_stage="PASS_2_AUDITED",
        source_clip_id="C-S001-SES03-CLIP001",
        source_clip_sha256="b51f96a9fa7d43ddf16121718676ddcd958a65a60b23d556792f85e5a065dffa",
        git_commit_sha="3c78d9ab433f02d43197489edf849f5cde7351aa",
        revisions=(rev,),
    )
    assert prov.schema_version == "1.1.0"
    assert len(prov.revisions) == 1
    assert prov.revisions[0].reviewer_id == "lead_reviewer"

    with pytest.raises(FrozenInstanceError):
        prov.primary_annotator_id = "other"  # type: ignore[misc]


def test_tier4_sequence_annotation_construction() -> None:
    prov = AnnotationProvenance(
        schema_version="1.1.0",
        created_at_utc="2026-09-19T10:00:00Z",
        primary_annotator_id="annotator_01",
        audit_pass_stage="PASS_1_PENDING",
        source_clip_id="C-S001-SES03-CLIP001",
        source_clip_sha256="b51f96a9fa7d43ddf16121718676ddcd958a65a60b23d556792f85e5a065dffa",
        git_commit_sha="3c78d9ab433f02d43197489edf849f5cde7351aa",
    )
    ev1 = Tier2SignEvent(
        sign_id="sign_0001",
        clip_id="C-S001-SES03-CLIP001",
        label=UNASSIGNED_LABEL,
        start_frame=10,
        end_frame=30,
        start_timestamp_ms=333.33,
        end_timestamp_ms=1000.0,
        hold_duration_ms=666.67,
    )
    seq = Tier4SequenceAnnotation(
        sequence_id="C-S001-SES03-CLIP001",
        clip_id="C-S001-SES03-CLIP001",
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=("sign_0001",),
        ordered_sign_labels=(UNASSIGNED_LABEL,),
        lexical_target=UNVERIFIED_TARGET,
        total_frames=118,
        total_duration_ms=3933.0,
        nominal_fps=30.0,
        video_sha256="b51f96a9fa7d43ddf16121718676ddcd958a65a60b23d556792f85e5a065dffa",
        provenance=prov,
        sign_events=(ev1,),
        transitions=(),
    )
    assert seq.sequence_id == "C-S001-SES03-CLIP001"
    assert seq.total_frames == 118
    assert seq.lexical_target == UNVERIFIED_TARGET
    assert len(seq.sign_events) == 1
