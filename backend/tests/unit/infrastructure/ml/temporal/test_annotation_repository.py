"""Unit tests for Stage 4 M8-A annotation filesystem repository."""

from pathlib import Path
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
from asl_translator.infrastructure.ml.temporal.annotation_repository import (
    FileSystemAnnotationRepository,
)

SAMPLE_SHA256 = "b51f96a9fa7d43ddf16121718676ddcd958a65a60b23d556792f85e5a065dffa"
SAMPLE_COMMIT = "3c78d9ab433f02d43197489edf849f5cde7351aa"


def make_test_sequence(clip_id: str = "C-S001-SES03-CLIP001") -> Tier4SequenceAnnotation:
    rev = AnnotationRevision(
        revision_id="rev_01",
        timestamp_utc="2026-09-19T14:00:00Z",
        reviewer_id="lead_reviewer",
        previous_state="CANDIDATE",
        new_state="VERIFIED_CONSENSUS",
        delta_summary="Validated pulse interval",
        rationale="Pass 2 consensus",
    )
    prov = AnnotationProvenance(
        schema_version="1.1.0",
        created_at_utc="2026-09-19T12:00:00Z",
        primary_annotator_id="annotator_01",
        audit_pass_stage="PASS_2_AUDITED",
        source_clip_id=clip_id,
        source_clip_sha256=SAMPLE_SHA256,
        git_commit_sha=SAMPLE_COMMIT,
        revisions=(rev,),
    )
    ev1 = Tier2SignEvent(
        sign_id="sign_0001",
        clip_id=clip_id,
        label=UNASSIGNED_LABEL,
        start_frame=10,
        end_frame=20,
        start_timestamp_ms=333.33,
        end_timestamp_ms=666.67,
        hold_duration_ms=333.33,
        qc_status=SignEventQCStatus.VERIFIED_CONSENSUS,
    )
    ev2 = Tier2SignEvent(
        sign_id="sign_0002",
        clip_id=clip_id,
        label=UNASSIGNED_LABEL,
        start_frame=26,
        end_frame=36,
        start_timestamp_ms=866.67,
        end_timestamp_ms=1200.0,
        hold_duration_ms=333.33,
        qc_status=SignEventQCStatus.VERIFIED_CONSENSUS,
    )
    tr = Tier3Transition(
        transition_id="trans_0001",
        clip_id=clip_id,
        start_frame=21,
        end_frame=25,
        start_timestamp_ms=700.0,
        end_timestamp_ms=833.33,
        duration_ms=133.33,
        preceding_sign_id="sign_0001",
        succeeding_sign_id="sign_0002",
        transition_type=TransitionType.REPEATED_SIGN_PULSE,
        preceding_label=UNASSIGNED_LABEL,
        succeeding_label=UNASSIGNED_LABEL,
    )
    return Tier4SequenceAnnotation(
        sequence_id=clip_id,
        clip_id=clip_id,
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=("sign_0001", "sign_0002"),
        ordered_sign_labels=(UNASSIGNED_LABEL, UNASSIGNED_LABEL),
        lexical_target=UNVERIFIED_TARGET,
        total_frames=50,
        total_duration_ms=1666.67,
        nominal_fps=30.0,
        video_sha256=SAMPLE_SHA256,
        provenance=prov,
        sign_events=(ev1, ev2),
        transitions=(tr,),
    )


def test_annotation_repository_save_and_load_roundtrip(tmp_path: Path) -> None:
    repo = FileSystemAnnotationRepository(tmp_path)
    seq = make_test_sequence()

    # Create dummy Tier 1 records
    frame_recs = tuple(
        Tier1FrameRecord(
            clip_id=seq.clip_id,
            frame_index=i,
            timestamp_ms=float(i * 33.33),
            hand_detected=(10 <= i <= 36),
            landmark_tracking_confidence=0.96 if (10 <= i <= 36) else 0.0,
            active_tier2_sign_id="sign_0001"
            if (10 <= i <= 20)
            else ("sign_0002" if (26 <= i <= 36) else None),
            active_tier3_trans_id="trans_0001" if (21 <= i <= 25) else None,
            frame_class_label="SIGN"
            if (10 <= i <= 20 or 26 <= i <= 36)
            else ("TRANSITION" if (21 <= i <= 25) else "REST"),
            is_transition=(21 <= i <= 25),
        )
        for i in range(seq.total_frames)
    )

    assert repo.has_annotation(seq.clip_id) is False

    json_path = repo.save_sequence_annotation(seq, frame_records=frame_recs)
    assert json_path.exists()
    assert repo.has_annotation(seq.clip_id) is True

    loaded_seq, loaded_recs = repo.load_sequence_annotation(seq.clip_id)

    # Verify Tier 4
    assert loaded_seq.sequence_id == seq.sequence_id
    assert loaded_seq.signer_id == seq.signer_id
    assert loaded_seq.session_id == seq.session_id
    assert loaded_seq.lexical_target == seq.lexical_target
    assert loaded_seq.total_frames == seq.total_frames
    assert loaded_seq.video_sha256 == seq.video_sha256

    # Verify Provenance & Revisions
    assert loaded_seq.provenance.primary_annotator_id == seq.provenance.primary_annotator_id
    assert len(loaded_seq.provenance.revisions) == 1
    assert loaded_seq.provenance.revisions[0].reviewer_id == "lead_reviewer"

    # Verify Tier 2
    assert len(loaded_seq.sign_events) == 2
    assert loaded_seq.sign_events[0].sign_id == "sign_0001"
    assert loaded_seq.sign_events[0].qc_status == SignEventQCStatus.VERIFIED_CONSENSUS

    # Verify Tier 3
    assert len(loaded_seq.transitions) == 1
    assert loaded_seq.transitions[0].transition_type == TransitionType.REPEATED_SIGN_PULSE

    # Verify Tier 1 Parquet loaded records
    assert len(loaded_recs) == seq.total_frames
    assert loaded_recs[15].frame_class_label == "SIGN"
    assert loaded_recs[23].is_transition is True
    assert loaded_recs[23].active_tier3_trans_id == "trans_0001"


def test_annotation_repository_missing_clip_raises_file_not_found(tmp_path: Path) -> None:
    repo = FileSystemAnnotationRepository(tmp_path)
    with pytest.raises(FileNotFoundError):
        repo.load_sequence_annotation("NON_EXISTENT_CLIP")
