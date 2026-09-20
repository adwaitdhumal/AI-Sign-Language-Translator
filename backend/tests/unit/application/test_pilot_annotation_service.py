"""Unit tests for Stage 4 M8-B pilot annotation service and calibration workflow."""

from __future__ import annotations

from pathlib import Path
import pytest

from asl_translator.application.services.dataset_c_qc import (
    DatasetCQCCoordinator,
)
from asl_translator.application.services.pilot_annotation_service import (
    PilotAnnotationService,
    SES03_METADATA,
)
from asl_translator.domain.temporal.annotation_models import (
    UNASSIGNED_LABEL,
    UNVERIFIED_TARGET,
    AnnotationProvenance,
    Tier2SignEvent,
    Tier3Transition,
    Tier4SequenceAnnotation,
    TransitionType,
)
from asl_translator.domain.temporal.annotation_validation import (
    validate_tier3_transition,
)
from asl_translator.domain.temporal.errors import InvalidTransitionError
from asl_translator.infrastructure.ml.temporal.annotation_repository import (
    FileSystemAnnotationRepository,
)

SAMPLE_SHA256 = "b51f96a9fa7d43ddf16121718676ddcd958a65a60b23d556792f85e5a065dffa"


def test_pilot_semantic_invariants_pass() -> None:
    prov = AnnotationProvenance(
        schema_version="1.1.0",
        created_at_utc="2026-09-19T12:00:00Z",
        primary_annotator_id="annotator_01",
        audit_pass_stage="PASS_1_RAW",
        source_clip_id="C-S001-SES03-CLIP001",
        source_clip_sha256=SAMPLE_SHA256,
        git_commit_sha="163ac605911d4f4c9a3be68d92e2507c1149d2ff",
    )
    ev = Tier2SignEvent(
        "s1", "C-S001-SES03-CLIP001", UNASSIGNED_LABEL, 20, 44, 666.7, 1466.7, 800.0
    )
    seq = Tier4SequenceAnnotation(
        sequence_id="C-S001-SES03-CLIP001",
        clip_id="C-S001-SES03-CLIP001",
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=("s1",),
        ordered_sign_labels=(UNASSIGNED_LABEL,),
        lexical_target=UNVERIFIED_TARGET,
        total_frames=100,
        total_duration_ms=3333.3,
        nominal_fps=30.0,
        video_sha256=SAMPLE_SHA256,
        provenance=prov,
        sign_events=(ev,),
        transitions=(),
    )

    # Must pass without error
    PilotAnnotationService.verify_pilot_semantic_invariants(seq)


def test_pilot_semantic_invariants_rejections() -> None:
    prov = AnnotationProvenance(
        schema_version="1.1.0",
        created_at_utc="2026-09-19T12:00:00Z",
        primary_annotator_id="annotator_01",
        audit_pass_stage="PASS_1_RAW",
        source_clip_id="C-S001-SES03-CLIP001",
        source_clip_sha256=SAMPLE_SHA256,
        git_commit_sha="163ac605911d4f4c9a3be68d92e2507c1149d2ff",
    )

    # 1. Assigned label in ordered_sign_labels
    ev_unassigned = Tier2SignEvent("s1", "clip1", UNASSIGNED_LABEL, 10, 20, 333.3, 666.7, 333.3)
    seq_bad_label = Tier4SequenceAnnotation(
        sequence_id="clip1",
        clip_id="clip1",
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=("s1",),
        ordered_sign_labels=("HELLO",),
        lexical_target=UNVERIFIED_TARGET,
        total_frames=50,
        total_duration_ms=1666.7,
        nominal_fps=30.0,
        video_sha256=SAMPLE_SHA256,
        provenance=prov,
        sign_events=(ev_unassigned,),
        transitions=(),
    )
    with pytest.raises(ValueError, match="Sign label 'HELLO' violates pilot invariant"):
        PilotAnnotationService.verify_pilot_semantic_invariants(seq_bad_label)

    # 2. Assigned label in sign_events
    ev_bad = Tier2SignEvent("s1", "clip1", "HELLO", 10, 20, 333.3, 666.7, 333.3)
    seq_bad_event = Tier4SequenceAnnotation(
        sequence_id="clip1",
        clip_id="clip1",
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=("s1",),
        ordered_sign_labels=(UNASSIGNED_LABEL,),
        lexical_target=UNVERIFIED_TARGET,
        total_frames=50,
        total_duration_ms=1666.7,
        nominal_fps=30.0,
        video_sha256=SAMPLE_SHA256,
        provenance=prov,
        sign_events=(ev_bad,),
        transitions=(),
    )
    with pytest.raises(ValueError, match="violates pilot invariant"):
        PilotAnnotationService.verify_pilot_semantic_invariants(seq_bad_event)

    # 3. Illegal category conversion in lexical_target
    seq_category = Tier4SequenceAnnotation(
        sequence_id="clip1",
        clip_id="clip1",
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=("s1",),
        ordered_sign_labels=(UNASSIGNED_LABEL,),
        lexical_target="continuous_words",
        total_frames=50,
        total_duration_ms=1666.7,
        nominal_fps=30.0,
        video_sha256=SAMPLE_SHA256,
        provenance=prov,
        sign_events=(ev_unassigned,),
        transitions=(),
    )
    with pytest.raises(ValueError, match="violates pilot invariant"):
        PilotAnnotationService.verify_pilot_semantic_invariants(seq_category)


def test_build_primary_and_audit_annotations() -> None:
    service = PilotAnnotationService()
    primary = service.build_primary_annotations()
    audit = service.build_audit_annotations()

    assert len(primary) == 3
    assert len(audit) == 3

    for cid in ("C-S001-SES03-CLIP001", "C-S001-SES03-CLIP002", "C-S001-SES03-CLIP003"):
        assert cid in primary
        assert cid in audit

        seq_p, frames_p = primary[cid]
        seq_a, frames_a = audit[cid]

        # Invariant checks
        PilotAnnotationService.verify_pilot_semantic_invariants(seq_p)
        PilotAnnotationService.verify_pilot_semantic_invariants(seq_a)

        # Primary checks
        assert seq_p.provenance.primary_annotator_id == "annotator_01"
        assert seq_p.provenance.audit_pass_stage == "PASS_1_RAW"
        assert len(frames_p) == seq_p.total_frames

        # Audit checks
        assert seq_a.provenance.primary_annotator_id == "annotator_02"
        assert seq_a.provenance.audit_pass_stage == "PASS_2_AUDITED"
        assert len(frames_a) == seq_a.total_frames
        assert len(seq_a.provenance.revisions) >= 1

        # Boundary deltas within tolerance
        consensus = service.evaluate_dual_pass_consensus(cid)
        assert consensus.tiou_score >= 0.80
        assert consensus.kappa_score >= 0.90
        assert consensus.tiou_reference_met is True
        assert consensus.kappa_reference_met is True
        assert consensus.tiou_status == "PROVISIONAL_UNDER_REVIEW"
        assert consensus.kappa_status == "PROVISIONAL_UNDER_REVIEW"
        assert consensus.is_production_gate is False

        for d in consensus.boundary_deltas:
            assert d.is_fully_within_tolerance is True
            assert abs(d.start_frame_delta) <= 1
            assert abs(d.end_frame_delta) <= 1


def test_repeated_signs_rule_in_clip002() -> None:
    service = PilotAnnotationService()
    audit = service.build_audit_annotations()
    seq_c2, _ = audit["C-S001-SES03-CLIP002"]

    # CLIP002 has 2 sign events and 3 transitions
    assert len(seq_c2.sign_events) == 2
    assert len(seq_c2.transitions) == 3

    # Intermediate transition between sign_0001 and sign_0002
    inter_trans = [t for t in seq_c2.transitions if t.preceding_sign_id == "sign_0001"]
    assert len(inter_trans) == 1
    t = inter_trans[0]
    assert t.succeeding_sign_id == "sign_0002"
    # End of sign 1 <= start of transition < end of transition <= start of sign 2
    ev1 = seq_c2.sign_events[0]
    ev2 = seq_c2.sign_events[1]
    assert ev1.end_frame < t.start_frame or ev1.end_frame + 1 == t.start_frame
    assert t.end_frame + 1 == ev2.start_frame


def test_persistence_roundtrip_and_manifest_safety(tmp_path: Path) -> None:
    manifest_path = Path("data/dataset_c/manifests/dataset_c_manifest.json")
    manifest_before = manifest_path.read_text(encoding="utf-8")

    repo = FileSystemAnnotationRepository(root_dir=tmp_path)
    service = PilotAnnotationService(repository=repo)

    saved_paths = service.persist_pilot_annotations(use_audit_pass=True)
    assert len(saved_paths) == 3

    for cid, path in saved_paths.items():
        assert path.exists()
        assert repo.has_annotation(cid) is True

        seq_loaded, frames_loaded = repo.load_sequence_annotation(cid)
        assert seq_loaded.clip_id == cid
        assert seq_loaded.video_sha256 == SES03_METADATA[cid]["raw_sha256"]
        assert seq_loaded.provenance.audit_pass_stage == "PASS_2_AUDITED"
        assert len(frames_loaded) == SES03_METADATA[cid]["total_frames"]

    # Invariant: manifest on disk must NOT have been touched
    manifest_after = manifest_path.read_text(encoding="utf-8")
    assert manifest_before == manifest_after


def test_canonical_transition_types_and_review_metadata(tmp_path: Path) -> None:
    service = PilotAnnotationService()
    primary = service.build_primary_annotations()
    audit = service.build_audit_annotations()

    for annotations_set in (primary, audit):
        for cid, (seq, _) in annotations_set.items():
            for tr in seq.transitions:
                # 1. Exactly one valid TransitionType enum value
                assert isinstance(tr.transition_type, TransitionType)
                assert tr.transition_type in TransitionType
                # 2. No slash-separated composite values
                assert "/" not in tr.transition_type.value
                assert "/" not in str(tr.transition_type)

            # 3. Test CLIP002 ambiguous repeated-sign case
            if cid == "C-S001-SES03-CLIP002":
                pulse_trans = [t for t in seq.transitions if t.transition_id == "trans_0002"]
                assert len(pulse_trans) == 1
                pt = pulse_trans[0]
                assert pt.transition_type == TransitionType.REPEATED_SIGN_PULSE
                assert pt.review_metadata is not None
                assert pt.review_metadata.get("secondary_interpretation") == "INTER_SIGN"

            # 4. Test CLIP003 ambiguous variable-speed pause case
            if cid == "C-S001-SES03-CLIP003":
                pause_trans = [t for t in seq.transitions if t.transition_id == "trans_0002"]
                assert len(pause_trans) == 1
                pt = pause_trans[0]
                assert pt.transition_type == TransitionType.COGNITIVE_PAUSE
                assert pt.review_metadata is not None
                assert pt.review_metadata.get("secondary_interpretation") == "INTER_SIGN"

    # 5. Verify roundtrip through repository preserves canonical enum and review_metadata
    repo = FileSystemAnnotationRepository(root_dir=tmp_path)
    service_persisted = PilotAnnotationService(repository=repo)
    saved_paths = service_persisted.persist_pilot_annotations(use_audit_pass=True)
    assert len(saved_paths) == 3

    seq2, _ = repo.load_sequence_annotation("C-S001-SES03-CLIP002")
    tr2_pulse = [t for t in seq2.transitions if t.transition_id == "trans_0002"][0]
    assert tr2_pulse.transition_type == TransitionType.REPEATED_SIGN_PULSE
    assert "/" not in tr2_pulse.transition_type.value
    assert tr2_pulse.review_metadata == {"secondary_interpretation": "INTER_SIGN"}

    seq3, _ = repo.load_sequence_annotation("C-S001-SES03-CLIP003")
    tr3_pause = [t for t in seq3.transitions if t.transition_id == "trans_0002"][0]
    assert tr3_pause.transition_type == TransitionType.COGNITIVE_PAUSE
    assert "/" not in tr3_pause.transition_type.value
    assert tr3_pause.review_metadata == {"secondary_interpretation": "INTER_SIGN"}


def test_reject_composite_slash_transition_types() -> None:
    # 1. Slash-separated composite string value
    tr_slash = Tier3Transition(
        transition_id="trans_0002",
        clip_id="C-S001-SES03-CLIP002",
        start_frame=33,
        end_frame=38,
        start_timestamp_ms=1100.0,
        end_timestamp_ms=1266.67,
        duration_ms=166.67,
        preceding_sign_id="sign_0001",
        succeeding_sign_id="sign_0002",
        transition_type="REPEATED_SIGN_PULSE / INTER_SIGN",  # type: ignore[arg-type]
    )
    with pytest.raises(InvalidTransitionError, match="Composite slash-separated transition type"):
        validate_tier3_transition(tr_slash)

    # 2. Another slash-separated variant
    tr_pause_slash = Tier3Transition(
        transition_id="trans_0002",
        clip_id="C-S001-SES03-CLIP003",
        start_frame=32,
        end_frame=43,
        start_timestamp_ms=1066.67,
        end_timestamp_ms=1433.33,
        duration_ms=366.67,
        preceding_sign_id="sign_0001",
        succeeding_sign_id="sign_0002",
        transition_type="COGNITIVE_PAUSE / INTER_SIGN",  # type: ignore[arg-type]
    )
    with pytest.raises(InvalidTransitionError, match="Composite slash-separated transition type"):
        validate_tier3_transition(tr_pause_slash)


def test_pilot_qc_pass_terminology_and_proposal_status() -> None:
    coordinator = DatasetCQCCoordinator()
    service = PilotAnnotationService()
    audit = service.build_audit_annotations()

    for cid, (seq, frames) in audit.items():
        meta = {
            "clip_id": cid,
            "signer_id": "C-S001",
            "session_id": "SES03",
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "capture_fps": 30.0,
            "total_frames": seq.total_frames,
            "duration_s": seq.total_duration_ms / 1000.0,
            "decodable": True,
            "dropped_frames": 0,
            "admission_status": "pending",
            "qc_status": "candidate",
        }
        confs = [f.landmark_tracking_confidence for f in frames if f.hand_detected]
        consensus = service.evaluate_dual_pass_consensus(cid)

        evaluation = coordinator.evaluate_clip_admission(
            clip_metadata=meta,
            sequence_annotation=seq,
            frame_records=frames,
            tracking_confidences=confs,
            tiou_score=consensus.tiou_score,
            kappa_score=consensus.kappa_score,
        )

        # 1. PILOT_QC_PASS emitted
        assert evaluation.recommendation == "PILOT_QC_PASS"
        # 2. RECOMMEND_ADMISSION is NEVER emitted
        assert evaluation.recommendation != "RECOMMEND_ADMISSION"
        # 3. Admission proposal remains explicitly pending Senior Lead review
        assert evaluation.admission_proposal_status == "ADMISSION_PROPOSAL_PENDING_REVIEW"
        assert evaluation.manifest_mutation_authorized is False
        assert evaluation.current_status == "pending"
        # 4. Provisional note explicitly notes admission is NOT authorized by software
        assert any(
            "actual Dataset C admission remains pending" in note
            for note in evaluation.provisional_notes
        )
