"""Unit tests for Stage 4 M8-A Dataset C QC and admission coordination service."""

from asl_translator.application.services.dataset_c_qc import (
    DatasetCQCCoordinator,
)
from asl_translator.domain.temporal.annotation_models import (
    UNASSIGNED_LABEL,
    UNVERIFIED_TARGET,
    AnnotationProvenance,
    Tier2SignEvent,
    Tier4SequenceAnnotation,
)

SAMPLE_SHA256 = "b51f96a9fa7d43ddf16121718676ddcd958a65a60b23d556792f85e5a065dffa"
SAMPLE_COMMIT = "3c78d9ab433f02d43197489edf849f5cde7351aa"


def make_valid_sequence(clip_id: str = "C-S001-SES03-CLIP001") -> Tier4SequenceAnnotation:
    prov = AnnotationProvenance(
        schema_version="1.1.0",
        created_at_utc="2026-09-19T12:00:00Z",
        primary_annotator_id="annotator_01",
        audit_pass_stage="PASS_2_AUDITED",
        source_clip_id=clip_id,
        source_clip_sha256=SAMPLE_SHA256,
        git_commit_sha=SAMPLE_COMMIT,
    )
    ev1 = Tier2SignEvent(
        sign_id="sign_0001",
        clip_id=clip_id,
        label=UNASSIGNED_LABEL,
        start_frame=30,
        end_frame=60,
        start_timestamp_ms=1000.0,
        end_timestamp_ms=2000.0,
        hold_duration_ms=1000.0,
    )
    return Tier4SequenceAnnotation(
        sequence_id=clip_id,
        clip_id=clip_id,
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=("sign_0001",),
        ordered_sign_labels=(UNASSIGNED_LABEL,),
        lexical_target=UNVERIFIED_TARGET,
        total_frames=100,
        total_duration_ms=3333.33,
        nominal_fps=30.0,
        video_sha256=SAMPLE_SHA256,
        provenance=prov,
        sign_events=(ev1,),
        transitions=(),
    )


def test_capture_qc_criteria() -> None:
    coordinator = DatasetCQCCoordinator()

    # Compliant capture (1280x720, 30fps, 0 dropped frames)
    valid_meta = {
        "width": 1280,
        "height": 720,
        "fps": 30.0,
        "total_frames": 118,
        "duration_s": 3.933,
        "decodable": True,
        "dropped_frames": 0,
    }
    res = coordinator.evaluate_capture_qc(valid_meta)
    assert res.passed is True
    assert len(res.reasons) == 0

    # Low resolution
    low_res_meta = dict(valid_meta, width=640, height=480)
    res_low = coordinator.evaluate_capture_qc(low_res_meta)
    assert res_low.passed is False
    assert any("Resolution" in r for r in res_low.reasons)

    # Low FPS
    low_fps_meta = dict(valid_meta, fps=24.0)
    res_fps = coordinator.evaluate_capture_qc(low_fps_meta)
    assert res_fps.passed is False
    assert any("Frame rate" in r for r in res_fps.reasons)

    # High dropped frame rate (> 1.0%)
    dropped_meta = dict(valid_meta, dropped_frames=5, total_frames=100)
    res_dropped = coordinator.evaluate_capture_qc(dropped_meta)
    assert res_dropped.passed is False
    assert any("Dropped frame rate" in r for r in res_dropped.reasons)


def test_tracking_qc_criteria() -> None:
    coordinator = DatasetCQCCoordinator()

    # 96% high confidence frames (exceeds 95% target)
    good_confidences = [0.95] * 96 + [0.70] * 4
    res = coordinator.evaluate_tracking_qc(good_confidences)
    assert res.passed is True
    assert res.high_confidence_ratio == 0.96

    # 85% high confidence frames (fails 95% target)
    bad_confidences = [0.95] * 85 + [0.70] * 15
    res_bad = coordinator.evaluate_tracking_qc(bad_confidences)
    assert res_bad.passed is False
    assert any("below target" in r for r in res_bad.reasons)


def test_annotation_qc_and_provisional_rest_buffers() -> None:
    coordinator = DatasetCQCCoordinator()
    seq = make_valid_sequence()

    res = coordinator.evaluate_annotation_qc(seq)
    assert res.passed is True
    assert res.has_repeated_sign_pulse_compliance is True
    assert res.lead_in_buffer_ms == 1000.0
    # In seq: duration 3333.33ms, last event ends at 2000.0ms -> lead_out 1333.33ms >= 1000ms
    assert res.rest_buffer_provisional_status == "SATISFIED"

    # Sequence with short rest buffer (< 1.0s)
    short_buf_ev = Tier2SignEvent(
        sign_id="sign_0001",
        clip_id="C-S001-SES03-CLIP001",
        label=UNASSIGNED_LABEL,
        start_frame=5,  # ~166ms lead in
        end_frame=20,
        start_timestamp_ms=166.67,
        end_timestamp_ms=666.67,
        hold_duration_ms=500.0,
    )
    short_seq = Tier4SequenceAnnotation(
        sequence_id="C-S001-SES03-CLIP001",
        clip_id="C-S001-SES03-CLIP001",
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=("sign_0001",),
        ordered_sign_labels=(UNASSIGNED_LABEL,),
        lexical_target=UNVERIFIED_TARGET,
        total_frames=30,
        total_duration_ms=1000.0,
        nominal_fps=30.0,
        video_sha256=SAMPLE_SHA256,
        provenance=seq.provenance,
        sign_events=(short_buf_ev,),
        transitions=(),
    )
    res_short = coordinator.evaluate_annotation_qc(short_seq)
    assert res_short.passed is True
    # Preserves provisional status without failing or changing the rule
    assert res_short.rest_buffer_provisional_status == "PROVISIONAL_UNDER_REVIEW"


def test_consensus_qc_criteria() -> None:
    coordinator = DatasetCQCCoordinator()

    # Pass: tIoU = 0.85 (>= 0.80), Kappa = 0.94 (>= 0.90) - reports against provisional thresholds
    res_pass = coordinator.evaluate_consensus_qc(tiou_score=0.85, kappa_score=0.94)
    assert res_pass.passed is True
    assert res_pass.tiou_score == 0.85
    assert res_pass.kappa_score == 0.94
    assert res_pass.tiou_threshold == 0.80
    assert res_pass.kappa_threshold == 0.90
    assert res_pass.is_production_gate is False
    assert res_pass.tiou_threshold_status == "PROVISIONAL_UNDER_REVIEW"
    assert res_pass.kappa_threshold_status == "PROVISIONAL_UNDER_REVIEW"
    assert res_pass.provisional_status == "PROVISIONAL_UNDER_REVIEW"
    assert res_pass.tiou_reference_met is True
    assert res_pass.kappa_reference_met is True
    assert len(res_pass.reasons) == 0
    assert any(
        "meets provisional reference threshold" in note for note in res_pass.provisional_notes
    )

    # Values below reference (0.75 < 0.80, 0.82 < 0.90) do NOT fail as frozen production gates
    res_tiou_below = coordinator.evaluate_consensus_qc(tiou_score=0.75, kappa_score=0.94)
    assert res_tiou_below.passed is True  # Metrics evaluated without technical error
    assert res_tiou_below.is_production_gate is False
    assert res_tiou_below.tiou_reference_met is False
    assert res_tiou_below.kappa_reference_met is True
    assert res_tiou_below.tiou_threshold_status == "PROVISIONAL_UNDER_REVIEW"
    assert any(
        "below provisional reference threshold" in note for note in res_tiou_below.provisional_notes
    )

    res_kappa_below = coordinator.evaluate_consensus_qc(tiou_score=0.85, kappa_score=0.82)
    assert res_kappa_below.passed is True  # Metrics evaluated without technical error
    assert res_kappa_below.is_production_gate is False
    assert res_kappa_below.tiou_reference_met is True
    assert res_kappa_below.kappa_reference_met is False
    assert res_kappa_below.kappa_threshold_status == "PROVISIONAL_UNDER_REVIEW"
    assert any(
        "below provisional reference threshold" in note
        for note in res_kappa_below.provisional_notes
    )

    res_both_below = coordinator.evaluate_consensus_qc(tiou_score=0.70, kappa_score=0.80)
    assert res_both_below.passed is True
    assert res_both_below.is_production_gate is False
    assert res_both_below.tiou_reference_met is False
    assert res_both_below.kappa_reference_met is False

    # Missing scores indicate dual-pass audit data pending (passed is False due to missing data)
    res_missing = coordinator.evaluate_consensus_qc()
    assert res_missing.passed is False
    assert res_missing.is_production_gate is False
    assert len(res_missing.reasons) == 2
    assert any("tIoU" in r for r in res_missing.reasons)
    assert any("Kappa" in r for r in res_missing.reasons)


def test_admission_decision_governance() -> None:
    coordinator = DatasetCQCCoordinator()
    clip_meta = {
        "clip_id": "C-S001-SES03-CLIP001",
        "signer_id": "C-S001",
        "session_id": "SES03",
        "width": 1280,
        "height": 720,
        "fps": 30.0,
        "total_frames": 118,
        "duration_s": 3.933,
        "decodable": True,
        "dropped_frames": 0,
        "admission_status": "pending",
    }

    # Evaluation without annotations -> PENDING_PREREQUISITES
    eval_pending = coordinator.evaluate_clip_admission(clip_meta)
    assert eval_pending.recommendation == "PENDING_PREREQUISITES"
    assert eval_pending.all_criteria_met is False
    assert eval_pending.manifest_mutation_authorized is False
    assert eval_pending.current_status == "pending"

    # Evaluation with passing annotations and consensus meeting reference targets
    seq = make_valid_sequence()
    tracking_confs = [0.95] * 100
    eval_admit = coordinator.evaluate_clip_admission(
        clip_metadata=clip_meta,
        sequence_annotation=seq,
        tracking_confidences=tracking_confs,
        tiou_score=0.88,
        kappa_score=0.95,
    )
    assert eval_admit.recommendation == "PILOT_QC_PASS"
    assert eval_admit.recommendation != "RECOMMEND_ADMISSION"
    assert eval_admit.admission_proposal_status == "ADMISSION_PROPOSAL_PENDING_REVIEW"
    assert eval_admit.all_criteria_met is True
    # Crucial governance assertion: admission cannot be automatically granted
    # merely because provisional thresholds pass!
    assert eval_admit.manifest_mutation_authorized is False
    assert eval_admit.current_status == "pending"
    assert any("PROVISIONAL_UNDER_REVIEW" in note for note in eval_admit.provisional_notes)
    assert any("PILOT_QC_PASS" in note for note in eval_admit.provisional_notes)

    # Evaluation where consensus scores fall below provisional reference
    # does NOT trigger RECOMMEND_QUARANTINE
    eval_below = coordinator.evaluate_clip_admission(
        clip_metadata=clip_meta,
        sequence_annotation=seq,
        tracking_confidences=tracking_confs,
        tiou_score=0.75,
        kappa_score=0.85,
    )
    # Crucial governance assertion: provisional reference failure
    # does NOT masquerade as a frozen production gate failure!
    assert eval_below.recommendation == "PILOT_QC_PASS"
    assert eval_below.recommendation != "RECOMMEND_ADMISSION"
    assert eval_below.admission_proposal_status == "ADMISSION_PROPOSAL_PENDING_REVIEW"
    assert eval_below.all_criteria_met is True
    assert eval_below.manifest_mutation_authorized is False
    assert any("0.750 below" in note for note in eval_below.provisional_notes)
    assert any("0.850 below" in note for note in eval_below.provisional_notes)

    # Actual frozen production gate failure (e.g. dropped frame rate > 1.0%)
    # DOES trigger RECOMMEND_QUARANTINE
    bad_meta = dict(clip_meta, dropped_frames=10, total_frames=100)
    eval_bad = coordinator.evaluate_clip_admission(
        clip_metadata=bad_meta,
        sequence_annotation=seq,
        tracking_confidences=tracking_confs,
        tiou_score=0.88,
        kappa_score=0.95,
    )
    assert eval_bad.recommendation == "RECOMMEND_QUARANTINE"
    assert eval_bad.admission_proposal_status == "QUARANTINE_PROPOSAL_PENDING_REVIEW"
    assert eval_bad.all_criteria_met is False
    assert eval_bad.manifest_mutation_authorized is False
