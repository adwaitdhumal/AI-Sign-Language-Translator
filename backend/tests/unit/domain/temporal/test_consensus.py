"""Unit tests for domain consensus, inter-annotator metrics, and calibration models."""

from __future__ import annotations

import pytest

from asl_translator.domain.temporal.annotation_models import (
    UNASSIGNED_LABEL,
    UNVERIFIED_TARGET,
    AnnotationProvenance,
    Tier1FrameRecord,
    Tier2SignEvent,
    Tier3Transition,
    Tier4SequenceAnnotation,
    TransitionType,
)
from asl_translator.domain.temporal.consensus import (
    DualPassConsensus,
    calculate_boundary_deltas,
    calculate_cohens_kappa,
    calculate_temporal_iou,
    evaluate_dual_pass_agreement,
)

SAMPLE_SHA256 = "b51f96a9fa7d43ddf16121718676ddcd958a65a60b23d556792f85e5a065dffa"
SAMPLE_COMMIT = "163ac605911d4f4c9a3be68d92e2507c1149d2ff"


def _make_dummy_sequence(
    clip_id: str,
    sign_events: list[Tier2SignEvent],
    transitions: list[Tier3Transition] | None = None,
    total_frames: int = 100,
    annotator_id: str = "annotator_01",
) -> Tier4SequenceAnnotation:
    prov = AnnotationProvenance(
        schema_version="1.1.0",
        created_at_utc="2026-09-19T12:00:00Z",
        primary_annotator_id=annotator_id,
        audit_pass_stage="PASS_2_AUDITED" if annotator_id == "annotator_02" else "PASS_1_RAW",
        source_clip_id=clip_id,
        source_clip_sha256=SAMPLE_SHA256,
        git_commit_sha=SAMPLE_COMMIT,
    )
    return Tier4SequenceAnnotation(
        sequence_id=clip_id,
        clip_id=clip_id,
        signer_id="C-S001",
        session_id="SES03",
        ordered_sign_ids=tuple(ev.sign_id for ev in sign_events),
        ordered_sign_labels=tuple(ev.label for ev in sign_events),
        lexical_target=UNVERIFIED_TARGET,
        total_frames=total_frames,
        total_duration_ms=total_frames * (1000.0 / 30.0),
        nominal_fps=30.0,
        video_sha256=SAMPLE_SHA256,
        provenance=prov,
        sign_events=tuple(sign_events),
        transitions=tuple(transitions or []),
    )


def test_temporal_iou_calculation() -> None:
    # 1. Both empty -> 1.0
    assert calculate_temporal_iou([], []) == 1.0

    # 2. One empty -> 0.0
    ev1 = Tier2SignEvent("s1", "clip1", UNASSIGNED_LABEL, 10, 20, 333.3, 666.7, 333.3)
    assert calculate_temporal_iou([ev1], []) == 0.0
    assert calculate_temporal_iou([], [ev1]) == 0.0

    # 3. Exact match -> 1.0
    assert calculate_temporal_iou([ev1], [ev1]) == 1.0

    # 4. Completely disjoint -> 0.0
    ev_disjoint = Tier2SignEvent("s2", "clip1", UNASSIGNED_LABEL, 30, 40, 1000.0, 1333.3, 333.3)
    assert calculate_temporal_iou([ev1], [ev_disjoint]) == 0.0

    # 5. Partial overlap
    # ev1: [10, 20] (11 frames)
    # ev_overlap: [15, 25] (11 frames)
    # Intersection: [15, 20] (6 frames)
    # Union: [10, 25] (16 frames)
    # Expected: 6 / 16 = 0.375
    ev_overlap = Tier2SignEvent("s3", "clip1", UNASSIGNED_LABEL, 15, 25, 500.0, 833.3, 333.3)
    assert pytest.approx(calculate_temporal_iou([ev1], [ev_overlap]), rel=1e-4) == (6 / 16)


def test_cohens_kappa_calculation() -> None:
    # 1. Empty -> 1.0
    assert calculate_cohens_kappa([], []) == 1.0

    # 2. Mismatched lengths -> ValueError
    with pytest.raises(ValueError, match="Sequence lengths must match"):
        calculate_cohens_kappa(["A", "B"], ["A"])

    # 3. Perfect agreement -> 1.0
    states_a = ["SIGN", "SIGN", "REST", "TRANSITION", "REST"]
    assert calculate_cohens_kappa(states_a, states_a) == 1.0

    # 4. Partial agreement
    # a: ["A", "A", "B", "B"]
    # b: ["A", "B", "B", "B"]
    # matches: 3/4 -> Po = 0.75
    # counts_a: A=2, B=2. counts_b: A=1, B=3
    # Pe = (2/4 * 1/4) + (2/4 * 3/4) = 2/16 + 6/16 = 8/16 = 0.5
    # Kappa = (0.75 - 0.5) / (1.0 - 0.5) = 0.25 / 0.5 = 0.5
    res = calculate_cohens_kappa(["A", "A", "B", "B"], ["A", "B", "B", "B"])
    assert pytest.approx(res, rel=1e-4) == 0.5

    # 5. All uniform identical class -> 1.0
    assert calculate_cohens_kappa(["REST", "REST"], ["REST", "REST"]) == 1.0


def test_boundary_deltas_within_and_exceeding_tolerance() -> None:
    ev_p1 = Tier2SignEvent("s1", "clip1", UNASSIGNED_LABEL, 20, 44, 666.7, 1466.7, 800.0)
    # Audit pass +1 frame (+33.3 ms) on start, -1 frame (-33.3 ms) on end
    ev_a1 = Tier2SignEvent("s1", "clip1", UNASSIGNED_LABEL, 21, 43, 700.0, 1433.3, 733.3)

    deltas = calculate_boundary_deltas([ev_p1], [ev_a1])
    assert len(deltas) == 1
    d = deltas[0]
    assert d.start_frame_delta == 1
    assert d.end_frame_delta == -1
    assert pytest.approx(d.start_ms_delta, abs=0.2) == 33.3
    assert pytest.approx(d.end_ms_delta, abs=0.2) == -33.4
    assert d.start_within_tolerance is True
    assert d.end_within_tolerance is True
    assert d.is_fully_within_tolerance is True

    # Exceeding frame tolerance (> 3 frames)
    ev_a_bad_frame = Tier2SignEvent("s1", "clip1", UNASSIGNED_LABEL, 25, 44, 833.3, 1466.7, 633.3)
    deltas_bad = calculate_boundary_deltas([ev_p1], [ev_a_bad_frame])
    assert deltas_bad[0].start_frame_delta == 5
    assert deltas_bad[0].start_within_tolerance is False
    assert deltas_bad[0].is_fully_within_tolerance is False

    # Exceeding ms tolerance (> 50 ms) with custom tolerances
    deltas_strict = calculate_boundary_deltas([ev_p1], [ev_a1], tolerance_ms=20.0)
    assert deltas_strict[0].start_within_tolerance is False


def test_evaluate_dual_pass_agreement_with_frame_records() -> None:
    clip_id = "C-S001-SES03-CLIP001"
    ev_p = Tier2SignEvent("s1", clip_id, UNASSIGNED_LABEL, 20, 44, 666.7, 1466.7, 800.0)
    ev_a = Tier2SignEvent("s1", clip_id, UNASSIGNED_LABEL, 21, 44, 700.0, 1466.7, 766.7)

    seq_p = _make_dummy_sequence(clip_id, [ev_p], annotator_id="annotator_01", total_frames=60)
    seq_a = _make_dummy_sequence(clip_id, [ev_a], annotator_id="annotator_02", total_frames=60)

    # Frame records with 1 discrepancy
    frames_p = [
        Tier1FrameRecord(
            clip_id=clip_id,
            frame_index=f,
            timestamp_ms=f * 33.33,
            hand_detected=True,
            landmark_tracking_confidence=0.95,
            frame_class_label="SIGN" if 20 <= f <= 44 else "REST",
        )
        for f in range(60)
    ]
    frames_a = [
        Tier1FrameRecord(
            clip_id=clip_id,
            frame_index=f,
            timestamp_ms=f * 33.33,
            hand_detected=True,
            landmark_tracking_confidence=0.95,
            frame_class_label="SIGN" if 21 <= f <= 44 else "REST",
        )
        for f in range(60)
    ]

    consensus = evaluate_dual_pass_agreement(
        seq_primary=seq_p,
        seq_audit=seq_a,
        frames_primary=frames_p,
        frames_audit=frames_a,
    )

    assert isinstance(consensus, DualPassConsensus)
    assert consensus.clip_id == clip_id
    assert consensus.primary_annotator_id == "annotator_01"
    assert consensus.audit_annotator_id == "annotator_02"
    assert consensus.frame_state_disagreements_count == 1
    assert consensus.tiou_score > 0.95
    assert consensus.kappa_score > 0.95
    assert consensus.tiou_reference_met is True
    assert consensus.kappa_reference_met is True
    # Mandatory governance invariant
    assert consensus.tiou_status == "PROVISIONAL_UNDER_REVIEW"
    assert consensus.kappa_status == "PROVISIONAL_UNDER_REVIEW"
    assert consensus.is_production_gate is False
    assert len(consensus.boundary_deltas) == 1
    assert consensus.boundary_deltas[0].is_fully_within_tolerance is True


def test_evaluate_dual_pass_discrepancy_tracking() -> None:
    clip_id = "C-S001-SES03-CLIP001"
    # Event count mismatch: Primary has 1, Audit has 2
    ev_p1 = Tier2SignEvent("s1", clip_id, UNASSIGNED_LABEL, 20, 44, 666.7, 1466.7, 800.0)
    ev_a1 = Tier2SignEvent("s1", clip_id, UNASSIGNED_LABEL, 20, 30, 666.7, 1000.0, 333.3)
    ev_a2 = Tier2SignEvent("s2", clip_id, UNASSIGNED_LABEL, 35, 45, 1166.7, 1500.0, 333.3)

    tr_p = Tier3Transition(
        transition_id="tr1",
        clip_id=clip_id,
        start_frame=15,
        end_frame=19,
        start_timestamp_ms=500.0,
        end_timestamp_ms=633.3,
        duration_ms=133.3,
        transition_type=TransitionType.ENTRY_FROM_REST,
    )
    tr_a = Tier3Transition(
        transition_id="tr1",
        clip_id=clip_id,
        start_frame=15,
        end_frame=19,
        start_timestamp_ms=500.0,
        end_timestamp_ms=633.3,
        duration_ms=133.3,
        transition_type=TransitionType.INTER_SIGN,
    )

    seq_p = _make_dummy_sequence(clip_id, [ev_p1], [tr_p], total_frames=60)
    seq_a = _make_dummy_sequence(
        clip_id, [ev_a1, ev_a2], [tr_a], total_frames=60, annotator_id="annotator_02"
    )

    consensus = evaluate_dual_pass_agreement(seq_primary=seq_p, seq_audit=seq_a)

    assert consensus.event_count_primary == 1
    assert consensus.event_count_audit == 2
    assert consensus.event_count_delta == 1

    disagreement_types = [d.disagreement_type for d in consensus.disagreements]
    assert "EVENT_COUNT_MISMATCH" in disagreement_types
    assert "TRANSITION_TYPE_MISMATCH" in disagreement_types
    assert consensus.transition_disagreements_count >= 1
