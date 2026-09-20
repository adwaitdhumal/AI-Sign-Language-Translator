"""Unit tests for Stage 4 M8-F SemanticAnnotationService."""

from __future__ import annotations

from pathlib import Path

from asl_translator.application.services.semantic_annotation_service import (
    SemanticAnnotationService,
)
from asl_translator.domain.temporal.annotation_models import (
    AnnotationRevision,
    FrameAccountedState,
    SemanticCompletenessState,
    Tier2SignEvent,
    Tier3Transition,
    TransitionType,
)
from asl_translator.infrastructure.ml.temporal.annotation_repository import (
    FileSystemAnnotationRepository,
)


def _build_test_events(cid: str = "C-S001-SES03-CLIP001"):
    ev1 = Tier2SignEvent("s1", cid, "A", 10, 20, 333.3, 666.7, 333.4)
    ev2 = Tier2SignEvent("s2", cid, "B", 30, 40, 1000.0, 1333.3, 333.3)
    tr_entry = Tier3Transition(
        "t1",
        cid,
        5,
        9,
        166.7,
        300.0,
        133.3,
        succeeding_sign_id="s1",
        transition_type=TransitionType.ENTRY_FROM_REST,
    )
    tr_inter = Tier3Transition(
        "t2",
        cid,
        21,
        29,
        700.0,
        966.7,
        266.7,
        preceding_sign_id="s1",
        succeeding_sign_id="s2",
        transition_type=TransitionType.INTER_SIGN,
    )
    tr_exit = Tier3Transition(
        "t3",
        cid,
        41,
        45,
        1366.7,
        1500.0,
        133.3,
        preceding_sign_id="s2",
        transition_type=TransitionType.EXIT_TO_REST,
    )
    return (ev1, ev2), (tr_entry, tr_inter, tr_exit)


class TestSemanticAnnotationService:
    """Test suite for SemanticAnnotationService multi-tier annotation and consensus arbitration."""

    def test_create_primary_annotation_with_frame_accounting(self, tmp_path: Path) -> None:
        """Primary annotation creates valid sequence and complete Tier 1 frame accounting table."""
        repo = FileSystemAnnotationRepository(root_dir=tmp_path)
        service = SemanticAnnotationService(repository=repo)
        cid = "C-S001-SES03-CLIP001"
        events, transitions = _build_test_events(cid)

        seq, frames = service.create_primary_annotation(
            clip_id=cid,
            signer_id="C-S001",
            session_id="SES03",
            video_sha256="a" * 64,
            total_frames=50,
            nominal_fps=30.0,
            sign_events=events,
            transitions=transitions,
            lexical_target="AB",
            primary_annotator_id="annotator_01",
        )

        assert seq.clip_id == cid
        assert seq.signer_id == "C-S001"
        assert seq.provenance.audit_pass_stage == "PRIMARY"
        assert len(frames) == 50

        # Frame accounting verification
        assert frames[0].frame_class_label == FrameAccountedState.REST
        assert frames[5].frame_class_label == FrameAccountedState.TRANSITION
        assert frames[10].frame_class_label == FrameAccountedState.SIGN

        # Persist and reload
        json_path = service.persist_annotation(seq, frames)
        assert json_path.exists()
        parquet_path = json_path.with_name(f"{cid}_tier1.parquet")
        assert parquet_path.exists()

        loaded_seq, loaded_frames = service.load_annotation(cid)
        assert loaded_seq.sequence_id == cid
        assert len(loaded_frames) == 50

    def test_dual_pass_consensus_and_semantic_agreement(self, tmp_path: Path) -> None:
        """Dual-pass workflow evaluates tIoU, Kappa, semantic agreement, and discrepancies."""
        repo = FileSystemAnnotationRepository(root_dir=tmp_path)
        service = SemanticAnnotationService(repository=repo)
        cid = "C-S001-SES03-CLIP001"
        events, transitions = _build_test_events(cid)

        # Primary pass (signs 'A', 'B')
        seq_p, frames_p = service.create_primary_annotation(
            clip_id=cid,
            signer_id="C-S001",
            session_id="SES03",
            video_sha256="b" * 64,
            total_frames=50,
            nominal_fps=30.0,
            sign_events=events,
            transitions=transitions,
            lexical_target="AB",
            primary_annotator_id="annotator_01",
        )

        # Audit pass with 1 frame boundary shift and 1 label disagreement ('A', 'C')
        ev_a1 = Tier2SignEvent("s1", cid, "A", 10, 20, 333.3, 666.7, 333.4)
        ev_a2 = Tier2SignEvent("s2", cid, "C", 31, 40, 1033.3, 1333.3, 300.0)  # Label 'C'
        tr_a1 = Tier3Transition(
            "t1",
            cid,
            5,
            9,
            166.7,
            300.0,
            133.3,
            succeeding_sign_id="s1",
            transition_type=TransitionType.ENTRY_FROM_REST,
        )
        tr_a2 = Tier3Transition(
            "t2",
            cid,
            21,
            30,
            700.0,
            1000.0,
            300.0,
            preceding_sign_id="s1",
            succeeding_sign_id="s2",
            transition_type=TransitionType.INTER_SIGN,
        )
        tr_a3 = Tier3Transition(
            "t3",
            cid,
            41,
            45,
            1366.7,
            1500.0,
            133.3,
            preceding_sign_id="s2",
            transition_type=TransitionType.EXIT_TO_REST,
        )

        revisions = [
            AnnotationRevision(
                revision_id="rev_0001",
                timestamp_utc="2026-09-20T12:30:00Z",
                reviewer_id="annotator_02",
                previous_state="label=B",
                new_state="label=C",
                delta_summary="Label changed from B to C",
                rationale="Audit identified sign 2 as C rather than B",
            )
        ]

        seq_a, frames_a = service.create_audit_annotation(
            primary_seq=seq_p,
            audit_sign_events=(ev_a1, ev_a2),
            audit_transitions=(tr_a1, tr_a2, tr_a3),
            audit_annotator_id="annotator_02",
            audit_lexical_target="AC",
            revisions=revisions,
        )

        consensus = service.evaluate_consensus(seq_p, seq_a, frames_p, frames_a)
        assert consensus.tiou_score > 0.90
        assert consensus.kappa_score > 0.90
        # Semantic agreement across (A, B) vs (A, C) is 1/2 = 0.50
        assert consensus.semantic_agreement_score == 0.50
        assert consensus.semantic_disagreements_count == 1
        assert any(
            d.disagreement_type == "SEMANTIC_LABEL_MISMATCH" for d in consensus.disagreements
        )

    def test_consensus_arbitration_resolution(self, tmp_path: Path) -> None:
        """Arbitration resolves dual-pass discrepancy and creates arbitrated sequence."""
        repo = FileSystemAnnotationRepository(root_dir=tmp_path)
        service = SemanticAnnotationService(repository=repo)
        cid = "C-S001-SES03-CLIP001"
        events, transitions = _build_test_events(cid)

        seq_p, _ = service.create_primary_annotation(
            clip_id=cid,
            signer_id="C-S001",
            session_id="SES03",
            video_sha256="c" * 64,
            total_frames=50,
            nominal_fps=30.0,
            sign_events=events,
            transitions=transitions,
            lexical_target="AB",
        )

        seq_a, _ = service.create_audit_annotation(
            primary_seq=seq_p,
            audit_sign_events=events,
            audit_transitions=transitions,
            audit_annotator_id="annotator_02",
        )

        # Arbitrate confirming 'AB'
        arb_seq, arb_frames = service.arbitrate_consensus(
            primary_seq=seq_p,
            audit_seq=seq_a,
            arbitrated_sign_events=events,
            arbitrated_transitions=transitions,
            arbitrated_target="AB",
            arbitrator_id="lead_arbitrator",
            arbitration_rationale="Confirmed 'AB' against high-resolution reference replay",
        )

        assert arb_seq.provenance.audit_pass_stage == "ARBITRATED"
        assert arb_seq.provenance.primary_annotator_id == "lead_arbitrator"
        assert len(arb_seq.provenance.revisions) == 1
        assert arb_seq.provenance.revisions[0].new_state == "ARBITRATED_CONSENSUS"
        assert arb_seq.is_semantically_complete is True
        assert arb_seq.semantic_state == SemanticCompletenessState.VERIFIED_SEMANTIC_GROUND_TRUTH
