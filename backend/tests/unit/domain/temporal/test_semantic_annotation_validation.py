"""Unit tests for Stage 4 M8-F semantic annotation validation rules."""

from __future__ import annotations

import pytest

from asl_translator.domain.temporal.annotation_models import (
    UNASSIGNED_LABEL,
    UNVERIFIED_TARGET,
    AnnotationProvenance,
    SemanticCompletenessState,
    Tier2SignEvent,
    Tier3Transition,
    Tier4SequenceAnnotation,
    TransitionType,
)
from asl_translator.domain.temporal.annotation_validation import (
    validate_semantic_ground_truth,
    validate_sign_event,
    validate_signer_session_clip_hierarchy,
    validate_tier4_sequence_annotation,
)
from asl_translator.domain.temporal.errors import (
    AnnotationValidationError,
    DuplicateEventIdError,
    InvalidSignerSessionClipHierarchyError,
    SemanticGroundTruthError,
    SignerSequestrationError,
    UnverifiedLexicalTargetError,
)


def _make_provenance(clip_id: str = "C-S001-SES03-CLIP001") -> AnnotationProvenance:
    return AnnotationProvenance(
        schema_version="1.2.0",
        created_at_utc="2026-09-20T12:00:00Z",
        primary_annotator_id="annotator_01",
        audit_pass_stage="PRIMARY",
        source_clip_id=clip_id,
        source_clip_sha256="a" * 64,
        git_commit_sha="db2f721c55e3a9c405d065970cd80dafe82dfa90",
    )


def _make_valid_sequence(
    clip_id: str = "C-S001-SES03-CLIP001",
    signer_id: str = "C-S001",
    session_id: str = "SES03",
    label1: str = "A",
    label2: str = "B",
    lexical_target: str = "AB",
) -> Tier4SequenceAnnotation:
    ev1 = Tier2SignEvent("s1", clip_id, label1, 10, 20, 333.3, 666.7, 333.4)
    ev2 = Tier2SignEvent("s2", clip_id, label2, 30, 40, 1000.0, 1333.3, 333.3)
    tr_entry = Tier3Transition(
        "t1",
        clip_id,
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
        clip_id,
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
        clip_id,
        41,
        45,
        1366.7,
        1500.0,
        133.3,
        preceding_sign_id="s2",
        transition_type=TransitionType.EXIT_TO_REST,
    )

    return Tier4SequenceAnnotation(
        sequence_id=clip_id,
        clip_id=clip_id,
        signer_id=signer_id,
        session_id=session_id,
        total_frames=50,
        total_duration_ms=1666.7,
        nominal_fps=30.0,
        video_sha256="a" * 64,
        lexical_target=lexical_target,
        ordered_sign_ids=("s1", "s2"),
        ordered_sign_labels=(label1, label2),
        provenance=_make_provenance(clip_id),
        sign_events=(ev1, ev2),
        transitions=(tr_entry, tr_inter, tr_exit),
    )


class TestSemanticAnnotationValidation:
    """Test suite for semantic validation, duplicate checks, and hierarchy invariants."""

    def test_duplicate_sign_event_id_rejection(self) -> None:
        """Duplicate sign event IDs must raise DuplicateEventIdError."""
        cid = "C-S001-SES03-CLIP001"
        ev1 = Tier2SignEvent("s1", cid, "A", 10, 20, 333.3, 666.7, 333.4)
        ev2 = Tier2SignEvent("s1", cid, "B", 30, 40, 1000.0, 1333.3, 333.3)  # Duplicate ID "s1"
        seq = Tier4SequenceAnnotation(
            sequence_id=cid,
            clip_id=cid,
            signer_id="C-S001",
            session_id="SES03",
            total_frames=50,
            total_duration_ms=1666.7,
            nominal_fps=30.0,
            video_sha256="a" * 64,
            lexical_target="AB",
            ordered_sign_ids=("s1", "s1"),
            ordered_sign_labels=("A", "B"),
            provenance=_make_provenance(cid),
            sign_events=(ev1, ev2),
            transitions=(),
        )
        with pytest.raises(DuplicateEventIdError, match="Duplicate event ID 's1' detected"):
            validate_tier4_sequence_annotation(seq)

    def test_duplicate_transition_event_id_rejection(self) -> None:
        """Duplicate transition IDs must raise DuplicateEventIdError."""
        cid = "C-S001-SES03-CLIP001"
        ev1 = Tier2SignEvent("s1", cid, "A", 10, 20, 333.3, 666.7, 333.4)
        tr1 = Tier3Transition(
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
        tr2 = Tier3Transition(
            "t1",
            cid,
            21,
            25,
            700.0,
            833.3,
            133.3,
            preceding_sign_id="s1",
            transition_type=TransitionType.EXIT_TO_REST,
        )  # Duplicate "t1"
        seq = Tier4SequenceAnnotation(
            sequence_id=cid,
            clip_id=cid,
            signer_id="C-S001",
            session_id="SES03",
            total_frames=50,
            total_duration_ms=1666.7,
            nominal_fps=30.0,
            video_sha256="a" * 64,
            lexical_target="A",
            ordered_sign_ids=("s1",),
            ordered_sign_labels=("A",),
            provenance=_make_provenance(cid),
            sign_events=(ev1,),
            transitions=(tr1, tr2),
        )
        with pytest.raises(DuplicateEventIdError, match="Duplicate event ID 't1' detected"):
            validate_tier4_sequence_annotation(seq)

    def test_signer_d_sequestration_rejection(self) -> None:
        """Signer D or any alias raises SignerSequestrationError."""
        with pytest.raises(SignerSequestrationError):
            validate_signer_session_clip_hierarchy("Signer_D", "SES03", "C-S001-SES03-CLIP001")

        with pytest.raises(SignerSequestrationError):
            validate_signer_session_clip_hierarchy("D", "SES03", "C-S001-SES03-CLIP001")

        with pytest.raises(SignerSequestrationError):
            validate_signer_session_clip_hierarchy("C-SD", "SES03", "C-S001-SES03-CLIP001")

    def test_signer_session_clip_hierarchy_mismatch(self) -> None:
        """Session or signer mismatch in clip_id raises InvalidSignerSessionClipHierarchyError."""
        # Session mismatch: clip has SES03, but session_id is SES01
        with pytest.raises(
            InvalidSignerSessionClipHierarchyError, match="Session ID 'SES01' does not match"
        ):
            validate_signer_session_clip_hierarchy("C-S001", "SES01", "C-S001-SES03-CLIP001")

        # Signer mismatch: clip has S001, but signer_id is C-S002
        with pytest.raises(
            InvalidSignerSessionClipHierarchyError, match="Signer ID 'C-S002' does not match"
        ):
            validate_signer_session_clip_hierarchy("C-S002", "SES03", "C-S001-SES03-CLIP001")

    def test_validate_semantic_ground_truth_verified(self) -> None:
        """Fully labeled valid sequence returns verified semantic ground truth."""
        seq = _make_valid_sequence(label1="A", label2="B", lexical_target="AB")
        res = validate_semantic_ground_truth(seq, allow_unassigned=False)
        assert res.is_verified_ground_truth is True
        assert res.semantic_state == SemanticCompletenessState.VERIFIED_SEMANTIC_GROUND_TRUTH
        assert res.verified_events_count == 2
        assert res.unassigned_events_count == 0
        assert len(res.issues) == 0

    def test_validate_semantic_ground_truth_with_unassigned_fails_closed(self) -> None:
        """UNASSIGNED labels raise SemanticGroundTruthError when allow_unassigned=False."""
        seq = _make_valid_sequence(
            label1="A", label2=UNASSIGNED_LABEL, lexical_target=UNVERIFIED_TARGET
        )
        with pytest.raises(SemanticGroundTruthError, match="retains '\\[UNASSIGNED\\]'"):
            validate_semantic_ground_truth(seq, allow_unassigned=False)

    def test_validate_semantic_ground_truth_with_unverified_target_fails_closed(self) -> None:
        """UNVERIFIED_TARGET raises UnverifiedLexicalTargetError when allow_unassigned=False."""
        seq = _make_valid_sequence(label1="A", label2="B", lexical_target=UNVERIFIED_TARGET)
        with pytest.raises(UnverifiedLexicalTargetError, match="retains lexical target"):
            validate_semantic_ground_truth(seq, allow_unassigned=False)

    def test_validate_semantic_ground_truth_allows_unassigned_when_flagged(self) -> None:
        """When allow_unassigned=True, placeholders are permitted for pilot review."""
        seq = _make_valid_sequence(
            label1=UNASSIGNED_LABEL, label2=UNASSIGNED_LABEL, lexical_target=UNVERIFIED_TARGET
        )
        res = validate_semantic_ground_truth(seq, allow_unassigned=True)
        assert res.is_verified_ground_truth is False
        assert res.semantic_state == SemanticCompletenessState.UNASSIGNED_PILOT
        assert res.unassigned_events_count == 2
        assert res.verified_events_count == 0

    def test_hold_duration_non_negative_invariant(self) -> None:
        """Hold duration must be non-negative; short holds (< 100ms) are valid."""
        # Hold duration 40ms (< 100ms) is allowed
        ev_short = Tier2SignEvent("s1", "C-S001-SES03-CLIP001", "A", 10, 15, 333.3, 500.0, 40.0)
        validate_sign_event(ev_short)  # Should not raise

        # Negative hold duration must raise AnnotationValidationError
        ev_neg = Tier2SignEvent("s1", "C-S001-SES03-CLIP001", "A", 10, 15, 333.3, 500.0, -10.0)
        with pytest.raises(
            AnnotationValidationError, match="hold_duration_ms must be non-negative"
        ):
            validate_sign_event(ev_neg)
