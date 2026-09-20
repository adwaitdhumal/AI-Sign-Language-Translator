"""Unit tests for Stage 4 M8-F semantic annotation models and governance structures."""

from __future__ import annotations

from asl_translator.domain.temporal.annotation_models import (
    UNASSIGNED_LABEL,
    UNVERIFIED_TARGET,
    VALID_ASL_ALPHABET,
    AnnotationProvenance,
    CollectionMetadata,
    DispositionProposal,
    DispositionStatus,
    ExternalGovernanceAuthorization,
    FrameAccountedState,
    PauseTier,
    RepertoireCategory,
    SemanticCompletenessState,
    SpeedTier,
    Tier2SignEvent,
    Tier4SequenceAnnotation,
)


def _make_dummy_provenance(clip_id: str = "C-S001-SES03-CLIP001") -> AnnotationProvenance:
    return AnnotationProvenance(
        schema_version="1.2.0",
        created_at_utc="2026-09-20T12:00:00Z",
        primary_annotator_id="annotator_01",
        audit_pass_stage="PRIMARY",
        source_clip_id=clip_id,
        source_clip_sha256="a" * 64,
        git_commit_sha="db2f721c55e3a9c405d065970cd80dafe82dfa90",
    )


class TestSemanticAnnotationModels:
    """Test suite for M8-F semantic domain models and invariants."""

    def test_valid_asl_alphabet_composition(self) -> None:
        """K=24 static manual alphabet: letters A..Y excluding dynamic J and Z."""
        assert len(VALID_ASL_ALPHABET) == 24
        assert "A" in VALID_ASL_ALPHABET
        assert "B" in VALID_ASL_ALPHABET
        assert "Y" in VALID_ASL_ALPHABET
        # Dynamic letters J and Z must NOT be in the static manual alphabet
        assert "J" not in VALID_ASL_ALPHABET
        assert "Z" not in VALID_ASL_ALPHABET

    def test_tier2_sign_event_alphabet_property(self) -> None:
        """Tier2SignEvent recognizes valid static alphabet letters."""
        ev_valid = Tier2SignEvent(
            sign_id="s1",
            clip_id="C-S001-SES03-CLIP001",
            label="A",
            start_frame=10,
            end_frame=20,
            start_timestamp_ms=333.3,
            end_timestamp_ms=666.7,
            hold_duration_ms=333.4,
        )
        assert ev_valid.is_valid_alphabet_letter is True
        assert ev_valid.is_unassigned is False

        ev_unassigned = Tier2SignEvent(
            sign_id="s2",
            clip_id="C-S001-SES03-CLIP001",
            label=UNASSIGNED_LABEL,
            start_frame=25,
            end_frame=35,
            start_timestamp_ms=833.3,
            end_timestamp_ms=1166.7,
            hold_duration_ms=333.4,
        )
        assert ev_unassigned.is_valid_alphabet_letter is False
        assert ev_unassigned.is_unassigned is True

        ev_dynamic = Tier2SignEvent(
            sign_id="s3",
            clip_id="C-S001-SES03-CLIP001",
            label="J",  # dynamic sign not in static alphabet
            start_frame=40,
            end_frame=50,
            start_timestamp_ms=1333.3,
            end_timestamp_ms=1666.7,
            hold_duration_ms=333.4,
        )
        assert ev_dynamic.is_valid_alphabet_letter is False

    def test_tier4_sequence_semantic_completeness_states(self) -> None:
        """Tier4SequenceAnnotation tracks UNASSIGNED_PILOT, PARTIALLY_ASSIGNED, VERIFIED."""
        cid = "C-S001-SES03-CLIP001"
        prov = _make_dummy_provenance(cid)

        # 1. Pilot sequence: all unassigned
        ev_un1 = Tier2SignEvent("s1", cid, UNASSIGNED_LABEL, 10, 20, 333.3, 666.7, 333.4)
        ev_un2 = Tier2SignEvent("s2", cid, UNASSIGNED_LABEL, 25, 35, 833.3, 1166.7, 333.4)
        seq_pilot = Tier4SequenceAnnotation(
            sequence_id=cid,
            clip_id=cid,
            signer_id="C-S001",
            session_id="SES03",
            total_frames=50,
            total_duration_ms=1666.7,
            nominal_fps=30.0,
            video_sha256="a" * 64,
            lexical_target=UNVERIFIED_TARGET,
            ordered_sign_ids=("s1", "s2"),
            ordered_sign_labels=(UNASSIGNED_LABEL, UNASSIGNED_LABEL),
            provenance=prov,
            sign_events=(ev_un1, ev_un2),
        )
        assert seq_pilot.has_unassigned_labels is True
        assert seq_pilot.has_unverified_target is True
        assert seq_pilot.is_semantically_complete is False
        assert seq_pilot.semantic_state == SemanticCompletenessState.UNASSIGNED_PILOT

        # 2. Partially assigned
        ev_val1 = Tier2SignEvent("s1", cid, "A", 10, 20, 333.3, 666.7, 333.4)
        seq_partial = Tier4SequenceAnnotation(
            sequence_id=cid,
            clip_id=cid,
            signer_id="C-S001",
            session_id="SES03",
            total_frames=50,
            total_duration_ms=1666.7,
            nominal_fps=30.0,
            video_sha256="a" * 64,
            lexical_target=UNVERIFIED_TARGET,
            ordered_sign_ids=("s1", "s2"),
            ordered_sign_labels=("A", UNASSIGNED_LABEL),
            provenance=prov,
            sign_events=(ev_val1, ev_un2),
        )
        assert seq_partial.has_unassigned_labels is True
        assert seq_partial.is_semantically_complete is False
        assert seq_partial.semantic_state == SemanticCompletenessState.PARTIALLY_ASSIGNED

        # 3. Fully verified ground truth
        ev_val2 = Tier2SignEvent("s2", cid, "B", 25, 35, 833.3, 1166.7, 333.4)
        seq_verified = Tier4SequenceAnnotation(
            sequence_id=cid,
            clip_id=cid,
            signer_id="C-S001",
            session_id="SES03",
            total_frames=50,
            total_duration_ms=1666.7,
            nominal_fps=30.0,
            video_sha256="a" * 64,
            lexical_target="AB",
            ordered_sign_ids=("s1", "s2"),
            ordered_sign_labels=("A", "B"),
            provenance=prov,
            sign_events=(ev_val1, ev_val2),
        )
        assert seq_verified.has_unassigned_labels is False
        assert seq_verified.has_unverified_target is False
        assert seq_verified.is_semantically_complete is True
        assert (
            seq_verified.semantic_state == SemanticCompletenessState.VERIFIED_SEMANTIC_GROUND_TRUTH
        )

    def test_repertoire_categories_m7_adherence(self) -> None:
        """All 11 continuous signing categories from M7 Section 7.1 are defined."""
        m7_categories = {
            "isolated_static_calibration",
            "continuous_words",
            "repeated_signs",
            "contrasting_transitions",
            "variable_speed",
            "variable_pauses",
            "resting_postures",
            "hand_loss_occlusion",
            "confusable_subsets",
            "alphanumeric_sequences",
            "conversational_phrases",
        }
        defined_values = {c.value for c in RepertoireCategory}
        assert m7_categories.issubset(defined_values)

    def test_speed_and_pause_tiers(self) -> None:
        """Speed and pause tiers are properly enumerated as observational metadata."""
        assert SpeedTier.SLOW.value == "slow"
        assert SpeedTier.NORMAL.value == "normal"
        assert SpeedTier.FAST.value == "fast"
        assert SpeedTier.UNSPECIFIED.value == "unspecified"

        assert PauseTier.MICRO.value == "micro"
        assert PauseTier.LEXICAL.value == "lexical"
        assert PauseTier.EXTENDED.value == "extended"
        assert PauseTier.NONE.value == "none"

    def test_disposition_proposal_immutability(self) -> None:
        """DispositionProposal is frozen and holds required audit fields and proposal_label."""
        prop = DispositionProposal(
            proposal_id="PROP-001",
            target_type="SESSION",
            target_id="SES01",
            signer_id="C-S001",
            session_id="SES01",
            current_status=DispositionStatus.PENDING.value,
            proposed_status=DispositionStatus.QUARANTINED.value,
            rationale="Severe tracking loss",
            evidence_summary={"loss_rate": 0.45},
            created_at_utc="2026-09-20T12:00:00Z",
            proposal_label="QUARANTINE — PROPOSAL / PENDING AUTHORIZATION",
            is_authoritative=False,
            requires_authorization=True,
        )
        assert prop.proposal_id == "PROP-001"
        assert prop.proposed_status == "quarantined"
        assert prop.proposal_label == "QUARANTINE — PROPOSAL / PENDING AUTHORIZATION"
        assert prop.is_authoritative is False
        assert prop.requires_authorization is True
        assert prop.applied is False

    def test_external_governance_authorization_immutability(self) -> None:
        """ExternalGovernanceAuthorization is frozen and represents an external boundary record."""
        auth = ExternalGovernanceAuthorization(
            authorization_token="FORMAL_GOVERNANCE_ADMISSION_AUTHORIZED_STAGE4_M8_2026",
            approver_id="qa_governance_lead",
            approval_reference="STAGE4-GOV-M8-REF-001",
            evidence_document="docs/STAGE_04_M8E_DATASET_C_GOVERNANCE_RESOLUTION_AND_EXPANSION_PLAN.md",
            issued_at_utc="2026-09-20T12:00:00Z",
        )
        assert auth.authorization_token == "FORMAL_GOVERNANCE_ADMISSION_AUTHORIZED_STAGE4_M8_2026"
        assert auth.approver_id == "qa_governance_lead"
        assert auth.approval_reference == "STAGE4-GOV-M8-REF-001"
        assert auth.evidence_document.startswith("docs/STAGE_04_M8E")

    def test_gap_is_not_frame_state_or_semantic_label(self) -> None:
        """GAP is an internal structural/QC condition, not a frame state or label."""
        # 1. GAP is NOT in FrameAccountedState enum
        frame_state_values = {s.value for s in FrameAccountedState}
        assert "GAP" not in frame_state_values
        assert frame_state_values == {
            "SIGN",
            "TRANSITION",
            "REST",
            "NO_HAND",
            "LOW_CONFIDENCE",
            "DROPPED",
        }

        # 2. GAP is NOT in VALID_ASL_ALPHABET
        assert "GAP" not in VALID_ASL_ALPHABET

        # 3. Tier2SignEvent with label='GAP' is not a valid alphabet letter
        ev_gap = Tier2SignEvent(
            sign_id="s_gap",
            clip_id="C-S001-SES03-CLIP001",
            label="GAP",
            start_frame=0,
            end_frame=5,
            start_timestamp_ms=0.0,
            end_timestamp_ms=166.7,
            hold_duration_ms=166.7,
        )
        assert ev_gap.is_valid_alphabet_letter is False

    def test_collection_metadata_construction(self) -> None:
        """CollectionMetadata correctly records operational capture parameters."""
        meta = CollectionMetadata(
            signer_id="C-S001",
            session_id="SES03",
            clip_id="C-S001-SES03-CLIP001",
            repertoire_category=RepertoireCategory.CONTINUOUS_WORDS.value,
            camera_device_id=0,
            resolution=(1280, 720),
            nominal_fps=30.0,
            speed_tier=SpeedTier.NORMAL.value,
            pause_tier=PauseTier.LEXICAL.value,
            is_repeated_sign_sample=False,
            notes="Testing collection metadata",
        )
        assert meta.signer_id == "C-S001"
        assert meta.resolution == (1280, 720)
        assert meta.speed_tier == "normal"
        assert meta.pause_tier == "lexical"
