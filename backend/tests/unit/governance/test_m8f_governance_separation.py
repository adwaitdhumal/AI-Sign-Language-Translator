"""Governance separation tests for Stage 4 M8-F.

Verifies strict milestone boundaries and governance invariants:
1. QC PASS != DATASET ADMISSION: Passing QC or pilot calibration does not admit Dataset C.
2. ANNOTATION COMPLETE != SEMANTIC GROUND TRUTH: Structural completeness != ground truth.
3. DISPOSITION PROPOSAL != MANIFEST MUTATION: Proposal generation does not alter dataset manifests.
4. SIGNER D SEQUESTRATION: Signer D is strictly sequestered from Dataset C.
5. PROVISIONAL vs FROZEN: Consensus thresholds are calibration references, NOT production gates.
6. NO UNAPPROVED FROZEN GATES: Short hold durations (< 100ms) are structurally valid.
7. STATIC ALPHABET INTEGRITY: Static alphabet is strictly K=24 (excluding J and Z).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pytest

from asl_translator.application.services.collection_workflow_service import (
    CollectionWorkflowService,
)
from asl_translator.application.services.dataset_c_disposition_service import (
    DEFAULT_MANIFEST_PATH,
    GOVERNANCE_ADMISSION_AUTH_TOKEN,
    LABEL_SES01_PROPOSAL,
    LABEL_SES02_PROPOSAL,
    LABEL_SES03_PROPOSAL,
    DatasetCDispositionService,
)
from asl_translator.application.services.pilot_annotation_service import (
    PilotAnnotationService,
)
from asl_translator.domain.temporal.annotation_models import (
    UNASSIGNED_LABEL,
    UNVERIFIED_TARGET,
    VALID_ASL_ALPHABET,
    AnnotationProvenance,
    ExternalGovernanceAuthorization,
    FrameAccountedState,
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
from asl_translator.domain.temporal.consensus import evaluate_dual_pass_agreement
from asl_translator.domain.temporal.errors import (
    SemanticGroundTruthError,
    SignerSequestrationError,
    UnauthorizedAdmissionMutationError,
)


class TestM8FGovernanceSeparation:
    """Test suite ensuring absolute separation between QC, annotation, and admission."""

    def test_qc_pass_does_not_admit_dataset_c(self) -> None:
        """INVARIANT: Passing QC or pilot annotation does NOT admit Dataset C."""
        manifest_path = Path(DEFAULT_MANIFEST_PATH)
        assert manifest_path.exists()

        data = json.loads(manifest_path.read_text(encoding="utf-8"))

        # Top-level admission status must remain strictly unadmitted
        top_admission = data.get("admission_status")
        assert top_admission != "ADMITTED"
        assert top_admission == "PENDING_ADMISSION"

        # Valid non-admitted states for clips: 'pending', 'quarantined', 'rejected'
        # Crucially: no clip may be 'admitted'
        valid_non_admitted_statuses = {"pending", "quarantined", "rejected"}
        for clip in data.get("clips", []):
            clip_status = clip.get("admission_status")
            assert clip_status != "admitted", (
                f"Clip {clip.get('clip_id')} has admission_status='{clip_status}' "
                "which violates the unadmitted invariant."
            )
            assert clip_status in valid_non_admitted_statuses, (
                f"Clip {clip.get('clip_id')} has unexpected status '{clip_status}'."
            )

    def test_annotation_complete_is_not_semantic_ground_truth(self) -> None:
        """INVARIANT: Structural validity does NOT equal verified semantic ground truth."""
        cid = "C-S001-SES03-CLIP001"
        prov = AnnotationProvenance(
            schema_version="1.2.0",
            created_at_utc="2026-09-20T12:00:00Z",
            primary_annotator_id="annotator_01",
            audit_pass_stage="PRIMARY",
            source_clip_id=cid,
            source_clip_sha256="a" * 64,
            git_commit_sha="db2f721c55e3a9c405d065970cd80dafe82dfa90",
        )

        ev1 = Tier2SignEvent("s1", cid, UNASSIGNED_LABEL, 10, 20, 333.3, 666.7, 333.4)
        ev2 = Tier2SignEvent("s2", cid, UNASSIGNED_LABEL, 30, 40, 1000.0, 1333.3, 333.3)
        tr = Tier3Transition(
            "t1",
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

        seq = Tier4SequenceAnnotation(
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
            sign_events=(ev1, ev2),
            transitions=(tr,),
        )

        # 1. Sequence is structurally valid under multi-tier rules
        validate_tier4_sequence_annotation(seq)

        # 2. But sequence is NOT verified semantic ground truth
        assert seq.is_semantically_complete is False
        assert seq.semantic_state == SemanticCompletenessState.UNASSIGNED_PILOT

        sem_val = validate_semantic_ground_truth(seq, allow_unassigned=True)
        assert sem_val.is_verified_ground_truth is False

        # 3. If evaluated in a mode requiring verified ground truth, must fail closed
        with pytest.raises(SemanticGroundTruthError):
            validate_semantic_ground_truth(seq, allow_unassigned=False)

    def test_disposition_proposal_does_not_mutate_manifest(self) -> None:
        """INVARIANT: Generating disposition proposals does NOT mutate manifest."""
        service = DatasetCDispositionService()
        manifest_file = Path(DEFAULT_MANIFEST_PATH)
        initial_bytes = manifest_file.read_bytes()
        initial_hash = hashlib.sha256(initial_bytes).hexdigest()

        # Generate proposals
        proposals = service.generate_all_proposals()
        assert len(proposals) > 0

        # Verify manifest remains bit-for-bit unchanged
        post_bytes = manifest_file.read_bytes()
        post_hash = hashlib.sha256(post_bytes).hexdigest()
        assert post_bytes == initial_bytes
        assert post_hash == initial_hash

    def test_signer_d_strict_sequestration_in_manifest_and_code(self) -> None:
        """INVARIANT: Stage 3 sealed Signer D is strictly sequestered from Dataset C."""
        manifest_path = Path(DEFAULT_MANIFEST_PATH)
        data = json.loads(manifest_path.read_text(encoding="utf-8"))

        for clip in data.get("clips", []):
            signer = clip.get("signer_id", "").upper()
            assert "D" not in signer or signer == "C-S001", (
                f"Signer D violation found in manifest clip: {clip.get('clip_id')}"
            )

        for session in data.get("sessions", []):
            assert "D" not in session.upper() or "SES" in session.upper()

        # Domain check must reject Signer D
        with pytest.raises(SignerSequestrationError):
            validate_signer_session_clip_hierarchy("Signer_D", "SES03", "C-S001-SES03-CLIP001")

    def test_consensus_thresholds_are_provisional_not_production_gates(self) -> None:
        """INVARIANT: tIoU and Kappa thresholds are provisional references, not blocking gates."""
        pilot_service = PilotAnnotationService()
        primary_map = pilot_service.build_primary_annotations()
        audit_map = pilot_service.build_audit_annotations()

        for cid in primary_map:
            p_seq, p_frames = primary_map[cid]
            a_seq, a_frames = audit_map[cid]
            consensus = evaluate_dual_pass_agreement(p_seq, a_seq, p_frames, a_frames)

            # Check flags
            assert consensus.is_production_gate is False
            assert consensus.tiou_status == "PROVISIONAL_UNDER_REVIEW"
            assert consensus.kappa_status == "PROVISIONAL_UNDER_REVIEW"
            assert consensus.semantic_kappa_status == "PROPOSED_UNVALIDATED"

    def test_k24_static_alphabet_strict_exclusion_of_dynamic_letters(self) -> None:
        """INVARIANT: ASL static manual alphabet is strictly K=24 (dynamic J, Z excluded)."""
        assert len(VALID_ASL_ALPHABET) == 24
        assert "J" not in VALID_ASL_ALPHABET
        assert "Z" not in VALID_ASL_ALPHABET

    def test_no_unapproved_100ms_hold_duration_gate(self) -> None:
        """INVARIANT: Short hold durations (< 100ms) are valid; no unapproved gate is enforced."""
        ev_short_hold = Tier2SignEvent(
            sign_id="s1",
            clip_id="C-S001-SES03-CLIP001",
            label="A",
            start_frame=10,
            end_frame=12,
            start_timestamp_ms=333.3,
            end_timestamp_ms=400.0,
            hold_duration_ms=66.7,  # Less than 100ms
        )
        # Validation must pass without error
        validate_sign_event(ev_short_hold)

    def test_disposition_proposals_are_non_authoritative_and_use_standard_wording(self) -> None:
        """INVARIANT: Proposals are non-authoritative recommendations with exact wording."""
        service = DatasetCDispositionService()
        session_props = service.generate_session_proposals()
        clip_props = service.generate_clip_proposals()

        all_props = session_props + clip_props
        # Every proposal MUST have is_authoritative=False, applied=False, requires_auth=True
        assert all(p.is_authoritative is False for p in all_props)
        assert all(p.applied is False for p in all_props)
        assert all(p.requires_authorization is True for p in all_props)

        # Exact standardized wording mandated by Senior Lead review
        prop_map = {p.target_id: p for p in session_props}
        assert prop_map["SES01"].proposal_label == LABEL_SES01_PROPOSAL
        assert prop_map["SES01"].proposal_label == "QUARANTINE — PROPOSAL / PENDING AUTHORIZATION"

        assert prop_map["SES02"].proposal_label == LABEL_SES02_PROPOSAL
        assert prop_map["SES02"].proposal_label == "REJECT — PROPOSAL / PENDING AUTHORIZATION"

        assert prop_map["SES03"].proposal_label == LABEL_SES03_PROPOSAL
        assert prop_map["SES03"].proposal_label == "CANDIDATE — PROPOSAL / PENDING ADMISSION REVIEW"

    def test_authorization_token_semantics_cannot_be_self_manufactured(
        self, tmp_path: Path
    ) -> None:
        """INVARIANT: Software tokens != approval; proposal != auth evidence != mutation."""
        service = DatasetCDispositionService()
        proposals = service.generate_session_proposals()
        ses01_prop = proposals[0]

        # 1. Proposal alone or missing auth object fails closed
        with pytest.raises(
            UnauthorizedAdmissionMutationError, match="ExternalGovernanceAuthorization"
        ):
            service.apply_authorized_disposition(
                proposal=ses01_prop,
                authorization=None,  # type: ignore[arg-type]
            )

        # 2. Incomplete or invalid authorization fails closed
        incomplete_auth = ExternalGovernanceAuthorization(
            authorization_token=GOVERNANCE_ADMISSION_AUTH_TOKEN,
            approver_id="qa_lead",
            approval_reference="",  # Missing formal reference
            evidence_document="docs/STAGE_04_M8E_DATASET_C_GOVERNANCE_RESOLUTION_AND_EXPANSION_PLAN.md",
            issued_at_utc="2026-09-20T12:00:00Z",
        )
        with pytest.raises(
            UnauthorizedAdmissionMutationError, match="Missing formal governance approval reference"
        ):
            service.apply_authorized_disposition(
                proposal=ses01_prop,
                authorization=incomplete_auth,
            )

        # 3. Canonical repository manifest remains untouched even if isolated test succeeds
        canonical_bytes_before = Path(DEFAULT_MANIFEST_PATH).read_bytes()
        mock_manifest = tmp_path / "test_manifest.json"
        mock_manifest.write_text(
            json.dumps({"admission_status": "pending", "clips": []}), encoding="utf-8"
        )
        valid_auth = ExternalGovernanceAuthorization(
            authorization_token=GOVERNANCE_ADMISSION_AUTH_TOKEN,
            approver_id="governance_lead_01",
            approval_reference="STAGE4-GOV-M8-REF-001",
            evidence_document="docs/STAGE_04_M8E_DATASET_C_GOVERNANCE_RESOLUTION_AND_EXPANSION_PLAN.md",
            issued_at_utc="2026-09-20T12:00:00Z",
        )
        applied = service.apply_authorized_disposition(
            proposal=ses01_prop,
            authorization=valid_auth,
            target_manifest_path=mock_manifest,
        )
        assert applied.applied is True
        assert applied.is_authoritative is True

        # Canonical repository manifest remains strictly untouched
        assert Path(DEFAULT_MANIFEST_PATH).read_bytes() == canonical_bytes_before

    def test_proposed_collection_targets_must_not_become_admission_gates(self) -> None:
        """INVARIANT: Proposed targets (1080p@60fps, 8 signers, 11 categories) do not block."""
        col_service = CollectionWorkflowService()
        audit = col_service.evaluate_expansion_planning_targets(
            unique_signers_count=1,
            sessions_count=1,
            categories_represented=["continuous_words"],
            semantic_kappa=0.65,
        )
        assert audit["is_admission_gate"] is False
        assert audit["status"] == "PROPOSED_PLANNING_TARGETS_NON_BLOCKING"
        for t_name, t_val in audit["targets"].items():
            assert t_val["blocking"] is False, f"Target {t_name} is marked blocking!"

    def test_gap_is_structural_diagnostic_never_semantic_ground_truth_or_frame_state(
        self,
    ) -> None:
        """INVARIANT: GAP is a structural/QC condition, not a frame state or label."""
        # 1. GAP is NOT a FrameAccountedState
        states = {s.value for s in FrameAccountedState}
        assert "GAP" not in states

        # 2. GAP is NOT in VALID_ASL_ALPHABET
        assert "GAP" not in VALID_ASL_ALPHABET

        # 3. An annotation sequence with label='GAP' fails closed as invalid semantic ground truth
        cid = "C-S001-SES03-CLIP001"
        prov = AnnotationProvenance(
            schema_version="1.2.0",
            created_at_utc="2026-09-20T12:00:00Z",
            primary_annotator_id="annotator_01",
            audit_pass_stage="PRIMARY",
            source_clip_id=cid,
            source_clip_sha256="a" * 64,
            git_commit_sha="db2f721c55e3a9c405d065970cd80dafe82dfa90",
        )
        ev_gap = Tier2SignEvent("s1", cid, "GAP", 10, 20, 333.3, 666.7, 333.4)
        seq_with_gap = Tier4SequenceAnnotation(
            sequence_id=cid,
            clip_id=cid,
            signer_id="C-S001",
            session_id="SES03",
            total_frames=30,
            total_duration_ms=1000.0,
            nominal_fps=30.0,
            video_sha256="a" * 64,
            lexical_target="GAP",
            ordered_sign_ids=("s1",),
            ordered_sign_labels=("GAP",),
            provenance=prov,
            sign_events=(ev_gap,),
        )
        with pytest.raises(SemanticGroundTruthError, match="invalid label 'GAP'"):
            validate_semantic_ground_truth(seq_with_gap, allow_unassigned=False)
