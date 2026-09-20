"""Unit tests for Stage 4 M8-F DatasetCDispositionService."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pytest

from asl_translator.application.services.dataset_c_disposition_service import (
    GOVERNANCE_ADMISSION_AUTH_TOKEN,
    LABEL_SES01_PROPOSAL,
    LABEL_SES02_PROPOSAL,
    LABEL_SES03_PROPOSAL,
    DatasetCDispositionService,
)
from asl_translator.domain.temporal.annotation_models import (
    DispositionStatus,
    ExternalGovernanceAuthorization,
)
from asl_translator.domain.temporal.errors import UnauthorizedAdmissionMutationError


class TestDatasetCDispositionService:
    """Test suite for disposition proposal generation and decoupled governance safety-locking."""

    def test_canonical_manifest_integrity_verification(self) -> None:
        """Manifest integrity check verifies the canonical bit-for-bit SHA-256."""
        service = DatasetCDispositionService()
        current_sha = hashlib.sha256(service.manifest_path.read_bytes()).hexdigest()
        assert service.verify_manifest_integrity(current_sha) is True
        assert service.verify_manifest_integrity("f" * 64) is False

    def test_generate_session_proposals_adheres_to_empirical_findings(self) -> None:
        """Session proposals classify SES01=quarantined, SES02=rejected, SES03=candidate."""
        service = DatasetCDispositionService()
        proposals = service.generate_session_proposals()

        assert len(proposals) == 3
        prop_map = {p.target_id: p for p in proposals}

        assert prop_map["SES01"].proposed_status == DispositionStatus.QUARANTINED.value
        assert prop_map["SES01"].proposal_label == LABEL_SES01_PROPOSAL
        assert "40-50% hand loss" in prop_map["SES01"].rationale

        assert prop_map["SES02"].proposed_status == DispositionStatus.REJECTED.value
        assert prop_map["SES02"].proposal_label == LABEL_SES02_PROPOSAL
        assert "640x480" in prop_map["SES02"].rationale

        assert prop_map["SES03"].proposed_status == DispositionStatus.CANDIDATE.value
        assert prop_map["SES03"].proposal_label == LABEL_SES03_PROPOSAL
        assert "multi-tier annotation pilot complete" in prop_map["SES03"].rationale

        # All proposals are strictly non-authoritative recommendations requiring external governance
        assert all(p.is_authoritative is False for p in proposals)
        assert all(p.requires_authorization is True for p in proposals)
        assert all(p.applied is False for p in proposals)

    def test_proposal_generation_never_mutates_manifest(self) -> None:
        """Generating proposals must leave the manifest bit-for-bit unchanged."""
        service = DatasetCDispositionService()
        before_bytes = service.manifest_path.read_bytes()
        _ = service.generate_all_proposals()
        after_bytes = service.manifest_path.read_bytes()
        assert before_bytes == after_bytes

    def test_apply_disposition_safety_lock_rejects_unauthorized_mutation(self) -> None:
        """Attempting mutation without valid external auth raises mutation error."""
        service = DatasetCDispositionService()
        proposals = service.generate_session_proposals()
        ses01_prop = proposals[0]

        # Missing authorization record (None or proposal alone)
        with pytest.raises(
            UnauthorizedAdmissionMutationError,
            match="ExternalGovernanceAuthorization record is required",
        ):
            service.apply_authorized_disposition(
                proposal=ses01_prop,
                authorization=None,  # type: ignore[arg-type]
            )

        # Empty token
        auth_empty_tok = ExternalGovernanceAuthorization(
            authorization_token="",
            approver_id="qa_lead",
            approval_reference="STAGE4-GOV-M8-REF-001",
            evidence_document="docs/STAGE_04_M8E_DATASET_C_GOVERNANCE_RESOLUTION_AND_EXPANSION_PLAN.md",
            issued_at_utc="2026-09-20T12:00:00Z",
        )
        with pytest.raises(
            UnauthorizedAdmissionMutationError, match="governance authorization token is missing"
        ):
            service.apply_authorized_disposition(
                proposal=ses01_prop,
                authorization=auth_empty_tok,
            )

        # Invalid token
        auth_invalid_tok = ExternalGovernanceAuthorization(
            authorization_token="MOCK_INVALID_TOKEN",
            approver_id="qa_lead",
            approval_reference="STAGE4-GOV-M8-REF-001",
            evidence_document="docs/STAGE_04_M8E_DATASET_C_GOVERNANCE_RESOLUTION_AND_EXPANSION_PLAN.md",
            issued_at_utc="2026-09-20T12:00:00Z",
        )
        with pytest.raises(
            UnauthorizedAdmissionMutationError, match="governance authorization token is missing"
        ):
            service.apply_authorized_disposition(
                proposal=ses01_prop,
                authorization=auth_invalid_tok,
            )

        # Valid token but empty approver_id
        auth_empty_approver = ExternalGovernanceAuthorization(
            authorization_token=GOVERNANCE_ADMISSION_AUTH_TOKEN,
            approver_id="",
            approval_reference="STAGE4-GOV-M8-REF-001",
            evidence_document="docs/STAGE_04_M8E_DATASET_C_GOVERNANCE_RESOLUTION_AND_EXPANSION_PLAN.md",
            issued_at_utc="2026-09-20T12:00:00Z",
        )
        with pytest.raises(UnauthorizedAdmissionMutationError, match="Approver ID cannot be empty"):
            service.apply_authorized_disposition(
                proposal=ses01_prop,
                authorization=auth_empty_approver,
            )

        # Valid token but missing approval reference
        auth_empty_ref = ExternalGovernanceAuthorization(
            authorization_token=GOVERNANCE_ADMISSION_AUTH_TOKEN,
            approver_id="governance_lead_01",
            approval_reference="",
            evidence_document="docs/STAGE_04_M8E_DATASET_C_GOVERNANCE_RESOLUTION_AND_EXPANSION_PLAN.md",
            issued_at_utc="2026-09-20T12:00:00Z",
        )
        with pytest.raises(
            UnauthorizedAdmissionMutationError, match="Missing formal governance approval reference"
        ):
            service.apply_authorized_disposition(
                proposal=ses01_prop,
                authorization=auth_empty_ref,
            )

        # Valid token but missing evidence document
        auth_empty_doc = ExternalGovernanceAuthorization(
            authorization_token=GOVERNANCE_ADMISSION_AUTH_TOKEN,
            approver_id="governance_lead_01",
            approval_reference="STAGE4-GOV-M8-REF-001",
            evidence_document="",
            issued_at_utc="2026-09-20T12:00:00Z",
        )
        with pytest.raises(
            UnauthorizedAdmissionMutationError, match="Missing evidence document reference"
        ):
            service.apply_authorized_disposition(
                proposal=ses01_prop,
                authorization=auth_empty_doc,
            )

    def test_apply_disposition_succeeds_on_isolated_manifest_with_token(
        self, tmp_path: Path
    ) -> None:
        """With formal external authorization record, isolated manifest copy updates correctly."""
        # Create a mock manifest copy
        mock_manifest_path = tmp_path / "mock_manifest.json"
        mock_data = {
            "admission_status": "PENDING_ADMISSION",
            "clips": [
                {
                    "clip_id": "C-S001-SES01-CLIP001",
                    "session_id": "SES01",
                    "admission_status": "pending",
                },
                {
                    "clip_id": "C-S001-SES03-CLIP001",
                    "session_id": "SES03",
                    "admission_status": "pending",
                },
            ],
        }
        mock_manifest_path.write_text(json.dumps(mock_data, indent=2), encoding="utf-8")

        service = DatasetCDispositionService(manifest_path=mock_manifest_path)
        proposals = service.generate_session_proposals(mock_data)
        ses01_prop = proposals[0]

        valid_auth = ExternalGovernanceAuthorization(
            authorization_token=GOVERNANCE_ADMISSION_AUTH_TOKEN,
            approver_id="governance_lead_01",
            approval_reference="STAGE4-GOV-M8-REF-001",
            evidence_document="docs/STAGE_04_M8E_DATASET_C_GOVERNANCE_RESOLUTION_AND_EXPANSION_PLAN.md",
            issued_at_utc="2026-09-20T12:00:00Z",
        )

        applied_prop = service.apply_authorized_disposition(
            proposal=ses01_prop,
            authorization=valid_auth,
            target_manifest_path=mock_manifest_path,
        )

        assert applied_prop.applied is True
        assert applied_prop.is_authoritative is True
        assert applied_prop.authorized_by == "governance_lead_01"
        assert applied_prop.current_status == "quarantined"

        # Check mutated mock file
        updated_data = json.loads(mock_manifest_path.read_text(encoding="utf-8"))
        assert updated_data["clips"][0]["admission_status"] == "quarantined"
        assert updated_data["clips"][1]["admission_status"] == "pending"

        # Re-applying already applied proposal must fail closed
        with pytest.raises(UnauthorizedAdmissionMutationError, match="already been applied"):
            service.apply_authorized_disposition(
                proposal=applied_prop,
                authorization=valid_auth,
                target_manifest_path=mock_manifest_path,
            )
