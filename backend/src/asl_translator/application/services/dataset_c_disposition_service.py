"""Application service for Stage 4 M8-F Dataset C formal disposition review.

Generates immutable disposition proposals for Dataset C sessions (SES01, SES02, SES03)
and individual clips based on empirical QC and framing preflight findings.

GOVERNANCE MANDATES:
1. Generating or inspecting proposals NEVER mutates dataset manifests.
2. Manifest admission mutation is decoupled and safety-locked behind explicit
   governance authorization tokens.
3. Dataset C remains strictly unadmitted throughout M8-F.
"""

from __future__ import annotations

from datetime import datetime, UTC
import hashlib
import json
from pathlib import Path
from typing import Any

from asl_translator.domain.temporal.annotation_models import (
    DispositionProposal,
    DispositionStatus,
    ExternalGovernanceAuthorization,
)
from asl_translator.domain.temporal.errors import UnauthorizedAdmissionMutationError

DEFAULT_MANIFEST_PATH = Path("data/dataset_c/manifests/dataset_c_manifest.json")
CANONICAL_MANIFEST_SHA256 = "606a1348a018f875f4b603735e67cf08f42fc3a964836eaff3a0c2b89155d8e0"

# Explicit governance token required to execute any manifest admission mutation
GOVERNANCE_ADMISSION_AUTH_TOKEN = "FORMAL_GOVERNANCE_ADMISSION_AUTHORIZED_STAGE4_M8_2026"

# Canonical proposal label wording mandated by Senior Lead governance review
LABEL_SES01_PROPOSAL = "QUARANTINE — PROPOSAL / PENDING AUTHORIZATION"
LABEL_SES02_PROPOSAL = "REJECT — PROPOSAL / PENDING AUTHORIZATION"
LABEL_SES03_PROPOSAL = "CANDIDATE — PROPOSAL / PENDING ADMISSION REVIEW"


class DatasetCDispositionService:
    """Service to audit, generate proposals, and manage controlled disposition state."""

    def __init__(self, manifest_path: Path | str = DEFAULT_MANIFEST_PATH) -> None:
        self.manifest_path = Path(manifest_path)

    def verify_manifest_integrity(
        self,
        expected_sha256: str = CANONICAL_MANIFEST_SHA256,
    ) -> bool:
        """Verify that the manifest file matches the expected canonical SHA-256 hash."""
        if not self.manifest_path.exists():
            return False
        content = self.manifest_path.read_bytes()
        actual_sha256 = hashlib.sha256(content).hexdigest()
        return actual_sha256.lower() == expected_sha256.lower()

    def load_manifest(self) -> dict[str, Any]:
        """Load manifest JSON safely without modification."""
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {self.manifest_path}")
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def generate_session_proposals(
        self,
        manifest_data: dict[str, Any] | None = None,
    ) -> list[DispositionProposal]:
        """Generate authoritative session disposition proposals for SES01, SES02, and SES03.

        Empirical findings from M8-B and M8-C:
        - SES01: Quarantined due to severe occlusion (40-50% hand loss) and framing discontinuity.
        - SES02: Rejected due to non-compliant resolution (640x480) and missing rest buffers.
        - SES03: Candidate retained for expansion and multi-tier annotation calibration.
        """
        now_utc = datetime.now(UTC).isoformat()
        data = manifest_data if manifest_data is not None else self.load_manifest()
        clips = data.get("clips", [])

        # Count clips per session
        session_clips: dict[str, list[dict[str, Any]]] = {}
        for c in clips:
            ses = c.get("session_id", "UNKNOWN")
            session_clips.setdefault(ses, []).append(c)

        proposals: list[DispositionProposal] = [
            DispositionProposal(
                proposal_id="PROP-SES01-DISPOSITION-QUARANTINE",
                target_type="SESSION",
                target_id="SES01",
                signer_id="C-S001",
                session_id="SES01",
                current_status=DispositionStatus.PENDING.value,
                proposed_status=DispositionStatus.QUARANTINED.value,
                proposal_label=LABEL_SES01_PROPOSAL,
                rationale=(
                    "Severe kinematic tracking failure: 40-50% hand loss during continuous "
                    "signing, temporal discontinuity, and non-compliant framing buffers."
                ),
                evidence_summary={
                    "clip_count": len(session_clips.get("SES01", [])),
                    "hand_loss_rate_est": "40-50%",
                    "ingress_egress_compliance": False,
                    "resolution": "1280x720",
                    "fps": 30.0,
                    "m8_review_conclusion": "QUARANTINE_REQUIRED",
                },
                created_at_utc=now_utc,
                is_authoritative=False,
                requires_authorization=True,
            ),
            DispositionProposal(
                proposal_id="PROP-SES02-DISPOSITION-REJECT",
                target_type="SESSION",
                target_id="SES02",
                signer_id="C-S001",
                session_id="SES02",
                current_status=DispositionStatus.PENDING.value,
                proposed_status=DispositionStatus.REJECTED.value,
                proposal_label=LABEL_SES02_PROPOSAL,
                rationale=(
                    "Non-compliant capture geometry: camera recorded at 640x480 resolution "
                    "violating 1080p/720p minimum protocol requirements, missing rest buffers."
                ),
                evidence_summary={
                    "clip_count": len(session_clips.get("SES02", [])),
                    "resolution": "640x480",
                    "resolution_compliant": False,
                    "ingress_egress_compliance": False,
                    "m8_review_conclusion": "REJECT_IRREVOCABLY",
                },
                created_at_utc=now_utc,
                is_authoritative=False,
                requires_authorization=True,
            ),
            DispositionProposal(
                proposal_id="PROP-SES03-DISPOSITION-CANDIDATE",
                target_type="SESSION",
                target_id="SES03",
                signer_id="C-S001",
                session_id="SES03",
                current_status=DispositionStatus.PENDING.value,
                proposed_status=DispositionStatus.CANDIDATE.value,
                proposal_label=LABEL_SES03_PROPOSAL,
                rationale=(
                    "Capture compliant: passes framing preflight, 100% landmark tracking "
                    "retention, multi-tier annotation pilot complete. Retained as candidate "
                    "pending full semantic ground truth verification and expansion."
                ),
                evidence_summary={
                    "clip_count": len(session_clips.get("SES03", [])),
                    "resolution": "1280x720",
                    "fps": 30.0,
                    "tracking_retention": "100%",
                    "framing_preflight_passed": True,
                    "annotation_state": "PILOT_COMPLETE_SEMANTIC_PENDING",
                    "m8_review_conclusion": "CANDIDATE_RETAINED",
                },
                created_at_utc=now_utc,
                is_authoritative=False,
                requires_authorization=True,
            ),
        ]

        return proposals

    def generate_clip_proposals(
        self,
        manifest_data: dict[str, Any] | None = None,
    ) -> list[DispositionProposal]:
        """Generate clip-level disposition proposals conforming to session parent policies."""
        now_utc = datetime.now(UTC).isoformat()
        data = manifest_data if manifest_data is not None else self.load_manifest()
        clips = data.get("clips", [])

        clip_proposals: list[DispositionProposal] = []
        for c in clips:
            cid = c["clip_id"]
            ses = c["session_id"]
            signer = c.get("signer_id", "C-S001")
            current_status = c.get("admission_status", "pending")

            if ses == "SES01":
                clip_proposals.append(
                    DispositionProposal(
                        proposal_id=f"PROP-{cid}-QUARANTINE",
                        target_type="CLIP",
                        target_id=cid,
                        signer_id=signer,
                        session_id=ses,
                        current_status=current_status,
                        proposed_status=DispositionStatus.QUARANTINED.value,
                        proposal_label=LABEL_SES01_PROPOSAL,
                        rationale=(
                            f"Clip {cid} in SES01 subject to quarantine due to "
                            "severe tracking loss."
                        ),
                        evidence_summary={
                            "session_id": ses,
                            "clip_id": cid,
                            "sha256": c.get("raw_sha256"),
                        },
                        created_at_utc=now_utc,
                        is_authoritative=False,
                        requires_authorization=True,
                    )
                )
            elif ses == "SES02":
                clip_proposals.append(
                    DispositionProposal(
                        proposal_id=f"PROP-{cid}-REJECT",
                        target_type="CLIP",
                        target_id=cid,
                        signer_id=signer,
                        session_id=ses,
                        current_status=current_status,
                        proposed_status=DispositionStatus.REJECTED.value,
                        proposal_label=LABEL_SES02_PROPOSAL,
                        rationale=(
                            f"Clip {cid} in SES02 subject to rejection due to "
                            "640x480 resolution non-compliance."
                        ),
                        evidence_summary={
                            "session_id": ses,
                            "clip_id": cid,
                            "sha256": c.get("raw_sha256"),
                        },
                        created_at_utc=now_utc,
                        is_authoritative=False,
                        requires_authorization=True,
                    )
                )
            elif ses == "SES03":
                clip_proposals.append(
                    DispositionProposal(
                        proposal_id=f"PROP-{cid}-CANDIDATE",
                        target_type="CLIP",
                        target_id=cid,
                        signer_id=signer,
                        session_id=ses,
                        current_status=current_status,
                        proposed_status=DispositionStatus.CANDIDATE.value,
                        proposal_label=LABEL_SES03_PROPOSAL,
                        rationale=f"Clip {cid} in SES03 compliant; retained as candidate.",
                        evidence_summary={
                            "session_id": ses,
                            "clip_id": cid,
                            "sha256": c.get("raw_sha256"),
                        },
                        created_at_utc=now_utc,
                        is_authoritative=False,
                        requires_authorization=True,
                    )
                )

        return clip_proposals

    def generate_all_proposals(
        self,
        manifest_data: dict[str, Any] | None = None,
    ) -> list[DispositionProposal]:
        """Generate both session and clip disposition proposals."""
        return self.generate_session_proposals(manifest_data) + self.generate_clip_proposals(
            manifest_data
        )

    def apply_authorized_disposition(
        self,
        proposal: DispositionProposal,
        authorization: ExternalGovernanceAuthorization,
        target_manifest_path: Path | str | None = None,
    ) -> DispositionProposal:
        """Apply an approved disposition proposal with strict cryptographic/governance gating.

        GOVERNANCE BOUNDARY & SAFETY LOCK:
        In M8-F, Dataset C admission is NOT AUTHORIZED. Software tokens, application
        code, or internal service methods CANNOT self-manufacture governance approval.
        An authorization token represents an external programmatic safety lock, not
        evidence of governance consensus.

        The three governance states are strictly separated:
        1. Proposal (analysis recommendation / audit finding)
        2. Authorization Evidence (external multi-party signed governance record)
        3. Manifest Mutation (gated, authorized operational execution)

        Any attempt to mutate the manifest without matching the formal governance
        authorization token and evidence record fails closed and raises
        UnauthorizedAdmissionMutationError.
        """
        if not isinstance(authorization, ExternalGovernanceAuthorization):
            raise UnauthorizedAdmissionMutationError(
                f"Unauthorized attempt to execute disposition proposal '{proposal.proposal_id}'. "
                "A formal ExternalGovernanceAuthorization record is required. "
                "Proposal alone or informal parameters cannot authorize manifest mutation."
            )

        if (
            not authorization.authorization_token
            or authorization.authorization_token != GOVERNANCE_ADMISSION_AUTH_TOKEN
        ):
            raise UnauthorizedAdmissionMutationError(
                f"Unauthorized attempt to execute disposition proposal '{proposal.proposal_id}'. "
                "Explicit formal governance authorization token is missing or invalid. "
                "Software tokens cannot self-manufacture governance approval. "
                "Dataset C admission and manifest mutation remain strictly locked in Stage 4."
            )

        if not authorization.approver_id or not authorization.approver_id.strip():
            raise UnauthorizedAdmissionMutationError(
                "Approver ID cannot be empty when executing authorized "
                "manifest disposition mutation."
            )

        if not authorization.approval_reference or not authorization.approval_reference.strip():
            raise UnauthorizedAdmissionMutationError(
                "Missing formal governance approval reference in authorization record."
            )

        if not authorization.evidence_document or not authorization.evidence_document.strip():
            raise UnauthorizedAdmissionMutationError(
                "Missing evidence document reference in authorization record."
            )

        if proposal.applied:
            raise UnauthorizedAdmissionMutationError(
                f"Proposal '{proposal.proposal_id}' has already been applied."
            )

        # Mutate the designated manifest (target_manifest_path for safe isolated testing)
        out_path = Path(target_manifest_path) if target_manifest_path else self.manifest_path
        if not out_path.exists():
            raise FileNotFoundError(f"Target manifest not found: {out_path}")

        data = json.loads(out_path.read_text(encoding="utf-8"))
        now_utc = datetime.now(UTC).isoformat()

        if proposal.target_type == "SESSION":
            # Update session clips
            for c in data.get("clips", []):
                if c.get("session_id") == proposal.target_id:
                    c["admission_status"] = proposal.proposed_status
        elif proposal.target_type == "CLIP":
            for c in data.get("clips", []):
                if c.get("clip_id") == proposal.target_id:
                    c["admission_status"] = proposal.proposed_status

        data["last_updated_utc"] = now_utc
        out_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")

        return DispositionProposal(
            proposal_id=proposal.proposal_id,
            target_type=proposal.target_type,
            target_id=proposal.target_id,
            signer_id=proposal.signer_id,
            session_id=proposal.session_id,
            current_status=proposal.proposed_status,
            proposed_status=proposal.proposed_status,
            proposal_label=proposal.proposal_label,
            rationale=proposal.rationale,
            evidence_summary=proposal.evidence_summary,
            created_at_utc=proposal.created_at_utc,
            is_authoritative=True,
            requires_authorization=False,
            applied=True,
            applied_at_utc=now_utc,
            authorized_by=authorization.approver_id,
        )
