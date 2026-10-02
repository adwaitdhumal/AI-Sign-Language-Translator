"""Unit tests for Stage 4 M8-I PromptLedgerService application service."""

from __future__ import annotations

from pathlib import Path
import tempfile

import pytest

from asl_translator.application.services.prompt_ledger_service import (
    PromptLedgerService,
)
from asl_translator.domain.temporal.errors import (
    ConflictingPromptTargetError,
    DuplicatePromptIdError,
    InvalidPromptStateTransitionError,
    MissingPromptLinkageError,
)
from asl_translator.domain.temporal.prompt_models import (
    PromptTargetState,
    TargetType,
)


@pytest.fixture
def temp_ledger_path(tmp_path: Path) -> Path:
    """Fixture providing an isolated temporary ledger path."""
    return tmp_path / "test_ledger.json"


@pytest.fixture
def ledger_service(temp_ledger_path: Path) -> PromptLedgerService:
    """Fixture providing a fresh PromptLedgerService using a temporary file."""
    return PromptLedgerService(ledger_path=temp_ledger_path)


class TestPromptLedgerService:
    """Application service tests for prompt and target lifecycle management."""

    def test_create_target_assignment_success(self, ledger_service: PromptLedgerService) -> None:
        """Creating an assignment should persist a record in TARGET_ASSIGNED state."""
        rec = ledger_service.create_target_assignment(
            signer_id="C-S009",
            session_id="SES01",
            take_id="TK001",
            target_class="A",
            operator_id="OP_LEAD",
            notes="Pilot take 1",
        )
        assert rec.prompt_id == "PRM-C-S009-SES01-TK001-A"
        assert rec.verification_state == PromptTargetState.TARGET_ASSIGNED
        assert rec.is_assigned
        assert not rec.is_performed
        assert not rec.is_verified

        # Confirm persisted to disk
        reloaded = ledger_service.get_prompt(rec.prompt_id)
        assert reloaded is not None
        assert reloaded.target_class == "A"

    def test_duplicate_prompt_id_rejection(self, ledger_service: PromptLedgerService) -> None:
        """Attempting to assign an existing prompt ID must raise DuplicatePromptIdError."""
        ledger_service.create_target_assignment(
            signer_id="C-S009",
            session_id="SES01",
            take_id="TK001",
            target_class="A",
            operator_id="OP_LEAD",
        )
        with pytest.raises(DuplicatePromptIdError, match="already exists"):
            ledger_service.create_target_assignment(
                signer_id="C-S009",
                session_id="SES01",
                take_id="TK001",
                target_class="A",
                operator_id="OP_LEAD",
            )

    def test_conflicting_take_target_rejection(self, ledger_service: PromptLedgerService) -> None:
        """Assigning a different target to an existing take must raise ConflictingPromptTargetError."""
        ledger_service.create_target_assignment(
            signer_id="C-S009",
            session_id="SES01",
            take_id="TK001",
            target_class="A",
            operator_id="OP_LEAD",
        )
        with pytest.raises(ConflictingPromptTargetError, match="already assigned to target 'A'"):
            ledger_service.create_target_assignment(
                signer_id="C-S009",
                session_id="SES01",
                take_id="TK001",
                target_class="B",  # Conflicting class for same take
                operator_id="OP_LEAD",
            )

    def test_record_take_capture_success(self, ledger_service: PromptLedgerService) -> None:
        """Binding video capture should update clip_id and transition to TARGET_PERFORMED."""
        rec = ledger_service.create_target_assignment(
            signer_id="C-S009",
            session_id="SES01",
            take_id="TK001",
            target_class="A",
            operator_id="OP_LEAD",
        )
        sha = "a" * 64
        performed = ledger_service.record_take_capture(
            prompt_id=rec.prompt_id,
            clip_id="C-S009-SES01-CLIP001",
            raw_video_sha256=sha,
            notes="Clean 30fps capture",
        )
        assert performed.verification_state == PromptTargetState.TARGET_PERFORMED
        assert performed.clip_id == "C-S009-SES01-CLIP001"
        assert performed.raw_video_sha256 == sha
        assert performed.is_performed

    def test_record_take_capture_duplicate_clip_rejection(
        self, ledger_service: PromptLedgerService
    ) -> None:
        """Binding the same clip_id to two different prompts must raise ConflictingPromptTargetError."""
        rec1 = ledger_service.create_target_assignment(
            signer_id="C-S009", session_id="SES01", take_id="TK001", target_class="A", operator_id="OP1"
        )
        rec2 = ledger_service.create_target_assignment(
            signer_id="C-S009", session_id="SES01", take_id="TK002", target_class="B", operator_id="OP1"
        )
        sha = "a" * 64
        ledger_service.record_take_capture(rec1.prompt_id, "C-S009-SES01-CLIP001", sha)

        with pytest.raises(ConflictingPromptTargetError, match="already bound"):
            ledger_service.record_take_capture(rec2.prompt_id, "C-S009-SES01-CLIP001", sha)

    def test_verify_take_performance_success(self, ledger_service: PromptLedgerService) -> None:
        """Human review of performed take transitions state to TARGET_VERIFIED."""
        rec = ledger_service.create_target_assignment(
            signer_id="C-S009", session_id="SES01", take_id="TK001", target_class="A", operator_id="OP1"
        )
        sha = "b" * 64
        ledger_service.record_take_capture(rec.prompt_id, "C-S009-SES01-CLIP001", sha)

        verified = ledger_service.verify_take_performance(
            prompt_id=rec.prompt_id,
            reviewer_id="REV_PO",
            reviewer_role="Project Owner",
            sign_event_id="sign_0001",
            notes="Target execution confirmed",
        )
        assert verified.verification_state == PromptTargetState.TARGET_VERIFIED
        assert verified.is_verified
        assert verified.reviewer_id == "REV_PO"
        assert verified.sign_event_id == "sign_0001"

    def test_verify_unperformed_take_rejection(self, ledger_service: PromptLedgerService) -> None:
        """Attempting to verify an unperformed take must raise InvalidPromptStateTransitionError."""
        rec = ledger_service.create_target_assignment(
            signer_id="C-S009", session_id="SES01", take_id="TK001", target_class="A", operator_id="OP1"
        )
        with pytest.raises(InvalidPromptStateTransitionError, match="Illegal prompt target transition"):
            ledger_service.verify_take_performance(
                prompt_id=rec.prompt_id,
                reviewer_id="REV_PO",
                reviewer_role="Project Owner",
            )

    def test_reject_take_handling(self, ledger_service: PromptLedgerService) -> None:
        """Rejecting a take transitions state to REJECTED."""
        rec = ledger_service.create_target_assignment(
            signer_id="C-S009", session_id="SES01", take_id="TK001", target_class="A", operator_id="OP1"
        )
        rejected = ledger_service.reject_take(
            prompt_id=rec.prompt_id,
            reason="Framing out of bounds",
            reviewer_or_operator_id="OP_LEAD",
        )
        assert rejected.verification_state == PromptTargetState.REJECTED
        assert rejected.is_rejected
        assert "REJECTED by OP_LEAD" in rejected.notes

    def test_cancel_take_handling(self, ledger_service: PromptLedgerService) -> None:
        """Cancelling a take transitions state to CANCELLED."""
        rec = ledger_service.create_target_assignment(
            signer_id="C-S009", session_id="SES01", take_id="TK001", target_class="A", operator_id="OP1"
        )
        cancelled = ledger_service.cancel_take(
            prompt_id=rec.prompt_id,
            reason="Signer sneezed before prompt",
            operator_id="OP_LEAD",
        )
        assert cancelled.verification_state == PromptTargetState.CANCELLED
        assert cancelled.is_cancelled
        assert "CANCELLED by OP_LEAD" in cancelled.notes

    def test_flag_conflict_handling(self, ledger_service: PromptLedgerService) -> None:
        """Flagging a conflict transitions state to CONFLICT."""
        rec = ledger_service.create_target_assignment(
            signer_id="C-S009", session_id="SES01", take_id="TK001", target_class="A", operator_id="OP1"
        )
        conflict = ledger_service.flag_conflict(
            prompt_id=rec.prompt_id,
            reason="Two reviewers disagree on hand orientation",
        )
        assert conflict.verification_state == PromptTargetState.CONFLICT
        assert conflict.is_conflict
        assert "CONFLICT:" in conflict.notes

    def test_queries_and_filtering(self, ledger_service: PromptLedgerService) -> None:
        """Querying and filtering by signer, session, and state must work accurately."""
        ledger_service.create_target_assignment(
            signer_id="C-S009", session_id="SES01", take_id="TK001", target_class="A", operator_id="OP1"
        )
        ledger_service.create_target_assignment(
            signer_id="C-S009", session_id="SES01", take_id="TK002", target_class="B", operator_id="OP1"
        )
        ledger_service.create_target_assignment(
            signer_id="C-S010", session_id="SES01", take_id="TK001", target_class="C", operator_id="OP1"
        )

        all_p = ledger_service.list_prompts()
        assert len(all_p) == 3

        s009 = ledger_service.list_prompts(signer_id="C-S009")
        assert len(s009) == 2

        s010 = ledger_service.list_prompts(signer_id="C-S010")
        assert len(s010) == 1
        assert s010[0].target_class == "C"

        clip_lookup = ledger_service.get_prompt_for_clip("non-existent")
        assert clip_lookup is None

