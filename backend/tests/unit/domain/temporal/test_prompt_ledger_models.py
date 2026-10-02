"""Unit tests for Stage 4 M8-I Prompt / Target Ledger domain models and validation."""

from __future__ import annotations

import pytest

from asl_translator.domain.temporal.annotation_models import VALID_ASL_ALPHABET
from asl_translator.domain.temporal.errors import (
    InvalidPromptStateTransitionError,
    InvalidTargetClassError,
    SignerSequestrationError,
    TemporalValidationError,
)
from asl_translator.domain.temporal.prompt_models import (
    PromptTargetRecord,
    PromptTargetState,
    TargetType,
    construct_prompt_id,
)
from asl_translator.domain.temporal.prompt_validation import (
    validate_prompt_state_transition,
    validate_prompt_target_record,
    validate_signer_id,
    validate_target_class,
)


class TestPromptLedgerDomainModels:
    """Domain model tests for prompt target assignments."""

    def test_construct_prompt_id_deterministic(self) -> None:
        """Prompt ID must follow standard deterministic format."""
        pid = construct_prompt_id(
            signer_id="C-S009",
            session_id="SES01",
            take_id="TK001",
            target_class="A",
        )
        assert pid == "PRM-C-S009-SES01-TK001-A"

    def test_all_24_valid_classes_accepted(self) -> None:
        """All 24 Stage 3 static alphabet letters must be accepted."""
        for letter in VALID_ASL_ALPHABET:
            cleaned = validate_target_class(letter, TargetType.STATIC_ASL_LETTER)
            assert cleaned == letter

    def test_reject_j_class(self) -> None:
        """Letter J must be strictly rejected (requires dynamic trajectory)."""
        with pytest.raises(InvalidTargetClassError, match="strictly excluded"):
            validate_target_class("J", TargetType.STATIC_ASL_LETTER)

    def test_reject_z_class(self) -> None:
        """Letter Z must be strictly rejected (requires dynamic trajectory)."""
        with pytest.raises(InvalidTargetClassError, match="strictly excluded"):
            validate_target_class("Z", TargetType.STATIC_ASL_LETTER)

    def test_reject_invalid_letter(self) -> None:
        """Non-alphabet characters must be rejected."""
        with pytest.raises(InvalidTargetClassError, match="not an approved"):
            validate_target_class("1", TargetType.STATIC_ASL_LETTER)
        with pytest.raises(InvalidTargetClassError, match="not an approved"):
            validate_target_class("?", TargetType.STATIC_ASL_LETTER)

    def test_signer_d_sequestration_rejection(self) -> None:
        """Signer tokens containing 'D' must raise SignerSequestrationError."""
        with pytest.raises(SignerSequestrationError, match="Signer D sequestration"):
            validate_signer_id("D")
        with pytest.raises(SignerSequestrationError, match="Signer D sequestration"):
            validate_signer_id("C-SD01")
        with pytest.raises(SignerSequestrationError, match="Signer D sequestration"):
            validate_signer_id("Signer_D")

    def test_signer_id_format_validation(self) -> None:
        """Signer ID must conform to C-Sxxx format."""
        assert validate_signer_id("C-S009") == "C-S009"
        with pytest.raises(TemporalValidationError, match="Must match format 'C-Sxxx'"):
            validate_signer_id("Signer01")

    def test_lexical_target_must_be_null_for_static_letter(self) -> None:
        """STATIC_ASL_LETTER targets must have lexical_target=None."""
        rec = PromptTargetRecord(
            prompt_id="PRM-C-S009-SES01-TK001-A",
            session_id="SES01",
            signer_id="C-S009",
            take_id="TK001",
            target_type=TargetType.STATIC_ASL_LETTER,
            target_class="A",
            lexical_target="APPLE",  # Prohibited invented word
            operator_id="OP01",
            created_at_utc="2026-09-22T10:00:00Z",
        )
        with pytest.raises(TemporalValidationError, match="Lexical target must be None"):
            validate_prompt_target_record(rec)

    def test_malformed_timestamp_rejected(self) -> None:
        """Invalid ISO-8601 timestamps must be rejected."""
        rec = PromptTargetRecord(
            prompt_id="PRM-C-S009-SES01-TK001-A",
            session_id="SES01",
            signer_id="C-S009",
            take_id="TK001",
            target_type=TargetType.STATIC_ASL_LETTER,
            target_class="A",
            operator_id="OP01",
            created_at_utc="not-a-timestamp",
        )
        with pytest.raises(TemporalValidationError, match="Invalid created_at_utc"):
            validate_prompt_target_record(rec)

    def test_state_machine_legal_transitions(self) -> None:
        """Legal lifecycle transitions must pass validation."""
        # ASSIGNED -> PERFORMED
        validate_prompt_state_transition(
            PromptTargetState.TARGET_ASSIGNED, PromptTargetState.TARGET_PERFORMED
        )
        # ASSIGNED -> REJECTED
        validate_prompt_state_transition(
            PromptTargetState.TARGET_ASSIGNED, PromptTargetState.REJECTED
        )
        # ASSIGNED -> CANCELLED
        validate_prompt_state_transition(
            PromptTargetState.TARGET_ASSIGNED, PromptTargetState.CANCELLED
        )
        # ASSIGNED -> CONFLICT
        validate_prompt_state_transition(
            PromptTargetState.TARGET_ASSIGNED, PromptTargetState.CONFLICT
        )
        # PERFORMED -> VERIFIED
        validate_prompt_state_transition(
            PromptTargetState.TARGET_PERFORMED, PromptTargetState.TARGET_VERIFIED
        )
        # PERFORMED -> REJECTED
        validate_prompt_state_transition(
            PromptTargetState.TARGET_PERFORMED, PromptTargetState.REJECTED
        )

    def test_state_machine_illegal_transitions(self) -> None:
        """Illegal transitions must raise InvalidPromptStateTransitionError."""
        # Skipping PERFORMED straight to VERIFIED
        with pytest.raises(InvalidPromptStateTransitionError, match="Illegal prompt target transition"):
            validate_prompt_state_transition(
                PromptTargetState.TARGET_ASSIGNED, PromptTargetState.TARGET_VERIFIED
            )
        # Transitioning out of terminal state VERIFIED
        with pytest.raises(InvalidPromptStateTransitionError, match="Illegal prompt target transition"):
            validate_prompt_state_transition(
                PromptTargetState.TARGET_VERIFIED, PromptTargetState.TARGET_ASSIGNED
            )
        # Transitioning out of terminal state REJECTED
        with pytest.raises(InvalidPromptStateTransitionError, match="Illegal prompt target transition"):
            validate_prompt_state_transition(
                PromptTargetState.REJECTED, PromptTargetState.TARGET_PERFORMED
            )

    def test_serialization_round_trip(self) -> None:
        """Record must serialize and deserialize without loss."""
        rec = PromptTargetRecord(
            prompt_id="PRM-C-S009-SES01-TK001-A",
            session_id="SES01",
            signer_id="C-S009",
            take_id="TK001",
            target_type=TargetType.STATIC_ASL_LETTER,
            target_class="A",
            operator_id="OP01",
            created_at_utc="2026-09-22T10:00:00Z",
            verification_state=PromptTargetState.TARGET_ASSIGNED,
            notes="Pilot test",
        )
        d = rec.to_dict()
        assert d["target_type"] == "STATIC_ASL_LETTER"
        assert d["verification_state"] == "TARGET_ASSIGNED"

        restored = PromptTargetRecord.from_dict(d)
        assert restored == rec

