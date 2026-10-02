"""Domain validation rules for Stage 4 M8-I Prompt / Target Ledger.

Enforces vocabulary boundaries (K=24, J/Z exclusion), Signer D sequestration,
deterministic identifier invariants, and lifecycle state transition integrity.
"""

from __future__ import annotations

from datetime import datetime
import re

from asl_translator.domain.temporal.annotation_models import VALID_ASL_ALPHABET
from asl_translator.domain.temporal.errors import (
    InvalidPromptStateTransitionError,
    InvalidTargetClassError,
    SignerSequestrationError,
    TemporalValidationError,
)
from asl_translator.domain.temporal.prompt_models import (
    CLIP_ID_PATTERN,
    SESSION_ID_PATTERN,
    SIGNER_ID_PATTERN,
    TAKE_ID_PATTERN,
    PromptTargetRecord,
    PromptTargetState,
    TargetType,
)

HEX_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")

# Legal lifecycle transitions
LEGAL_TRANSITIONS: dict[PromptTargetState, set[PromptTargetState]] = {
    PromptTargetState.TARGET_ASSIGNED: {
        PromptTargetState.TARGET_PERFORMED,
        PromptTargetState.REJECTED,
        PromptTargetState.CONFLICT,
        PromptTargetState.CANCELLED,
    },
    PromptTargetState.TARGET_PERFORMED: {
        PromptTargetState.TARGET_VERIFIED,
        PromptTargetState.REJECTED,
        PromptTargetState.CONFLICT,
    },
    # Terminal states
    PromptTargetState.TARGET_VERIFIED: set(),
    PromptTargetState.REJECTED: set(),
    PromptTargetState.CONFLICT: set(),
    PromptTargetState.CANCELLED: set(),
}


def validate_signer_id(signer_id: str) -> str:
    """Validate signer identifier and enforce strict Signer D sequestration."""
    cleaned = signer_id.strip()
    upper = cleaned.upper()

    # Signer D sequestration invariant check
    if "D" in upper:
        raise SignerSequestrationError(
            f"Signer identifier '{cleaned}' violates domain-level Signer D sequestration. "
            "Stage 3 sealed test Signer D is strictly barred from Dataset C collection or ledger."
        )

    if not SIGNER_ID_PATTERN.match(cleaned):
        raise TemporalValidationError(
            f"Invalid signer ID: '{cleaned}'. Must match format 'C-Sxxx' (e.g. 'C-S009')."
        )
    return cleaned


def validate_session_id(session_id: str) -> str:
    """Validate session identifier format (SESxx)."""
    cleaned = session_id.strip().upper()
    if not SESSION_ID_PATTERN.match(cleaned):
        raise TemporalValidationError(
            f"Invalid session ID: '{cleaned}'. Must match format 'SESxx' (e.g. 'SES01')."
        )
    return cleaned


def validate_take_id(take_id: str) -> str:
    """Validate take identifier format (TKxxx)."""
    cleaned = take_id.strip().upper()
    if not TAKE_ID_PATTERN.match(cleaned):
        raise TemporalValidationError(
            f"Invalid take ID: '{cleaned}'. Must match format 'TKxxx' (e.g. 'TK001')."
        )
    return cleaned


def validate_target_class(target_class: str, target_type: TargetType) -> str:
    """Validate target class against approved static ASL vocabulary."""
    cleaned = target_class.strip().upper()

    if target_type == TargetType.STATIC_ASL_LETTER:
        if cleaned in ("J", "Z"):
            raise InvalidTargetClassError(
                f"Class '{cleaned}' is strictly excluded from static ASL vocabulary. "
                "Letters J and Z require dynamic motion trajectories (Stage 3 contract)."
            )
        if cleaned not in VALID_ASL_ALPHABET:
            raise InvalidTargetClassError(
                f"Class '{cleaned}' is not an approved Stage 3 static ASL alphabet class."
            )
    return cleaned


def validate_prompt_state_transition(
    current_state: PromptTargetState,
    target_state: PromptTargetState,
) -> None:
    """Validate that the lifecycle state transition is legal."""
    allowed = LEGAL_TRANSITIONS.get(current_state, set())
    if target_state not in allowed:
        raise InvalidPromptStateTransitionError(
            f"Illegal prompt target transition from '{current_state.value}' to '{target_state.value}'. "
            f"Allowed transitions: {[s.value for s in allowed]}."
        )


def validate_prompt_target_record(record: PromptTargetRecord) -> None:
    """Validate the integrity and completeness of a PromptTargetRecord."""
    # 1. Signer & Session & Take
    validate_signer_id(record.signer_id)
    validate_session_id(record.session_id)
    validate_take_id(record.take_id)

    # 2. Target class
    validate_target_class(record.target_class, record.target_type)

    # 3. Prompt ID format
    if not record.prompt_id or not record.prompt_id.startswith("PRM-"):
        raise TemporalValidationError(
            f"Invalid prompt ID '{record.prompt_id}'. Must start with 'PRM-'."
        )

    # 4. Lexical target rule: null for pure static letter
    if record.target_type == TargetType.STATIC_ASL_LETTER and record.lexical_target is not None:
        raise TemporalValidationError(
            f"Lexical target must be None for STATIC_ASL_LETTER, got '{record.lexical_target}'. "
            "Single-letter takes do not permit invented word targets."
        )

    # 5. Timestamp validation
    try:
        datetime.fromisoformat(record.created_at_utc.replace("Z", "+00:00"))
    except ValueError as e:
        raise TemporalValidationError(
            f"Invalid created_at_utc ISO-8601 timestamp '{record.created_at_utc}': {e}"
        ) from e

    # 6. Operator validation
    if not record.operator_id or not record.operator_id.strip():
        raise TemporalValidationError("operator_id must be non-empty.")

    # 7. State-specific linkages
    if record.verification_state == PromptTargetState.TARGET_PERFORMED:
        if not record.clip_id or not CLIP_ID_PATTERN.match(record.clip_id):
            raise TemporalValidationError(
                f"TARGET_PERFORMED requires valid clip_id, got '{record.clip_id}'."
            )
        if not record.raw_video_sha256 or not HEX_SHA256_PATTERN.match(record.raw_video_sha256):
            raise TemporalValidationError(
                f"TARGET_PERFORMED requires valid 64-char hex raw_video_sha256, got '{record.raw_video_sha256}'."
            )
        if not record.captured_at_utc:
            raise TemporalValidationError("TARGET_PERFORMED requires captured_at_utc timestamp.")

    elif record.verification_state == PromptTargetState.TARGET_VERIFIED:
        if not record.clip_id or not CLIP_ID_PATTERN.match(record.clip_id):
            raise TemporalValidationError(
                f"TARGET_VERIFIED requires valid clip_id, got '{record.clip_id}'."
            )
        if not record.raw_video_sha256 or not HEX_SHA256_PATTERN.match(record.raw_video_sha256):
            raise TemporalValidationError(
                f"TARGET_VERIFIED requires valid 64-char hex raw_video_sha256, got '{record.raw_video_sha256}'."
            )
        if not record.reviewer_id or not record.reviewer_id.strip():
            raise TemporalValidationError("TARGET_VERIFIED requires reviewer_id.")
        if not record.reviewer_role or not record.reviewer_role.strip():
            raise TemporalValidationError("TARGET_VERIFIED requires reviewer_role.")
        if not record.reviewed_at_utc:
            raise TemporalValidationError("TARGET_VERIFIED requires reviewed_at_utc timestamp.")

