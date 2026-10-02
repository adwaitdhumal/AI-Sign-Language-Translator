"""Domain models for Stage 4 M8-I Target-Labeled Dataset C Prompt/Target Ledger.

Pure standard-library value objects establishing pre-recording intended semantic targets
and tracking their lifecycle from assignment to human performance verification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
import re
from typing import Any

from asl_translator.domain.temporal.annotation_models import VALID_ASL_ALPHABET

SIGNER_ID_PATTERN = re.compile(r"^C-S\d{3}$")
SESSION_ID_PATTERN = re.compile(r"^SES\d{2}$")
TAKE_ID_PATTERN = re.compile(r"^TK\d{3}$")
CLIP_ID_PATTERN = re.compile(r"^C-S\d{3}-SES\d{2}-CLIP\d{3}$")


class TargetType(StrEnum):
    """Semantic target modalities supported by Dataset C."""

    STATIC_ASL_LETTER = "STATIC_ASL_LETTER"
    STATIC_WORD_SEQUENCE = "STATIC_WORD_SEQUENCE"


class PromptTargetState(StrEnum):
    """Lifecycle states for a prompt target assignment."""

    TARGET_ASSIGNED = "TARGET_ASSIGNED"
    TARGET_PERFORMED = "TARGET_PERFORMED"
    TARGET_VERIFIED = "TARGET_VERIFIED"
    REJECTED = "REJECTED"
    CONFLICT = "CONFLICT"
    CANCELLED = "CANCELLED"


def construct_prompt_id(
    signer_id: str,
    session_id: str,
    take_id: str,
    target_class: str,
) -> str:
    """Construct a deterministic prompt identifier.

    Format: PRM-<signer_id>-<session_id>-<take_id>-<target_class>
    Example: PRM-C-S009-SES01-TK001-A
    """
    return f"PRM-{signer_id.upper()}-{session_id.upper()}-{take_id.upper()}-{target_class.upper()}"


@dataclass(frozen=True, slots=True)
class PromptTargetRecord:
    """Authoritative pre-recording semantic target assignment record."""

    prompt_id: str
    session_id: str
    signer_id: str
    take_id: str
    target_type: TargetType
    target_class: str
    operator_id: str
    created_at_utc: str
    lexical_target: str | None = None
    verification_state: PromptTargetState = PromptTargetState.TARGET_ASSIGNED

    # Post-capture linkage fields
    clip_id: str | None = None
    raw_video_sha256: str | None = None
    captured_at_utc: str | None = None
    sign_event_id: str | None = None

    # Reviewer verification fields
    reviewer_id: str | None = None
    reviewer_role: str | None = None
    reviewed_at_utc: str | None = None
    notes: str = ""

    @property
    def is_assigned(self) -> bool:
        """True if the target is assigned but not yet recorded."""
        return self.verification_state == PromptTargetState.TARGET_ASSIGNED

    @property
    def is_performed(self) -> bool:
        """True if video capture is linked but not yet human-verified."""
        return self.verification_state == PromptTargetState.TARGET_PERFORMED

    @property
    def is_verified(self) -> bool:
        """True if the human reviewer has confirmed execution of the intended target."""
        return self.verification_state == PromptTargetState.TARGET_VERIFIED

    @property
    def is_rejected(self) -> bool:
        """True if the take or performance was rejected during QC."""
        return self.verification_state == PromptTargetState.REJECTED

    @property
    def is_conflict(self) -> bool:
        """True if multiple conflicting targets or reviews exist."""
        return self.verification_state == PromptTargetState.CONFLICT

    @property
    def is_cancelled(self) -> bool:
        """True if the take was cancelled or abandoned prior to completion."""
        return self.verification_state == PromptTargetState.CANCELLED

    def to_dict(self) -> dict[str, Any]:
        """Serialize record to dictionary suitable for JSON persistence."""
        res = asdict(self)
        res["target_type"] = self.target_type.value
        res["verification_state"] = self.verification_state.value
        return res

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PromptTargetRecord:
        """Instantiate record from dictionary."""
        d = dict(data)
        d["target_type"] = TargetType(d["target_type"])
        d["verification_state"] = PromptTargetState(d["verification_state"])
        return cls(**d)

