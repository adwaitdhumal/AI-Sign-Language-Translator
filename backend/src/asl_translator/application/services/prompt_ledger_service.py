"""Application service for Stage 4 M8-I Prompt / Target Ledger orchestration.

Coordinates pre-recording target declarations, video capture linkage, performance
verification, conflict handling, and auditable ledger persistence.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, UTC
import json
from pathlib import Path
from typing import Any

from asl_translator.domain.temporal.errors import (
    ConflictingPromptTargetError,
    DuplicatePromptIdError,
    MissingPromptLinkageError,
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
    validate_target_class,
)

DEFAULT_LEDGER_PATH = Path("data/dataset_c/ledger/dataset_c_prompt_ledger.json")


class PromptLedgerService:
    """Service to create, manage, bind, verify, and persist Prompt/Target Ledger records."""

    def __init__(self, ledger_path: Path | None = None) -> None:
        self.ledger_path = ledger_path or DEFAULT_LEDGER_PATH
        self._entries: dict[str, PromptTargetRecord] = {}
        self.load_ledger()

    def load_ledger(self) -> None:
        """Load ledger entries from disk if file exists."""
        self._entries.clear()
        if self.ledger_path.exists():
            with open(self.ledger_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            for item in payload.get("ledger_entries", []):
                rec = PromptTargetRecord.from_dict(item)
                self._entries[rec.prompt_id] = rec

    def save_ledger(self) -> None:
        """Atomically persist ledger entries to disk."""
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        now_utc = datetime.now(UTC).isoformat()
        payload = {
            "schema_version": "1.0.0",
            "dataset": "Dataset C",
            "purpose": "Authoritative pre-recording semantic target ledger",
            "updated_at_utc": now_utc,
            "ledger_entries": [rec.to_dict() for rec in self._entries.values()],
        }
        # Write to temporary file first then rename for atomic persistence
        temp_file = self.ledger_path.with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        temp_file.replace(self.ledger_path)

    def create_target_assignment(
        self,
        signer_id: str,
        session_id: str,
        take_id: str,
        target_class: str,
        operator_id: str,
        target_type: TargetType = TargetType.STATIC_ASL_LETTER,
        lexical_target: str | None = None,
        created_at_utc: str | None = None,
        notes: str = "",
    ) -> PromptTargetRecord:
        """Establish an authoritative pre-recording target in state TARGET_ASSIGNED."""
        clean_class = validate_target_class(target_class, target_type)
        pid = construct_prompt_id(signer_id, session_id, take_id, clean_class)

        if pid in self._entries:
            raise DuplicatePromptIdError(f"Prompt ID '{pid}' already exists in ledger.")

        # Check for existing take collision with different target class
        for existing in self._entries.values():
            if (
                existing.signer_id == signer_id
                and existing.session_id == session_id
                and existing.take_id == take_id
            ):
                raise ConflictingPromptTargetError(
                    f"Take '{take_id}' for signer '{signer_id}' session '{session_id}' already "
                    f"assigned to target '{existing.target_class}' (prompt '{existing.prompt_id}')."
                )

        now_utc = created_at_utc or datetime.now(UTC).isoformat()

        record = PromptTargetRecord(
            prompt_id=pid,
            session_id=session_id,
            signer_id=signer_id,
            take_id=take_id,
            target_type=target_type,
            target_class=clean_class,
            operator_id=operator_id,
            created_at_utc=now_utc,
            lexical_target=lexical_target,
            verification_state=PromptTargetState.TARGET_ASSIGNED,
            notes=notes,
        )

        validate_prompt_target_record(record)
        self._entries[pid] = record
        self.save_ledger()
        return record

    def record_take_capture(
        self,
        prompt_id: str,
        clip_id: str,
        raw_video_sha256: str,
        captured_at_utc: str | None = None,
        notes: str = "",
    ) -> PromptTargetRecord:
        """Bind physical video capture to prompt, transitioning to TARGET_PERFORMED."""
        if prompt_id not in self._entries:
            raise MissingPromptLinkageError(f"Prompt ID '{prompt_id}' not found in ledger.")

        current = self._entries[prompt_id]
        validate_prompt_state_transition(current.verification_state, PromptTargetState.TARGET_PERFORMED)

        # Check if clip_id already bound to a different prompt
        for pid, rec in self._entries.items():
            if pid != prompt_id and rec.clip_id == clip_id:
                raise ConflictingPromptTargetError(
                    f"Clip '{clip_id}' is already bound to prompt '{pid}'."
                )

        now_utc = captured_at_utc or datetime.now(UTC).isoformat()
        combined_notes = f"{current.notes}; {notes}".strip("; ") if notes else current.notes

        updated = PromptTargetRecord(
            prompt_id=current.prompt_id,
            session_id=current.session_id,
            signer_id=current.signer_id,
            take_id=current.take_id,
            target_type=current.target_type,
            target_class=current.target_class,
            operator_id=current.operator_id,
            created_at_utc=current.created_at_utc,
            lexical_target=current.lexical_target,
            verification_state=PromptTargetState.TARGET_PERFORMED,
            clip_id=clip_id,
            raw_video_sha256=raw_video_sha256,
            captured_at_utc=now_utc,
            sign_event_id=current.sign_event_id,
            reviewer_id=current.reviewer_id,
            reviewer_role=current.reviewer_role,
            reviewed_at_utc=current.reviewed_at_utc,
            notes=combined_notes,
        )

        validate_prompt_target_record(updated)
        self._entries[prompt_id] = updated
        self.save_ledger()
        return updated

    def verify_take_performance(
        self,
        prompt_id: str,
        reviewer_id: str,
        reviewer_role: str,
        sign_event_id: str | None = None,
        reviewed_at_utc: str | None = None,
        notes: str = "",
    ) -> PromptTargetRecord:
        """Human reviewer confirms signer performed intended target (TARGET_VERIFIED)."""
        if prompt_id not in self._entries:
            raise MissingPromptLinkageError(f"Prompt ID '{prompt_id}' not found in ledger.")

        current = self._entries[prompt_id]
        validate_prompt_state_transition(current.verification_state, PromptTargetState.TARGET_VERIFIED)

        now_utc = reviewed_at_utc or datetime.now(UTC).isoformat()
        combined_notes = f"{current.notes}; {notes}".strip("; ") if notes else current.notes

        updated = PromptTargetRecord(
            prompt_id=current.prompt_id,
            session_id=current.session_id,
            signer_id=current.signer_id,
            take_id=current.take_id,
            target_type=current.target_type,
            target_class=current.target_class,
            operator_id=current.operator_id,
            created_at_utc=current.created_at_utc,
            lexical_target=current.lexical_target,
            verification_state=PromptTargetState.TARGET_VERIFIED,
            clip_id=current.clip_id,
            raw_video_sha256=current.raw_video_sha256,
            captured_at_utc=current.captured_at_utc,
            sign_event_id=sign_event_id or current.sign_event_id,
            reviewer_id=reviewer_id,
            reviewer_role=reviewer_role,
            reviewed_at_utc=now_utc,
            notes=combined_notes,
        )

        validate_prompt_target_record(updated)
        self._entries[prompt_id] = updated
        self.save_ledger()
        return updated

    def reject_take(
        self,
        prompt_id: str,
        reason: str,
        reviewer_or_operator_id: str,
    ) -> PromptTargetRecord:
        """Transition take to REJECTED (e.g. camera crash, framing error, wrong sign)."""
        if prompt_id not in self._entries:
            raise MissingPromptLinkageError(f"Prompt ID '{prompt_id}' not found in ledger.")

        current = self._entries[prompt_id]
        validate_prompt_state_transition(current.verification_state, PromptTargetState.REJECTED)

        now_utc = datetime.now(UTC).isoformat()
        note = f"REJECTED by {reviewer_or_operator_id}: {reason}"
        combined_notes = f"{current.notes}; {note}".strip("; ")

        updated = PromptTargetRecord(
            prompt_id=current.prompt_id,
            session_id=current.session_id,
            signer_id=current.signer_id,
            take_id=current.take_id,
            target_type=current.target_type,
            target_class=current.target_class,
            operator_id=current.operator_id,
            created_at_utc=current.created_at_utc,
            lexical_target=current.lexical_target,
            verification_state=PromptTargetState.REJECTED,
            clip_id=current.clip_id,
            raw_video_sha256=current.raw_video_sha256,
            captured_at_utc=current.captured_at_utc,
            sign_event_id=current.sign_event_id,
            reviewer_id=reviewer_or_operator_id,
            reviewer_role=current.reviewer_role,
            reviewed_at_utc=now_utc,
            notes=combined_notes,
        )

        self._entries[prompt_id] = updated
        self.save_ledger()
        return updated

    def cancel_take(
        self,
        prompt_id: str,
        reason: str,
        operator_id: str,
    ) -> PromptTargetRecord:
        """Transition take to CANCELLED (abandoned prior to completion)."""
        if prompt_id not in self._entries:
            raise MissingPromptLinkageError(f"Prompt ID '{prompt_id}' not found in ledger.")

        current = self._entries[prompt_id]
        validate_prompt_state_transition(current.verification_state, PromptTargetState.CANCELLED)

        now_utc = datetime.now(UTC).isoformat()
        note = f"CANCELLED by {operator_id}: {reason}"
        combined_notes = f"{current.notes}; {note}".strip("; ")

        updated = PromptTargetRecord(
            prompt_id=current.prompt_id,
            session_id=current.session_id,
            signer_id=current.signer_id,
            take_id=current.take_id,
            target_type=current.target_type,
            target_class=current.target_class,
            operator_id=current.operator_id,
            created_at_utc=current.created_at_utc,
            lexical_target=current.lexical_target,
            verification_state=PromptTargetState.CANCELLED,
            clip_id=current.clip_id,
            raw_video_sha256=current.raw_video_sha256,
            captured_at_utc=current.captured_at_utc,
            sign_event_id=current.sign_event_id,
            reviewer_id=current.reviewer_id,
            reviewer_role=current.reviewer_role,
            reviewed_at_utc=now_utc,
            notes=combined_notes,
        )

        self._entries[prompt_id] = updated
        self.save_ledger()
        return updated

    def flag_conflict(
        self,
        prompt_id: str,
        reason: str,
    ) -> PromptTargetRecord:
        """Transition take to CONFLICT state."""
        if prompt_id not in self._entries:
            raise MissingPromptLinkageError(f"Prompt ID '{prompt_id}' not found in ledger.")

        current = self._entries[prompt_id]
        validate_prompt_state_transition(current.verification_state, PromptTargetState.CONFLICT)

        now_utc = datetime.now(UTC).isoformat()
        note = f"CONFLICT: {reason}"
        combined_notes = f"{current.notes}; {note}".strip("; ")

        updated = PromptTargetRecord(
            prompt_id=current.prompt_id,
            session_id=current.session_id,
            signer_id=current.signer_id,
            take_id=current.take_id,
            target_type=current.target_type,
            target_class=current.target_class,
            operator_id=current.operator_id,
            created_at_utc=current.created_at_utc,
            lexical_target=current.lexical_target,
            verification_state=PromptTargetState.CONFLICT,
            clip_id=current.clip_id,
            raw_video_sha256=current.raw_video_sha256,
            captured_at_utc=current.captured_at_utc,
            sign_event_id=current.sign_event_id,
            reviewer_id=current.reviewer_id,
            reviewer_role=current.reviewer_role,
            reviewed_at_utc=now_utc,
            notes=combined_notes,
        )

        self._entries[prompt_id] = updated
        self.save_ledger()
        return updated

    def get_prompt(self, prompt_id: str) -> PromptTargetRecord | None:
        """Retrieve record by prompt_id."""
        return self._entries.get(prompt_id)

    def get_prompt_for_clip(self, clip_id: str) -> PromptTargetRecord | None:
        """Retrieve record by bound clip_id."""
        for rec in self._entries.values():
            if rec.clip_id == clip_id:
                return rec
        return None

    def list_prompts(
        self,
        signer_id: str | None = None,
        session_id: str | None = None,
        state: PromptTargetState | None = None,
    ) -> Sequence[PromptTargetRecord]:
        """Query prompt records by signer, session, or lifecycle state."""
        res: list[PromptTargetRecord] = []
        for rec in self._entries.values():
            if signer_id and rec.signer_id != signer_id:
                continue
            if session_id and rec.session_id != session_id:
                continue
            if state and rec.verification_state != state:
                continue
            res.append(rec)
        return tuple(res)

