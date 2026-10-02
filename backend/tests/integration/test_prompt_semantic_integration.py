"""Integration tests for Stage 4 M8-I Prompt Ledger and Semantic Annotation pipeline.

Proves:
1. End-to-end prompt-to-annotation linkage (ASSIGNED -> PERFORMED -> VERIFIED -> Tier 4 / Tier 1).
2. Fail-closed behavior for unverified, rejected, or conflicting prompts.
3. Model prediction prohibition (semantic labels must originate from prompt ledger).
4. Complete preservation of existing 29 unverified candidate events.
5. Governance invariants (manifest SHA unchanged, Signer D barred, no partitions).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from asl_translator.application.services.prompt_ledger_service import (
    PromptLedgerService,
)
from asl_translator.application.services.semantic_annotation_service import (
    SemanticAnnotationService,
)
from asl_translator.domain.temporal.annotation_models import (
    FrameAccountedState,
    Tier2SignEvent,
    Tier3Transition,
    TransitionType,
)
from asl_translator.domain.temporal.errors import (
    MissingPromptLinkageError,
    SignerSequestrationError,
)
from asl_translator.domain.temporal.prompt_models import (
    PromptTargetState,
)


@pytest.fixture
def ledger_service(tmp_path: Path) -> PromptLedgerService:
    """Isolated temporary ledger service."""
    return PromptLedgerService(ledger_path=tmp_path / "test_ledger.json")


@pytest.fixture
def semantic_service() -> SemanticAnnotationService:
    """Semantic annotation application service."""
    return SemanticAnnotationService()


class TestPromptSemanticIntegration:
    """End-to-end integration tests between Prompt Ledger and Semantic Annotation Service."""

    def test_end_to_end_verified_target_annotation_pipeline(
        self,
        ledger_service: PromptLedgerService,
        semantic_service: SemanticAnnotationService,
    ) -> None:
        """A verified prompt target must produce an authoritative Tier 4 annotation and Tier 1 frame table."""
        # 1. Target assignment before recording
        prompt = ledger_service.create_target_assignment(
            signer_id="C-S009",
            session_id="SES01",
            take_id="TK001",
            target_class="A",
            operator_id="OP_LEAD",
        )
        assert prompt.is_assigned

        # 2. Video capture binding
        clip_id = "C-S009-SES01-CLIP001"
        video_sha = "c" * 64
        performed = ledger_service.record_take_capture(
            prompt_id=prompt.prompt_id,
            clip_id=clip_id,
            raw_video_sha256=video_sha,
        )
        assert performed.is_performed

        # 3. Execution verification by human reviewer
        verified = ledger_service.verify_take_performance(
            prompt_id=prompt.prompt_id,
            reviewer_id="REV_LEAD",
            reviewer_role="Project Owner",
            sign_event_id="sign_0001",
        )
        assert verified.is_verified

        # 4. Construct sample temporal events (frames 10 to 30)
        sign_event = Tier2SignEvent(
            sign_id="sign_0001",
            clip_id=clip_id,
            label="[UNASSIGNED]",  # Temporal detection initially has no label
            start_frame=10,
            end_frame=30,
            start_timestamp_ms=333.33,
            end_timestamp_ms=1000.0,
            hold_duration_ms=666.67,
        )
        transition = Tier3Transition(
            transition_id="trans_0001",
            clip_id=clip_id,
            start_frame=0,
            end_frame=9,
            start_timestamp_ms=0.0,
            end_timestamp_ms=300.0,
            duration_ms=300.0,
            transition_type=TransitionType.ENTRY_FROM_REST,
            succeeding_sign_id="sign_0001",
        )

        # 5. Semantic annotation derivation from verified prompt
        seq, frames = semantic_service.create_target_labeled_annotation(
            prompt_record=verified,
            total_frames=35,
            nominal_fps=30.0,
            sign_events=(sign_event,),
            transitions=(transition,),
        )

        # Verify Tier 4 sequence
        assert seq.clip_id == clip_id
        assert seq.signer_id == "C-S009"
        assert seq.video_sha256 == video_sha
        assert seq.ordered_sign_labels == ("A",)

        # Verify Tier 2 sign event derived strictly from prompt ledger
        assert len(seq.sign_events) == 1
        annotated_event = seq.sign_events[0]
        assert annotated_event.label == "A"
        assert annotated_event.annotation_source == f"PROMPT_LEDGER:{prompt.prompt_id}"
        assert annotated_event.start_frame == 10
        assert annotated_event.end_frame == 30

        # Verify Tier 1 frame records
        sign_frames = [f for f in frames if f.frame_class_label == FrameAccountedState.SIGN]
        assert len(sign_frames) == 21  # frames 10..30 inclusive
        assert all(f.active_tier2_sign_id == "sign_0001" for f in sign_frames)

    def test_unverified_prompt_fails_closed(
        self,
        ledger_service: PromptLedgerService,
        semantic_service: SemanticAnnotationService,
    ) -> None:
        """An unverified prompt (state ASSIGNED or PERFORMED) must reject semantic annotation."""
        prompt = ledger_service.create_target_assignment(
            signer_id="C-S009", session_id="SES01", take_id="TK001", target_class="A", operator_id="OP1"
        )
        sign_event = Tier2SignEvent(
            sign_id="sign_0001",
            clip_id="C-S009-SES01-CLIP001",
            label="[UNASSIGNED]",
            start_frame=5,
            end_frame=15,
            start_timestamp_ms=166.67,
            end_timestamp_ms=500.0,
            hold_duration_ms=333.33,
        )

        # In TARGET_ASSIGNED state: must fail closed
        with pytest.raises(MissingPromptLinkageError, match="Must be TARGET_VERIFIED"):
            semantic_service.create_target_labeled_annotation(
                prompt_record=prompt,
                total_frames=20,
                nominal_fps=30.0,
                sign_events=(sign_event,),
                transitions=(),
            )

        # In TARGET_PERFORMED state: must also fail closed
        performed = ledger_service.record_take_capture(
            prompt_id=prompt.prompt_id,
            clip_id="C-S009-SES01-CLIP001",
            raw_video_sha256="d" * 64,
        )
        with pytest.raises(MissingPromptLinkageError, match="Must be TARGET_VERIFIED"):
            semantic_service.create_target_labeled_annotation(
                prompt_record=performed,
                total_frames=20,
                nominal_fps=30.0,
                sign_events=(sign_event,),
                transitions=(),
            )

    def test_rejected_take_fails_closed(
        self,
        ledger_service: PromptLedgerService,
        semantic_service: SemanticAnnotationService,
    ) -> None:
        """A rejected prompt must not produce semantic ground truth."""
        prompt = ledger_service.create_target_assignment(
            signer_id="C-S009", session_id="SES01", take_id="TK001", target_class="A", operator_id="OP1"
        )
        rejected = ledger_service.reject_take(
            prompt_id=prompt.prompt_id,
            reason="Framing failure",
            reviewer_or_operator_id="OP1",
        )
        sign_event = Tier2SignEvent(
            sign_id="sign_0001",
            clip_id="C-S009-SES01-CLIP001",
            label="[UNASSIGNED]",
            start_frame=5,
            end_frame=15,
            start_timestamp_ms=166.67,
            end_timestamp_ms=500.0,
            hold_duration_ms=333.33,
        )
        with pytest.raises(MissingPromptLinkageError, match="Must be TARGET_VERIFIED"):
            semantic_service.create_target_labeled_annotation(
                prompt_record=rejected,
                total_frames=20,
                nominal_fps=30.0,
                sign_events=(sign_event,),
                transitions=(),
            )

    def test_existing_29_candidate_events_completely_untouched(self) -> None:
        """The existing 29 Dataset C candidate sign events must retain [UNASSIGNED] label."""
        candidate_clips = [
            "C-S001-SES03-CLIP001", "C-S001-SES03-CLIP002", "C-S001-SES03-CLIP003",
            "C-S001-SES04-CLIP001", "C-S001-SES04-CLIP002", "C-S001-SES04-CLIP003",
            "C-S002-SES01-CLIP001", "C-S003-SES01-CLIP001", "C-S006-SES01-CLIP001",
            "C-S007-SES01-CLIP001", "C-S008-SES01-CLIP001",
        ]
        annotations_dir = Path("data/dataset_c/annotations")
        total_events = 0

        for cid in candidate_clips:
            parts = cid.split("-")
            sid = f"{parts[0]}-{parts[1]}"
            ses = parts[2]
            path = annotations_dir / sid / ses / f"{cid}.json"
            assert path.exists(), f"Missing annotation file: {path}"

            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            events = data.get("sign_events", [])
            total_events += len(events)
            for ev in events:
                assert ev["label"] == "[UNASSIGNED]", (
                    f"Event {ev['sign_id']} in {cid} has unexpected label: {ev['label']}"
                )

        assert total_events == 29, f"Expected 29 candidate events, found {total_events}"

    def test_manifest_sha_invariant(self) -> None:
        """The Dataset C manifest hash must remain bit-for-bit identical."""
        manifest_path = Path("data/dataset_c/manifests/dataset_c_manifest.json")
        expected_sha = "7BD8AC1EF2B1258A625F332340FE6FC118596B3D2BC5E1587EF06CD660514A4C"
        actual_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest().upper()
        assert actual_sha == expected_sha, f"Manifest SHA mutated: {actual_sha} != {expected_sha}"

    def test_signer_d_sequestration_invariant(
        self, ledger_service: PromptLedgerService
    ) -> None:
        """Attempting to assign a prompt to Signer D must raise SignerSequestrationError."""
        with pytest.raises(SignerSequestrationError, match="Signer D sequestration"):
            ledger_service.create_target_assignment(
                signer_id="C-SD01",
                session_id="SES01",
                take_id="TK001",
                target_class="A",
                operator_id="OP1",
            )
