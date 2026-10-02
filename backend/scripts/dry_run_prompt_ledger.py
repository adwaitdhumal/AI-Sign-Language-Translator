#!/usr/bin/env python3
"""Synthetic Dry-Run Script for Stage 4 M8-I Target Ledger Infrastructure.

Demonstrates the complete end-to-end Target Ledger lifecycle and failure handling
using purely synthetic, in-memory/temporary artifacts.
DOES NOT RECORD REAL VIDEO. DOES NOT OPERATE HARDWARE.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

# Ensure backend/src is in sys.path
_script_dir = Path(__file__).resolve().parent
_backend_src = _script_dir.parent / "src"
if _backend_src.exists() and str(_backend_src) not in sys.path:
    sys.path.insert(0, str(_backend_src))

from asl_translator.application.services.prompt_ledger_service import (  # noqa: E402
    PromptLedgerService,
)
from asl_translator.application.services.semantic_annotation_service import (  # noqa: E402
    SemanticAnnotationService,
)
from asl_translator.domain.temporal.annotation_models import (  # noqa: E402
    Tier2SignEvent,
    Tier3Transition,
    TransitionType,
)
from asl_translator.domain.temporal.errors import (  # noqa: E402
    MissingPromptLinkageError,
)


def run_dry_run() -> None:
    """Execute synthetic dry-run demonstration."""
    print("=" * 80)
    print("STAGE 4 M8-I TARGET LEDGER — SYNTHETIC DRY-RUN DEMONSTRATION")
    print("=" * 80)
    print("NOTE: Zero camera hardware or real video recording involved.\n")

    with tempfile.TemporaryDirectory() as tmp_dir:
        ledger_path = Path(tmp_dir) / "synthetic_ledger.json"
        ledger_service = PromptLedgerService(ledger_path=ledger_path)
        semantic_service = SemanticAnnotationService()

        # Step 1: Pre-Recording Target Assignment
        print("STEP 1: Pre-Recording Target Assignment")
        prompt = ledger_service.create_target_assignment(
            signer_id="C-S009",
            session_id="SES01",
            take_id="TK001",
            target_class="A",
            operator_id="OP_LEAD_01",
            notes="Pilot synthetic take 001",
        )
        print(f"  Generated Prompt ID:  {prompt.prompt_id}")
        print(f"  Target Class:         {prompt.target_class}")
        print(f"  Initial State:        {prompt.verification_state.value}")
        print("  Status:               TARGET_ASSIGNED (Prompt generated BEFORE recording)\n")

        # Step 2: Synthetic Video Capture & Intake Linkage
        print("STEP 2: Synthetic Video Capture & Linkage")
        clip_id = "C-S009-SES01-CLIP001"
        synthetic_sha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        performed = ledger_service.record_take_capture(
            prompt_id=prompt.prompt_id,
            clip_id=clip_id,
            raw_video_sha256=synthetic_sha256,
            notes="Synthetic 1280x720@30fps video bound",
        )
        print(f"  Bound Clip ID:        {performed.clip_id}")
        print(f"  Bound Video SHA-256:  {performed.raw_video_sha256[:16]}...")
        print(f"  Updated State:        {performed.verification_state.value}\n")

        # Step 3: Failure Case Demonstration (Fail-Closed on Unverified Target)
        print("STEP 3: Failure Mode Demonstration — Fail-Closed Unverified Annotation")
        synthetic_event = Tier2SignEvent(
            sign_id="sign_0001",
            clip_id=clip_id,
            label="[UNASSIGNED]",
            start_frame=15,
            end_frame=45,
            start_timestamp_ms=500.0,
            end_timestamp_ms=1500.0,
            hold_duration_ms=1000.0,
        )
        try:
            semantic_service.create_target_labeled_annotation(
                prompt_record=performed,  # In TARGET_PERFORMED state (not yet human-verified)
                total_frames=60,
                nominal_fps=30.0,
                sign_events=(synthetic_event,),
                transitions=(),
            )
            raise AssertionError("Should have failed closed!")
        except MissingPromptLinkageError as e:
            print(f"  Expected Exception Caught: {e}")
            print("  Status: PASS (Unverified targets cannot produce semantic training data)\n")

        # Step 4: Human Performance Verification
        print("STEP 4: Human Performance Verification")
        verified = ledger_service.verify_take_performance(
            prompt_id=prompt.prompt_id,
            reviewer_id="REV_LEAD_01",
            reviewer_role="Project Owner",
            sign_event_id="sign_0001",
            notes="Signer cleanly performed 'A' with steady hold",
        )
        print(f"  Reviewer:             {verified.reviewer_id} ({verified.reviewer_role})")
        print(f"  Sign Event Bound:     {verified.sign_event_id}")
        print(f"  Updated State:        {verified.verification_state.value}\n")

        # Step 5: Authoritative Semantic Ground-Truth Derivation
        print("STEP 5: Authoritative Semantic Annotation Derivation")
        transition = Tier3Transition(
            transition_id="trans_0001",
            clip_id=clip_id,
            start_frame=0,
            end_frame=14,
            start_timestamp_ms=0.0,
            end_timestamp_ms=466.67,
            duration_ms=466.67,
            transition_type=TransitionType.ENTRY_FROM_REST,
            succeeding_sign_id="sign_0001",
        )
        seq, frame_records = semantic_service.create_target_labeled_annotation(
            prompt_record=verified,
            total_frames=60,
            nominal_fps=30.0,
            sign_events=(synthetic_event,),
            transitions=(transition,),
        )
        print(f"  Tier 4 Sequence ID:   {seq.sequence_id}")
        print(f"  Tier 4 Sign Labels:   {seq.ordered_sign_labels}")
        annotated_event = seq.sign_events[0]
        print(f"  Tier 2 Sign Label:    {annotated_event.label}")
        print(f"  Tier 2 Source:        {annotated_event.annotation_source}")
        sign_frames = [f for f in frame_records if f.frame_class_label.value == "SIGN"]
        print(f"  Tier 1 Sign Frames:   {len(sign_frames)} frames (frames 15..45)")
        print("  Status:               PASS (Authoritative semantic ground truth established!)\n")

    print("=" * 80)
    print("DRY-RUN COMPLETE: All lifecycle steps and fail-closed protections verified.")
    print("=" * 80)


if __name__ == "__main__":
    run_dry_run()
