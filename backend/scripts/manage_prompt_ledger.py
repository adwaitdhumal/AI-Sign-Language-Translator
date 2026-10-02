#!/usr/bin/env python3
"""Stage 4 M8-I Prompt / Target Ledger Operator Management CLI.

Provides controlled operator workflows to pre-assign targets before recording,
bind physical video takes to prompt records, verify human performance, and inspect
the ledger. Does NOT operate cameras or collect video automatically.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Ensure backend/src is in sys.path
_script_dir = Path(__file__).resolve().parent
_backend_src = _script_dir.parent / "src"
if _backend_src.exists() and str(_backend_src) not in sys.path:
    sys.path.insert(0, str(_backend_src))

from asl_translator.application.services.prompt_ledger_service import (  # noqa: E402
    DEFAULT_LEDGER_PATH,
    PromptLedgerService,
)
from asl_translator.domain.temporal.prompt_models import (  # noqa: E402
    PromptTargetState,
    TargetType,
)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        description="Dataset C Prompt / Target Ledger Operator Management CLI"
    )
    parser.add_argument(
        "--ledger-path",
        type=Path,
        default=DEFAULT_LEDGER_PATH,
        help=f"Path to prompt ledger JSON (default: {DEFAULT_LEDGER_PATH})",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: assign
    assign_p = subparsers.add_parser("assign", help="Pre-assign a target before recording")
    assign_p.add_argument("--signer", required=True, help="Signer ID (e.g. C-S009)")
    assign_p.add_argument("--session", required=True, help="Session ID (e.g. SES01)")
    assign_p.add_argument("--take", required=True, help="Take ID (e.g. TK001)")
    assign_p.add_argument("--target", required=True, help="Target class letter (A..Y, excluding J/Z)")
    assign_p.add_argument("--operator", required=True, help="Operator ID establishing target")
    assign_p.add_argument(
        "--type",
        choices=[t.value for t in TargetType],
        default=TargetType.STATIC_ASL_LETTER.value,
        help="Target modality type",
    )
    assign_p.add_argument("--notes", default="", help="Optional notes")

    # Subcommand: bind-capture
    bind_p = subparsers.add_parser("bind-capture", help="Bind recorded video take to prompt")
    bind_p.add_argument("--prompt-id", required=True, help="Prompt ID to bind")
    bind_p.add_argument("--clip-id", required=True, help="Resulting Clip ID")
    bind_p.add_argument("--sha256", required=True, help="Raw video SHA-256")
    bind_p.add_argument("--notes", default="", help="Optional capture notes")

    # Subcommand: verify
    verify_p = subparsers.add_parser("verify", help="Human performance verification")
    verify_p.add_argument("--prompt-id", required=True, help="Prompt ID to verify")
    verify_p.add_argument("--reviewer", required=True, help="Reviewer ID")
    verify_p.add_argument("--role", required=True, help="Reviewer role (e.g. 'Project Owner')")
    verify_p.add_argument("--sign-id", default=None, help="Tier 2 sign event ID (e.g. sign_0001)")
    verify_p.add_argument("--notes", default="", help="Review notes")

    # Subcommand: reject
    reject_p = subparsers.add_parser("reject", help="Reject a take or performance")
    reject_p.add_argument("--prompt-id", required=True, help="Prompt ID to reject")
    reject_p.add_argument("--reason", required=True, help="Rejection rationale")
    reject_p.add_argument("--operator", required=True, help="Operator or reviewer ID")

    # Subcommand: cancel
    cancel_p = subparsers.add_parser("cancel", help="Cancel or abandon a take before completion")
    cancel_p.add_argument("--prompt-id", required=True, help="Prompt ID to cancel")
    cancel_p.add_argument("--reason", required=True, help="Cancellation rationale")
    cancel_p.add_argument("--operator", required=True, help="Operator ID")

    # Subcommand: list
    list_p = subparsers.add_parser("list", help="List ledger prompt records")
    list_p.add_argument("--signer", default=None, help="Filter by signer ID")
    list_p.add_argument("--session", default=None, help="Filter by session ID")
    list_p.add_argument(
        "--state",
        choices=[s.value for s in PromptTargetState],
        default=None,
        help="Filter by verification state",
    )

    # Subcommand: show
    show_p = subparsers.add_parser("show", help="Display details for a single prompt")
    show_p.add_argument("--prompt-id", required=True, help="Prompt ID to display")

    return parser


def main() -> None:
    """Execute CLI command."""
    parser = build_parser()
    args = parser.parse_args()

    service = PromptLedgerService(ledger_path=args.ledger_path)

    if args.command == "assign":
        rec = service.create_target_assignment(
            signer_id=args.signer,
            session_id=args.session,
            take_id=args.take,
            target_class=args.target,
            operator_id=args.operator,
            target_type=TargetType(args.type),
            notes=args.notes,
        )
        print(f"SUCCESS: Created target assignment {rec.prompt_id}")
        print(json.dumps(rec.to_dict(), indent=2))

    elif args.command == "bind-capture":
        rec = service.record_take_capture(
            prompt_id=args.prompt_id,
            clip_id=args.clip_id,
            raw_video_sha256=args.sha256,
            notes=args.notes,
        )
        print(f"SUCCESS: Bound video capture to {rec.prompt_id}")
        print(json.dumps(rec.to_dict(), indent=2))

    elif args.command == "verify":
        rec = service.verify_take_performance(
            prompt_id=args.prompt_id,
            reviewer_id=args.reviewer,
            reviewer_role=args.role,
            sign_event_id=args.sign_id,
            notes=args.notes,
        )
        print(f"SUCCESS: Performance verified for {rec.prompt_id}")
        print(json.dumps(rec.to_dict(), indent=2))

    elif args.command == "reject":
        rec = service.reject_take(
            prompt_id=args.prompt_id,
            reason=args.reason,
            reviewer_or_operator_id=args.operator,
        )
        print(f"SUCCESS: Rejected take {rec.prompt_id}")
        print(json.dumps(rec.to_dict(), indent=2))

    elif args.command == "cancel":
        rec = service.cancel_take(
            prompt_id=args.prompt_id,
            reason=args.reason,
            operator_id=args.operator,
        )
        print(f"SUCCESS: Cancelled take {rec.prompt_id}")
        print(json.dumps(rec.to_dict(), indent=2))

    elif args.command == "list":
        prompts = service.list_prompts(
            signer_id=args.signer,
            session_id=args.session,
            state=PromptTargetState(args.state) if args.state else None,
        )
        print(f"Total prompt records: {len(prompts)}")
        print(
            f"{'Prompt ID':<32} | {'Signer':<7} | {'Ses':<5} | {'Take':<6} | "
            f"{'Target':<6} | {'State':<18} | {'Clip ID'}"
        )
        print("-" * 95)
        for p in prompts:
            clip_str = p.clip_id or "[unbound]"
            print(
                f"{p.prompt_id:<32} | {p.signer_id:<7} | {p.session_id:<5} | {p.take_id:<6} | "
                f"{p.target_class:<6} | {p.verification_state.value:<18} | {clip_str}"
            )

    elif args.command == "show":
        rec = service.get_prompt(args.prompt_id)
        if not rec:
            print(f"ERROR: Prompt '{args.prompt_id}' not found in ledger.")
            sys.exit(1)
        print(json.dumps(rec.to_dict(), indent=2))


if __name__ == "__main__":
    main()

