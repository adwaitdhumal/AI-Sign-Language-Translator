#!/usr/bin/env python3
"""Stage 4 M8-F: Dataset C Formal Disposition Proposal Generation CLI.

Generates immutable disposition proposals for Dataset C sessions (SES01, SES02, SES03)
and clips based on empirical QC and framing preflight findings.

GOVERNANCE MANDATES:
1. Generating or inspecting proposals NEVER mutates dataset manifests.
2. Manifest admission mutation is decoupled and safety-locked behind explicit
   governance authorization tokens.
3. Dataset C remains strictly unadmitted throughout M8-F.

Usage:
    python backend/scripts/propose_dataset_c_disposition.py
    python backend/scripts/propose_dataset_c_disposition.py --verify-manifest-sha
    python backend/scripts/propose_dataset_c_disposition.py --json-output proposals.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from asl_translator.application.services.dataset_c_disposition_service import (
    CANONICAL_MANIFEST_SHA256,
    DEFAULT_MANIFEST_PATH,
    DatasetCDispositionService,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate formal disposition proposals for Dataset C sessions and clips."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to Dataset C manifest file",
    )
    parser.add_argument(
        "--verify-manifest-sha",
        action="store_true",
        help="Verify canonical manifest SHA-256 integrity before generating proposals",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional path to output proposals as JSON",
    )

    args = parser.parse_args()

    service = DatasetCDispositionService(manifest_path=args.manifest)

    print("=" * 80)
    print("STAGE 4 M8-F: DATASET C FORMAL DISPOSITION PROPOSALS")
    print("GOVERNANCE: Generating proposals DOES NOT mutate dataset manifests.")
    print("=" * 80)

    # 1. Verify Manifest Integrity
    integrity_ok = service.verify_manifest_integrity()
    print(f"Manifest Path:         {args.manifest}")
    print(f"Canonical SHA-256:     {CANONICAL_MANIFEST_SHA256}")
    status_str = "PASSED (Bit-for-Bit Verified)" if integrity_ok else "FAILED/MODIFIED"
    print(f"Integrity Check:       {status_str}\n")

    if args.verify_manifest_sha and not integrity_ok:
        print(
            "[CRITICAL ERROR] Manifest SHA-256 does not match canonical baseline. Aborting.",
            file=sys.stderr,
        )
        return 1

    # 2. Generate Proposals
    manifest_data = service.load_manifest()
    session_proposals = service.generate_session_proposals(manifest_data)
    clip_proposals = service.generate_clip_proposals(manifest_data)

    print("--- Session Disposition Proposals (3) ---")
    for p in session_proposals:
        print(f"Proposal ID:      {p.proposal_id}")
        print(f"  Target:         {p.target_type} {p.target_id} (Signer: {p.signer_id})")
        print(f"  Current Status: {p.current_status}")
        print(f"  Proposed Status:{p.proposed_status}")
        print(f"  Proposal Label: {p.proposal_label}")
        print(f"  Authoritative:  {p.is_authoritative} (NON-AUTHORITATIVE PROPOSAL ONLY)")
        print(f"  Rationale:      {p.rationale}")
        print(f"  Requires Auth:  {p.requires_authorization} (External Governance Boundary Lock)")
        print()

    print("--- Session Disposition Proposals Summary ---")
    for p in session_proposals:
        print(f"  {p.target_id} -> {p.proposal_label}")
    print()

    print("--- Clip Disposition Proposals Summary ---")
    status_counts: dict[str, int] = {}
    for cp in clip_proposals:
        status_counts[cp.proposed_status] = status_counts.get(cp.proposed_status, 0) + 1
    for st, cnt in sorted(status_counts.items()):
        print(f"  {st.upper():15}: {cnt} clips")
    print(f"  Total Clip Proposals: {len(clip_proposals)}")
    print("  All clip proposals are strictly non-authoritative (is_authoritative=False).\n")

    if args.json_output:
        all_proposals = [asdict(p) for p in (session_proposals + clip_proposals)]
        out_payload = {
            "governance_status": "PROPOSAL_ONLY_UNAPPLIED_NON_AUTHORITATIVE",
            "manifest_sha256": CANONICAL_MANIFEST_SHA256,
            "manifest_mutated": False,
            "total_session_proposals": len(session_proposals),
            "total_clip_proposals": len(clip_proposals),
            "proposals": all_proposals,
        }
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        print(f"Proposals exported to: {args.json_output}\n")

    print("=" * 80)
    print("PROPOSAL AUDIT COMPLETE")
    print("MANIFEST STATE: dataset_c_manifest.json remains UNTOUCHED.")
    print("ADMISSION STATE: Dataset C is NOT ADMITTED.")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
