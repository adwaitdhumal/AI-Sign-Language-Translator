#!/usr/bin/env python3
"""Stage 4 M8-F: Dataset C Multi-Tier Annotation Inspection and Validation CLI.

Inspects, validates, evaluates dual-pass consensus, and audits semantic completeness
for Dataset C clips according to Stage 4 M8-F protocol.

Usage:
    python backend/scripts/annotate_dataset_c.py --clip-id C-S001-SES03-CLIP001
    python backend/scripts/annotate_dataset_c.py --all-ses03
    python backend/scripts/annotate_dataset_c.py --all-ses03 --validate-semantic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from asl_translator.application.services.pilot_annotation_service import (
    SES03_METADATA,
    PilotAnnotationService,
)
from asl_translator.application.services.semantic_annotation_service import (
    SemanticAnnotationService,
)
from asl_translator.domain.temporal.consensus import evaluate_dual_pass_agreement
from asl_translator.infrastructure.ml.temporal.annotation_repository import (
    DEFAULT_ANNOTATION_ROOT,
    FileSystemAnnotationRepository,
)


def format_consensus_summary(consensus) -> str:
    """Format consensus metrics into human-readable text."""
    tiou_ref = f"{consensus.tiou_score:.4f} (ref >= {consensus.tiou_reference_threshold:.2f})"
    kappa_ref = f"{consensus.kappa_score:.4f} (ref >= {consensus.kappa_reference_threshold:.2f})"
    sem_ref = (
        f"{consensus.semantic_kappa_score:.4f} "
        f"(ref >= {consensus.semantic_kappa_reference_threshold:.2f})"
    )
    counts = f"Primary={consensus.event_count_primary}, Audit={consensus.event_count_audit}"
    lines = [
        f"  tIoU Score:           {tiou_ref} [{consensus.tiou_status}]",
        f"  Cohen's Kappa:        {kappa_ref} [{consensus.kappa_status}]",
        f"  Semantic Agreement:   {consensus.semantic_agreement_score:.4f}",
        f"  Semantic Kappa:       {sem_ref} [{consensus.semantic_kappa_status}]",
        f"  Event Count Delta:    {consensus.event_count_delta} ({counts})",
        f"  Disagreements Count:  {len(consensus.disagreements)}",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect and validate Dataset C multi-tier annotations."
    )
    parser.add_argument(
        "--clip-id",
        type=str,
        default=None,
        help="Specific clip ID to inspect (e.g., C-S001-SES03-CLIP001)",
    )
    parser.add_argument(
        "--all-ses03",
        action="store_true",
        help="Inspect all SES03 pilot clips",
    )
    parser.add_argument(
        "--validate-semantic",
        action="store_true",
        help="Check semantic ground truth completeness against K=24 static ASL alphabet",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=DEFAULT_ANNOTATION_ROOT,
        help="Root path of annotation repository",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional path to output results as JSON",
    )

    args = parser.parse_args()

    repo = FileSystemAnnotationRepository(root_dir=args.repo_dir)
    service = SemanticAnnotationService(repository=repo)
    pilot_service = PilotAnnotationService(repository=repo)

    target_clips: list[str] = []
    if args.clip_id:
        target_clips.append(args.clip_id)
    elif args.all_ses03:
        target_clips.extend(SES03_METADATA.keys())
    else:
        # Default: list all existing annotations in repository
        json_files = list(args.repo_dir.glob("*/*/*.json"))
        target_clips = [p.stem for p in json_files]
        if not target_clips:
            # Fallback to SES03 pilot metadata
            target_clips = list(SES03_METADATA.keys())

    print("=" * 80)
    print("STAGE 4 M8-F: DATASET C ANNOTATION INSPECTION & VALIDATION")
    print("GOVERNANCE: Dataset C is NOT admitted. Annotations are for QC calibration.")
    print("=" * 80)
    print(f"Target Clips ({len(target_clips)}): {target_clips}\n")

    results_data: list[dict] = []

    for cid in target_clips:
        print(f"--- Clip: {cid} ---")
        try:
            seq, frames = repo.load_sequence_annotation(cid)
            validation = service.validate_sequence(seq, frames, allow_unassigned=True)

            print(f"  Signer:              {seq.signer_id}")
            print(f"  Session:             {seq.session_id}")
            dur_str = f"{seq.total_duration_ms:.1f} ms @ {seq.nominal_fps:.1f} fps"
            print(f"  Total Frames:        {seq.total_frames} ({dur_str})")
            print(f"  Sign Events (Tier2): {len(seq.sign_events)}")
            print(f"  Transitions (Tier3): {len(seq.transitions)}")
            print(f"  Lexical Target:      {seq.lexical_target}")
            print(f"  Semantic State:      {validation.semantic_state.value}")
            print(f"  Verified GroundTruth:{validation.is_verified_ground_truth}")

            # Dual-pass consensus comparison (using pilot service dual pass)
            primary_map = pilot_service.build_primary_annotations()
            audit_map = pilot_service.build_audit_annotations()

            clip_result = {
                "clip_id": cid,
                "signer_id": seq.signer_id,
                "session_id": seq.session_id,
                "total_frames": seq.total_frames,
                "sign_events_count": len(seq.sign_events),
                "transitions_count": len(seq.transitions),
                "lexical_target": seq.lexical_target,
                "semantic_state": validation.semantic_state.value,
                "is_verified_ground_truth": validation.is_verified_ground_truth,
                "issues": list(validation.issues),
            }

            if cid in primary_map and cid in audit_map:
                p_seq, p_frames = primary_map[cid]
                a_seq, a_frames = audit_map[cid]
                consensus = evaluate_dual_pass_agreement(p_seq, a_seq, p_frames, a_frames)
                print("\n  Dual-Pass Consensus Metrics:")
                print(format_consensus_summary(consensus))
                clip_result["consensus"] = {
                    "tiou": consensus.tiou_score,
                    "kappa": consensus.kappa_score,
                    "semantic_agreement": consensus.semantic_agreement_score,
                    "semantic_kappa": consensus.semantic_kappa_score,
                    "disagreements_count": len(consensus.disagreements),
                }

            if args.validate_semantic and not validation.is_verified_ground_truth:
                unassigned = validation.unassigned_events_count
                print(f"  [SEMANTIC NOTICE] Clip retains placeholders ({unassigned} unassigned)")

            print()
            results_data.append(clip_result)

        except Exception as err:
            print(f"  ERROR loading/validating clip {cid}: {err}\n")
            results_data.append({"clip_id": cid, "error": str(err)})

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(results_data, indent=2), encoding="utf-8")
        print(f"Results written to: {args.json_output}")

    print("=" * 80)
    print("INSPECTION COMPLETE — DATASET C ADMISSION STATUS REMAINS UNCHANGED")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
