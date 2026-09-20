#!/usr/bin/env python3
"""Generate and persist Stage 4 M8-B controlled pilot annotations for SES03.

Constructs multi-tier pilot annotations (Tiers 1, 2, 3, 4 with provenance)
for the three SES03 pilot recordings, evaluates dual-pass consensus,
and saves the artifacts to disk using FileSystemAnnotationRepository.

GOVERNANCE INVARIANTS:
1. SES03 remains pilot data (not production ground truth).
2. Semantic labels remain strictly [UNASSIGNED].
3. Lexical targets remain strictly [UNVERIFIED_PILOT_SEQUENCE].
4. Raw videos and manifest are strictly unmodified.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure backend/src is on sys.path
_script_dir = Path(__file__).resolve().parent
_backend_src = _script_dir.parent / "src"
if _backend_src.exists() and str(_backend_src) not in sys.path:
    sys.path.insert(0, str(_backend_src))

from asl_translator.application.services.pilot_annotation_service import (  # noqa: E402
    PilotAnnotationService,
)
from asl_translator.infrastructure.ml.temporal.annotation_repository import (  # noqa: E402
    DEFAULT_ANNOTATION_ROOT,
    FileSystemAnnotationRepository,
)


def run_generate_pilot_annotations(
    annotation_root: Path = DEFAULT_ANNOTATION_ROOT,
) -> None:
    """Generate and persist SES03 pilot annotations and display consensus metrics."""
    print("=" * 70)
    print("STAGE 4 M8-B SES03 CONTROLLED PILOT ANNOTATION GENERATION")
    print("=" * 70)
    print(f"Target Directory: {annotation_root}")
    print("Semantic Policy:  STRICTLY [UNASSIGNED] labels")
    print("Lexical Target:   STRICTLY [UNVERIFIED_PILOT_SEQUENCE]")
    print("Audit Pass Stage: PASS_2_AUDITED (Independent Human Audit)")
    print("=" * 70)

    repo = FileSystemAnnotationRepository(root_dir=annotation_root)
    service = PilotAnnotationService(repository=repo)

    saved = service.persist_pilot_annotations(use_audit_pass=True)
    print(f"\nSuccessfully generated and persisted {len(saved)} pilot clip annotations:")
    for cid, path in saved.items():
        print(f"  - [{cid}] -> {path}")

    print("\n" + "=" * 70)
    print("DUAL-PASS CONSENSUS EVALUATION & CALIBRATION METRICS")
    print("=" * 70)

    for cid in saved:
        consensus = service.evaluate_dual_pass_consensus(cid)
        print(f"\nCLIP: {cid}")
        print(f"  Primary Annotator: {consensus.primary_annotator_id} (Pass 1)")
        print(f"  Audit Annotator:   {consensus.audit_annotator_id} (Pass 2)")
        print(
            f"  tIoU:              {consensus.tiou_score:.4f} "
            f"(reference target >= {consensus.tiou_reference_threshold:.2f}) "
            f"[{consensus.tiou_status}]"
        )
        print(
            f"  Cohen's Kappa:     {consensus.kappa_score:.4f} "
            f"(reference target >= {consensus.kappa_reference_threshold:.2f}) "
            f"[{consensus.kappa_status}]"
        )
        gate_desc = "YES" if consensus.is_production_gate else "NO (Calibration Only)"
        print(f"  Production Gate:   {gate_desc}")
        print(
            f"  Event Count (P/A): {consensus.event_count_primary} / {consensus.event_count_audit}"
        )
        print(f"  Frame Disagreements: {consensus.frame_state_disagreements_count}")
        print(f"  Boundary Deltas:   {len(consensus.boundary_deltas)} paired event(s)")
        for d in consensus.boundary_deltas:
            tol_str = (
                "WITHIN TOLERANCE (<= +-3f / +-50ms)"
                if d.is_fully_within_tolerance
                else "EXCEEDS TOLERANCE"
            )
            print(
                f"    - Event {d.sign_index} ({d.event_id_primary}): "
                f"start_delta={d.start_frame_delta:+d}f ({d.start_ms_delta:+.1f}ms), "
                f"end_delta={d.end_frame_delta:+d}f ({d.end_ms_delta:+.1f}ms) [{tol_str}]"
            )

    print("\n" + "=" * 70)
    print("PILOT GENERATION COMPLETE")
    print("=" * 70)


def main() -> int:
    parser = argparse.ArgumentParser(description="SES03 Controlled Pilot Annotation Generator")
    parser.add_argument(
        "--annotations-dir",
        type=Path,
        default=DEFAULT_ANNOTATION_ROOT,
        help="Path to output annotations directory",
    )
    args = parser.parse_args()

    try:
        run_generate_pilot_annotations(annotation_root=args.annotations_dir)
        return 0
    except Exception as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
