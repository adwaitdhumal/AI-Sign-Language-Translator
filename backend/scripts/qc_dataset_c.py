#!/usr/bin/env python3
"""Stage 4 M8-A Dataset C Non-Destructive Quality Control and Admission Audit Tool.

Inspects candidate clips, executes Capture QC, Annotation Structural Linting,
and Tracking Quality diagnostics, and generates formal admission evaluation reports
WITHOUT mutating candidate admission states in the dataset manifest.

GOVERNANCE INVARIANT:
- Non-destructive execution only.
- Raw video recordings are strictly read-only.
- Manifest candidate status is never silently altered.
- Final admission remains subject to Senior Lead review and approval.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

# Ensure backend/src is in sys.path
_script_dir = Path(__file__).resolve().parent
_backend_src = _script_dir.parent / "src"
if _backend_src.exists() and str(_backend_src) not in sys.path:
    sys.path.insert(0, str(_backend_src))

from asl_translator.application.services.dataset_c_qc import DatasetCQCCoordinator  # noqa: E402
from asl_translator.application.services.pilot_annotation_service import (  # noqa: E402
    PilotAnnotationService,
)
from asl_translator.infrastructure.ml.temporal.annotation_repository import (  # noqa: E402
    FileSystemAnnotationRepository,
)

DEFAULT_MANIFEST_PATH = Path("data/dataset_c/manifests/dataset_c_manifest.json")
DEFAULT_ANNOTATION_DIR = Path("data/dataset_c/annotations")


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load and parse existing Dataset C manifest."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def run_qc_audit(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    annotation_dir: Path = DEFAULT_ANNOTATION_DIR,
    clip_id_filter: str | None = None,
    session_id_filter: str | None = None,
    output_report_path: Path | None = None,
) -> dict[str, Any]:
    """Execute non-destructive QC audit across candidate clips."""
    manifest = load_manifest(manifest_path)
    clips = manifest.get("clips", [])

    if session_id_filter:
        clips = [c for c in clips if c.get("session_id") == session_id_filter]

    if clip_id_filter:
        clips = [c for c in clips if c.get("clip_id") == clip_id_filter]

    coordinator = DatasetCQCCoordinator()
    annotation_repo = FileSystemAnnotationRepository(annotation_dir)

    evaluations: list[dict[str, Any]] = []

    print("=" * 70)
    print("STAGE 4 M8-A DATASET C QUALITY CONTROL & ADMISSION AUDIT")
    print("=" * 70)
    print(f"Manifest:       {manifest_path}")
    print(f"Total Evaluated: {len(clips)} clip(s)")
    print("Execution Mode: NON-DESTRUCTIVE (No manifest mutations permitted)")
    print("=" * 70)

    for clip in clips:
        cid = clip.get("clip_id", "UNKNOWN")
        session = clip.get("session_id", "UNKNOWN")
        signer = clip.get("signer_id", "UNKNOWN")

        # Check if annotation exists
        seq_ann = None
        frame_recs = None
        tracking_confs = None
        tiou_score = None
        kappa_score = None

        if annotation_repo.has_annotation(cid):
            try:
                seq_ann, frame_recs = annotation_repo.load_sequence_annotation(cid)
                if frame_recs:
                    tracking_confs = [
                        f.landmark_tracking_confidence for f in frame_recs if f.hand_detected
                    ]
                if seq_ann.provenance.audit_pass_stage == "PASS_2_AUDITED" and cid in (
                    "C-S001-SES03-CLIP001",
                    "C-S001-SES03-CLIP002",
                    "C-S001-SES03-CLIP003",
                ):
                    pilot_service = PilotAnnotationService(annotation_repo)
                    consensus = pilot_service.evaluate_dual_pass_consensus(cid)
                    tiou_score = consensus.tiou_score
                    kappa_score = consensus.kappa_score
            except Exception as err:
                print(f"[{cid}] Warning: failed to load annotation: {err}")

        evaluation = coordinator.evaluate_clip_admission(
            clip_metadata=clip,
            sequence_annotation=seq_ann,
            frame_records=frame_recs if frame_recs else None,
            tracking_confidences=tracking_confs,
            tiou_score=tiou_score,
            kappa_score=kappa_score,
        )

        eval_dict = asdict(evaluation)
        evaluations.append(eval_dict)

        curr_adm = clip.get("admission_status", "pending")
        curr_qc = clip.get("qc_status", "candidate")
        ann_status = "EXISTS" if seq_ann is not None else "NOT FOUND"
        audit_status = (
            f"VERIFIED ({seq_ann.provenance.audit_pass_stage})"
            if seq_ann is not None and seq_ann.provenance.audit_pass_stage == "PASS_2_AUDITED"
            else "PENDING"
        )

        print(f"\nCLIP:           {cid} ({signer} / {session})")
        print(f"Current Status: {curr_adm} | QC Status: {curr_qc}")
        print(f"Annotation:     {ann_status} | Audit: {audit_status}")
        print(f"Capture QC:     {'PASS' if evaluation.capture_qc.passed else 'FAIL'}")
        if not evaluation.capture_qc.passed:
            for r in evaluation.capture_qc.reasons:
                print(f"  - {r}")

        if evaluation.tracking_qc is not None:
            tqc = evaluation.tracking_qc
            print(
                f"Tracking QC:    {'PASS' if tqc.passed else 'FAIL'} "
                f"(High-conf ratio: {tqc.high_confidence_ratio:.1%})"
            )
            if not tqc.passed:
                for r in tqc.reasons:
                    print(f"  - {r}")
        else:
            print("Tracking QC:    NOT YET PERFORMED")

        if evaluation.annotation_qc is not None:
            print(f"Annotation QC:  {'PASS' if evaluation.annotation_qc.passed else 'FAIL'}")
            if not evaluation.annotation_qc.passed:
                for r in evaluation.annotation_qc.reasons:
                    print(f"  - {r}")
        else:
            print("Annotation QC:  NOT YET PERFORMED")

        if evaluation.consensus_qc is not None:
            cqc = evaluation.consensus_qc
            tiou_str = f"{cqc.tiou_score:.3f}" if cqc.tiou_score is not None else "N/A"
            kappa_str = f"{cqc.kappa_score:.3f}" if cqc.kappa_score is not None else "N/A"
            gate_desc = "YES" if cqc.is_production_gate else "NO (PROVISIONAL / UNDER REVIEW)"
            print(f"Consensus QC:   {'CALCULATED' if cqc.passed else 'PENDING'}")
            print(
                f"  - tIoU: {tiou_str} (ref >= {cqc.tiou_threshold:.2f}) "
                f"[{cqc.tiou_threshold_status}]"
            )
            print(
                f"  - Kappa: {kappa_str} (ref >= {cqc.kappa_threshold:.2f}) "
                f"[{cqc.kappa_threshold_status}]"
            )
            print(f"  - Production Gate: {gate_desc}")
        else:
            print("Consensus QC:   NOT YET PERFORMED (Dual-pass audit pending)")

        print(f"QC Recommendation: {evaluation.recommendation}")
        print(
            f"Admission Proposal: {evaluation.admission_proposal_status} "
            "(Pending Senior Lead authorization)"
        )
        for note in evaluation.provisional_notes:
            print(f"  [Note] {note}")

    print("\n" + "=" * 70)
    print("AUDIT SUMMARY & GOVERNANCE CONFIRMATION")
    print("=" * 70)
    print("Dataset C admission: NOT PERFORMED (Candidate proposals only)")
    print("Manifest status:     UNCHANGED (All clips strictly remain candidate / pending)")
    print("Senior Lead review:  REQUIRED before any admission transitions can occur.")
    print("=" * 70)

    report = {
        "manifest_path": str(manifest_path),
        "total_clips_evaluated": len(clips),
        "evaluations": evaluations,
        "manifest_mutation_authorized": False,
    }

    if output_report_path:
        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        output_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved evaluation report to: {output_report_path}")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Dataset C Non-Destructive Quality Control CLI")
    parser.add_argument(
        "--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Path to manifest JSON"
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATION_DIR,
        help="Path to annotations directory",
    )
    parser.add_argument("--clip-id", type=str, default=None, help="Filter by specific clip ID")
    parser.add_argument(
        "--session", type=str, default=None, help="Filter by session ID (e.g. SES03)"
    )
    parser.add_argument(
        "--report-out", type=Path, default=None, help="Path to save JSON evaluation report"
    )

    args = parser.parse_args()

    try:
        run_qc_audit(
            manifest_path=args.manifest,
            annotation_dir=args.annotations,
            clip_id_filter=args.clip_id,
            session_id_filter=args.session,
            output_report_path=args.report_out,
        )
        return 0
    except Exception as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
