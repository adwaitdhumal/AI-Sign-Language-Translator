#!/usr/bin/env python3
"""Stage 4 M1: Temporal Dataset Inspection & Feasibility Diagnostic CLI.

Analyzes continuous sequence recordings and reports essential temporal
feasibility statistics, interval distributions, and transition presence.

Usage:
    uv run python backend/scripts/inspect_temporal_dataset.py --dataset-path <path_to_sequences_dir>
    uv run python backend/scripts/inspect_temporal_dataset.py --synthetic-demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from asl_translator.application.services.inspect_temporal_dataset import (
    InspectTemporalDatasetService,
    TemporalDatasetInspectionReport,
)
from asl_translator.domain.temporal.models import (
    TemporalFrameInput,
    TemporalFrameState,
    TemporalSegment,
    TemporalSegmentType,
    TemporalSequence,
    TemporalSequenceMetadata,
)
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.temporal.local_dataset_adapter import (
    LocalTemporalDatasetAdapter,
)


def _generate_synthetic_sequences() -> list[TemporalSequence]:
    """Generate minimal in-memory synthetic sequences for validation and demonstration."""
    dummy_landmarks = tuple(NormalizedLandmark(x=0.05 * i, y=0.05 * i, z=0.0) for i in range(21))
    dummy_hand = NormalizedHand(landmarks=dummy_landmarks, handedness=Handedness.RIGHT)

    sequences: list[TemporalSequence] = []

    # Sequence 1: Signer S1 with real A -> B transition
    frames1: list[TemporalFrameInput] = []
    base_ts = 1_000_000_000  # 1.0s in ns
    dt_ns = 33_333_333  # ~30 FPS (33.33ms)

    for i in range(60):
        ts = base_ts + i * dt_ns
        is_detected = i % 15 != 0  # 4 missing hand frames
        frames1.append(
            TemporalFrameInput(
                frame_index=i,
                timestamp_ns=ts,
                delta_time_ms=33.33 if i > 0 else 0.0,
                is_hand_detected=is_detected,
                landmark_confidence=0.95 if is_detected else 0.0,
                hand=dummy_hand if is_detected else None,
                handedness=Handedness.RIGHT if is_detected else Handedness.UNKNOWN,
                feature_vector=tuple(0.01 * j for j in range(111)) if is_detected else None,
                feature_schema_version="4.0.0" if is_detected else None,
                frame_state=(
                    TemporalFrameState.VALID if is_detected else TemporalFrameState.NO_HAND_DETECTED
                ),
            )
        )

    segments1 = (
        TemporalSegment(
            segment_type=TemporalSegmentType.STEADY_STATE,
            label="A",
            start_frame=0,
            end_frame=24,
            start_timestamp_ns=base_ts,
            end_timestamp_ns=base_ts + 24 * dt_ns,
            confidence=0.98,
        ),
        TemporalSegment(
            segment_type=TemporalSegmentType.TRANSITION,
            label=None,
            start_frame=25,
            end_frame=34,
            start_timestamp_ns=base_ts + 25 * dt_ns,
            end_timestamp_ns=base_ts + 34 * dt_ns,
            confidence=0.85,
        ),
        TemporalSegment(
            segment_type=TemporalSegmentType.STEADY_STATE,
            label="B",
            start_frame=35,
            end_frame=59,
            start_timestamp_ns=base_ts + 35 * dt_ns,
            end_timestamp_ns=base_ts + 59 * dt_ns,
            confidence=0.96,
        ),
    )

    sequences.append(
        TemporalSequence(
            metadata=TemporalSequenceMetadata(
                signer_id="Signer01",
                session_id="Session01",
                sequence_id="Signer01_Session01_seq01",
                total_frames=60,
                fps=30.0,
                start_timestamp_ns=base_ts,
                end_timestamp_ns=base_ts + 59 * dt_ns,
            ),
            frames=tuple(frames1),
            segments=segments1,
        )
    )

    # Sequence 2: Signer S2 with B -> C transition
    frames2: list[TemporalFrameInput] = []
    base_ts2 = 2_000_000_000
    for i in range(50):
        ts = base_ts2 + i * dt_ns
        frames2.append(
            TemporalFrameInput(
                frame_index=i,
                timestamp_ns=ts,
                delta_time_ms=33.33 if i > 0 else 0.0,
                is_hand_detected=True,
                landmark_confidence=0.92,
                hand=dummy_hand,
                handedness=Handedness.RIGHT,
                feature_vector=tuple(0.02 * j for j in range(111)),
                feature_schema_version="4.0.0",
                frame_state=TemporalFrameState.VALID,
            )
        )

    segments2 = (
        TemporalSegment(
            segment_type=TemporalSegmentType.STEADY_STATE,
            label="B",
            start_frame=0,
            end_frame=20,
            start_timestamp_ns=base_ts2,
            end_timestamp_ns=base_ts2 + 20 * dt_ns,
            confidence=0.95,
        ),
        TemporalSegment(
            segment_type=TemporalSegmentType.TRANSITION,
            label=None,
            start_frame=21,
            end_frame=29,
            start_timestamp_ns=base_ts2 + 21 * dt_ns,
            end_timestamp_ns=base_ts2 + 29 * dt_ns,
            confidence=0.88,
        ),
        TemporalSegment(
            segment_type=TemporalSegmentType.STEADY_STATE,
            label="C",
            start_frame=30,
            end_frame=49,
            start_timestamp_ns=base_ts2 + 30 * dt_ns,
            end_timestamp_ns=base_ts2 + 49 * dt_ns,
            confidence=0.97,
        ),
    )

    sequences.append(
        TemporalSequence(
            metadata=TemporalSequenceMetadata(
                signer_id="Signer02",
                session_id="Session02",
                sequence_id="Signer02_Session02_seq01",
                total_frames=50,
                fps=30.0,
                start_timestamp_ns=base_ts2,
                end_timestamp_ns=base_ts2 + 49 * dt_ns,
            ),
            frames=tuple(frames2),
            segments=segments2,
        )
    )

    # Sequence 3: Signer S3
    frames3: list[TemporalFrameInput] = []
    base_ts3 = 3_000_000_000
    for i in range(45):
        ts = base_ts3 + i * dt_ns
        frames3.append(
            TemporalFrameInput(
                frame_index=i,
                timestamp_ns=ts,
                delta_time_ms=33.33 if i > 0 else 0.0,
                is_hand_detected=True,
                landmark_confidence=0.90,
                hand=dummy_hand,
                handedness=Handedness.RIGHT,
                feature_vector=tuple(0.03 * j for j in range(111)),
                feature_schema_version="4.0.0",
                frame_state=TemporalFrameState.VALID,
            )
        )

    segments3 = (
        TemporalSegment(
            segment_type=TemporalSegmentType.STEADY_STATE,
            label="C",
            start_frame=0,
            end_frame=44,
            start_timestamp_ns=base_ts3,
            end_timestamp_ns=base_ts3 + 44 * dt_ns,
            confidence=0.94,
        ),
    )

    sequences.append(
        TemporalSequence(
            metadata=TemporalSequenceMetadata(
                signer_id="Signer03",
                session_id="Session03",
                sequence_id="Signer03_Session03_seq01",
                total_frames=45,
                fps=30.0,
                start_timestamp_ns=base_ts3,
                end_timestamp_ns=base_ts3 + 44 * dt_ns,
            ),
            frames=tuple(frames3),
            segments=segments3,
        )
    )

    return sequences


def format_inspection_report(report: TemporalDatasetInspectionReport) -> str:
    """Format a diagnostic inspection report as clean, readable text."""
    lines: list[str] = [
        "==================================================================",
        "          STAGE 4 M1: TEMPORAL DATASET INSPECTION REPORT          ",
        "==================================================================",
        f"Feasibility Verdict: {report.feasibility_verdict}",
        "",
        "--- Dataset Summary ---",
        (
            f"Total Signers:           {report.total_signers} "
            f"({', '.join(report.signers) if report.signers else 'None'})"
        ),
        f"Total Sessions:          {report.total_sessions}",
        f"Total Sequences:         {report.total_sequences}",
        f"Total Frames:            {report.total_frames}",
        (
            f"Frames per Sequence:     min={report.frames_per_sequence_min}, "
            f"max={report.frames_per_sequence_max}, mean={report.frames_per_sequence_mean:.1f}"
        ),
        "",
        "--- Frame Timing & Quality ---",
        (
            f"Observed Frame Rate:     {report.observed_fps_mean:.1f} FPS"
            if report.observed_fps_mean
            else "Observed Frame Rate:     N/A"
        ),
        (
            f"Frame Delta (dt):        mean={report.delta_time_ms_mean:.2f} ms, "
            f"min={report.delta_time_ms_min:.2f} ms, max={report.delta_time_ms_max:.2f} ms"
            if report.delta_time_ms_mean
            else "Frame Delta (dt):        N/A"
        ),
        (
            f"Hand Detection Rate:     {report.hand_detection_rate:.1%} "
            f"({report.detected_hand_frames}/{report.total_frames} frames)"
        ),
        f"Missing Hand Frames:     {report.missing_hand_frames}",
        "",
        "--- Temporal Interval & Transition Breakdown ---",
        f"Steady-State Intervals:  {report.total_steady_state_intervals}",
        f"Transition Intervals:    {report.total_transition_intervals}",
        f"Neutral Intervals:       {report.total_neutral_intervals}",
        f"Inter-Sign Transitions:  {'YES' if report.has_inter_sign_transitions else 'NO'}",
        (
            "Observed Transitions:    "
            + (
                ", ".join(f"{a}->{b}" for a, b in report.transition_pairs)
                if report.transition_pairs
                else "None"
            )
        ),
        "",
        "--- Label Distribution ---",
    ]

    for label, count in sorted(report.label_distribution.items()):
        lines.append(f"  Sign '{label}': {count} interval(s)")

    lines.extend(
        [
            "",
            "--- Signer Distribution (Frames) ---",
        ]
    )
    for signer, frames in sorted(report.signer_distribution.items()):
        lines.append(f"  Signer '{signer}': {frames} frames")

    lines.extend(
        [
            "",
            "--- Feasibility Findings & Notes ---",
        ]
    )
    for note in report.feasibility_notes:
        lines.append(f"  * {note}")

    lines.append("==================================================================")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect and summarize temporal ASL dataset structure and feasibility."
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to directory of temporal sequence JSON files or manifest.",
    )
    parser.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Run inspection against synthetic continuous sequences for testing/demonstration.",
    )

    args = parser.parse_args()
    service = InspectTemporalDatasetService()

    if args.synthetic_demo or not args.dataset_path:
        print("[INFO] Running inspection in synthetic demonstration mode...")
        sequences = _generate_synthetic_sequences()
        report = service.inspect_sequences(sequences)
    else:
        path = Path(args.dataset_path)
        if not path.exists():
            print(f"[ERROR] Dataset path does not exist: {path}", file=sys.stderr)
            return 1
        adapter = LocalTemporalDatasetAdapter(path)
        report = service.inspect(adapter)

    print(format_inspection_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
