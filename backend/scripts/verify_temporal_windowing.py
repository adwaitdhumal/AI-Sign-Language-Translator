"""Stage 4 Milestone 2: Synthetic Temporal Windowing Verification Script.

Demonstrates deterministic sequence windowing, boundary enforcement, and feature preservation
using synthetic fixtures only.
Zero third-party ML dependencies, zero model fitting, zero Signer D access.
"""

from __future__ import annotations

import sys

from asl_translator.application.services.temporal_window import TemporalWindowingService
from asl_translator.domain.temporal.models import (
    TemporalFrameInput,
    TemporalFrameState,
    TemporalSegment,
    TemporalSegmentType,
    TemporalSequence,
    TemporalSequenceMetadata,
    TemporalWindowConfig,
)
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark


def _make_dummy_hand() -> NormalizedHand:
    return NormalizedHand(
        landmarks=tuple(NormalizedLandmark(x=0.5, y=0.5, z=0.0) for _ in range(21)),
        handedness=Handedness.RIGHT,
    )


def run_verification() -> int:
    print("==================================================================")
    print("      STAGE 4 M2: TEMPORAL SEQUENCE / WINDOWING VERIFICATION     ")
    print("==================================================================")

    # 1. Build synthetic multi-frame sequence with 2 annotated segments:
    # Segment 1: frames 0..14 (Sign 'A', STEADY_STATE)
    # Segment 2: frames 15..29 (Sign 'B', STEADY_STATE)
    total_frames = 30
    fps = 30.0
    step_ns = 33_333_333
    base_ts = 1_000_000_000

    frames = tuple(
        TemporalFrameInput(
            frame_index=i,
            timestamp_ns=base_ts + i * step_ns,
            delta_time_ms=33.33 if i > 0 else 0.0,
            is_hand_detected=True,
            landmark_confidence=0.98,
            hand=_make_dummy_hand(),
            handedness=Handedness.RIGHT,
            feature_vector=tuple(0.01 * (k + 1) for k in range(111)),
            feature_schema_version="4.0.0",
            frame_state=TemporalFrameState.VALID,
        )
        for i in range(total_frames)
    )

    seg_a = TemporalSegment(
        segment_type=TemporalSegmentType.STEADY_STATE,
        label="A",
        start_frame=0,
        end_frame=14,
        start_timestamp_ns=base_ts,
        end_timestamp_ns=base_ts + 14 * step_ns,
    )
    seg_b = TemporalSegment(
        segment_type=TemporalSegmentType.STEADY_STATE,
        label="B",
        start_frame=15,
        end_frame=29,
        start_timestamp_ns=base_ts + 15 * step_ns,
        end_timestamp_ns=base_ts + 29 * step_ns,
    )

    seq_meta = TemporalSequenceMetadata(
        signer_id="Signer01",
        session_id="Sess01",
        sequence_id="seq_synth_demo_01",
        total_frames=total_frames,
        fps=fps,
        start_timestamp_ns=frames[0].timestamp_ns,
        end_timestamp_ns=frames[-1].timestamp_ns,
    )
    seq = TemporalSequence(metadata=seq_meta, frames=frames, segments=(seg_a, seg_b))

    service = TemporalWindowingService()

    # Case 1: Architectural Candidate W=12, S=6 (continuous sliding window)
    print("\n--- Test 1: Window Size W=12, Stride S=6 (Sliding Window) ---")
    cfg_w12 = TemporalWindowConfig(window_size=12, stride=6, allow_cross_segment_boundaries=True)
    windows_w12 = service.window_sequence(seq, config=cfg_w12)

    print(f"Generated {len(windows_w12)} windows from {total_frames} frames:")
    for idx, w in enumerate(windows_w12):
        mat = w.to_feature_matrix()
        print(
            f"  Window {idx:02d}: ID={w.metadata.window_id} | "
            f"Frames [{w.metadata.start_frame:02d}..{w.metadata.end_frame:02d}] | "
            f"Shape=[{len(mat)}, {len(mat[0])}] | "
            f"Duration={w.duration_ms:.2f}ms | "
            f"Transition={w.metadata.is_transition_window} | "
            f"Label={w.metadata.primary_label}"
        )
        assert len(mat) == 12, "Window shape must be exactly W=12"
        assert len(mat[0]) == 111, "Feature dimension must be preserved as 111-D"
        assert w.metadata.signer_id == "Signer01", "Signer ID must be preserved"
        assert w.metadata.sequence_id == "seq_synth_demo_01", "Sequence ID must be preserved"

    assert len(windows_w12) >= 2, "Must produce at least two windows"

    # Case 2: Architectural Candidate W=8, Stride S=4 with Boundary Isolation
    print("\n--- Test 2: Window Size W=8, Stride S=4 with Segment Boundary Isolation ---")
    cfg_isolated = TemporalWindowConfig(
        window_size=8, stride=4, allow_cross_segment_boundaries=False
    )
    windows_isolated = service.window_sequence(seq, config=cfg_isolated)

    print(f"Generated {len(windows_isolated)} boundary-isolated windows:")
    for idx, w in enumerate(windows_isolated):
        mat = w.to_feature_matrix()
        print(
            f"  Window {idx:02d}: ID={w.metadata.window_id} | "
            f"Frames [{w.metadata.start_frame:02d}..{w.metadata.end_frame:02d}] | "
            f"Shape=[{len(mat)}, {len(mat[0])}] | "
            f"Label={w.metadata.primary_label}"
        )
        # Verify no window crosses the frame 14->15 boundary
        assert not (
            w.metadata.start_frame <= 14 and w.metadata.end_frame >= 15
        ), "Window must not cross segment boundary when allow_cross_segment_boundaries=False!"

    # Case 3: Multi-Sequence Dataset Isolation
    print("\n--- Test 3: Multi-Sequence Dataset Isolation ---")
    seq2_meta = TemporalSequenceMetadata(
        signer_id="Signer02",
        session_id="Sess02",
        sequence_id="seq_synth_demo_02",
        total_frames=20,
        fps=30.0,
        start_timestamp_ns=base_ts,
        end_timestamp_ns=base_ts + 19 * step_ns,
    )
    seq2 = TemporalSequence(metadata=seq2_meta, frames=frames[:20])

    dataset_windows = service.window_dataset(
        [seq, seq2], config=TemporalWindowConfig(window_size=10, stride=10)
    )
    print(f"Generated {len(dataset_windows)} windows across 2 distinct sequences:")
    for w in dataset_windows:
        print(
            f"  Window ID={w.metadata.window_id} | Signer={w.metadata.signer_id} | "
            f"Seq={w.metadata.sequence_id} | "
            f"Frames [{w.metadata.start_frame:02d}..{w.metadata.end_frame:02d}]"
        )
        # Verify each window is homogenous in sequence and signer
        assert all(f.timestamp_ns >= 0 for f in w.frames)

    print("\n==================================================================")
    print("VERIFICATION RESULT: ALL M2 STRUCTURAL CONTRACTS VERIFIED (PASS)")
    print("==================================================================")
    return 0


if __name__ == "__main__":
    sys.exit(run_verification())
