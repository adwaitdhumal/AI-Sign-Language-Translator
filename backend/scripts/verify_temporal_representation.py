#!/usr/bin/env python3
"""Stage 4 Milestone 3 Synthetic Temporal Representation Verification Script.

Demonstrates and verifies:
1. FeatureVectorTemporalRepresentation ([W, 111], schema 4.0.0)
2. LandmarkTemporalRepresentation ([W, 63], raw 3D landmarks)
3. Deterministic repeated transformation and frame ordering
4. Strict missing-hand rejection (zero silent padding/fabrication)
5. Model-ingress input contract validation
6. StubTemporalModelAdapter evaluation and typed prediction emission
7. Permanent Signer D sequestration invariant enforcement
8. End-to-end pipeline: Window -> Representation -> ModelInput -> ModelPort -> Prediction

Uses EXCLUSIVELY synthetic data. Zero real dataset or Signer D access.
"""

from __future__ import annotations

import sys

from asl_translator.application.services.temporal_representation import (
    FeatureVectorTemporalRepresentation,
    LandmarkTemporalRepresentation,
)
from asl_translator.domain.temporal.builder import TemporalWindowBuilder
from asl_translator.domain.temporal.errors import (
    SignerSequestrationError,
    UnresolvedMissingHandError,
)
from asl_translator.domain.temporal.models import (
    TemporalFrameInput,
    TemporalFrameState,
    TemporalSequence,
    TemporalSequenceMetadata,
    TemporalWindow,
    TemporalWindowConfig,
    TemporalWindowMetadata,
)
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.temporal.stub_model_adapter import StubTemporalModelAdapter


def _make_synthetic_hand() -> NormalizedHand:
    return NormalizedHand(
        landmarks=tuple(
            NormalizedLandmark(x=float(i) * 0.04, y=float(i) * 0.03, z=0.0) for i in range(21)
        ),
        handedness=Handedness.RIGHT,
    )


def _make_synthetic_frame(
    index: int,
    ts_ns: int,
    detected: bool = True,
    dim: int = 111,
    schema: str = "4.0.0",
) -> TemporalFrameInput:
    hand = _make_synthetic_hand() if detected else None
    fv = tuple(float(j + 1) * 0.01 for j in range(dim)) if detected else None
    return TemporalFrameInput(
        frame_index=index,
        timestamp_ns=ts_ns,
        delta_time_ms=33.33 if index > 0 else 0.0,
        is_hand_detected=detected,
        landmark_confidence=0.95 if detected else 0.0,
        hand=hand,
        handedness=Handedness.RIGHT if detected else Handedness.UNKNOWN,
        feature_vector=fv,
        feature_schema_version=schema if detected else None,
        frame_state=TemporalFrameState.VALID if detected else TemporalFrameState.NO_HAND_DETECTED,
    )


def _build_synthetic_window(
    w: int = 12,
    signer: str = "Signer01",
    missing_indices: set[int] | None = None,
) -> TemporalWindow:
    missing = missing_indices or set()
    frames = tuple(
        _make_synthetic_frame(
            i,
            1_000_000_000 + i * 33_333_333,
            detected=(i not in missing),
        )
        for i in range(w)
    )
    meta = TemporalWindowMetadata(
        window_id=f"seq_synth_{signer}_w0000_{frames[0].frame_index}_{frames[-1].frame_index}",
        signer_id=signer,
        session_id="Sess01",
        sequence_id="seq_synth_01",
        window_index=0,
        start_frame=frames[0].frame_index,
        end_frame=frames[-1].frame_index,
        start_timestamp_ns=frames[0].timestamp_ns,
        end_timestamp_ns=frames[-1].timestamp_ns,
        window_size=w,
        stride=1,
        feature_schema_version="4.0.0",
        feature_dimension=111,
        missing_hand_count=len(missing),
    )
    return TemporalWindow(metadata=meta, frames=frames)


def main() -> int:
    print("=" * 70)
    print("   STAGE 4 M3: TEMPORAL REPRESENTATION & MODEL INTERFACE VERIFICATION   ")
    print("=" * 70)

    # 1. Feature-Vector Representation ([12, 111])
    print("\n--- Test 1: Feature-Vector Representation [W=12, D=111] (Schema 4.0.0) ---")
    window_w12 = _build_synthetic_window(w=12)
    rep_fv = FeatureVectorTemporalRepresentation(target_feature_schema="4.0.0")
    model_input_fv = rep_fv.transform(window_w12)

    print(f"Window ID: {model_input_fv.window_id}")
    print(f"Representation: {model_input_fv.representation_name}")
    print(f"Tensor Shape: {model_input_fv.shape} (Expected: (12, 111))")
    print(f"Schema Version: {model_input_fv.feature_schema_version}")
    print(f"Duration: {model_input_fv.duration_ms:.2f} ms")
    assert model_input_fv.shape == (12, 111), "Shape mismatch on FeatureVector representation"
    assert model_input_fv.feature_schema_version == "4.0.0"

    # 2. Raw Landmark Representation ([12, 63])
    print("\n--- Test 2: Raw 3D Landmark Representation [W=12, D=63] ---")
    rep_lm = LandmarkTemporalRepresentation()
    model_input_lm = rep_lm.transform(window_w12)

    print(f"Representation: {model_input_lm.representation_name}")
    print(f"Tensor Shape: {model_input_lm.shape} (Expected: (12, 63))")
    assert model_input_lm.shape == (12, 63), "Shape mismatch on Landmark representation"

    # 3. Determinism & Frame Ordering
    print("\n--- Test 3: Deterministic Conversion & Frame Ordering ---")
    t1 = rep_fv.transform(window_w12)
    t2 = rep_fv.transform(window_w12)
    assert t1 == t2, "Non-deterministic transformation output detected"
    print("Deterministic conversion verified: t1 == t2 (bitwise identical)")

    for k in range(12):
        assert t1.features[k] == window_w12.frames[k].feature_vector
    print(
        "Temporal frame ordering verified: row[k] == frame[k].feature_vector for all k in [0..11]"
    )

    # 4. Missing-Hand Rejection (No Silent Padding)
    print("\n--- Test 4: Strict Missing-Hand Rejection (Zero Silent Padding) ---")
    window_missing = _build_synthetic_window(w=12, missing_indices={3})
    try:
        rep_fv.transform(window_missing)
        print("FAIL: Expected UnresolvedMissingHandError but transform succeeded!")
        return 1
    except UnresolvedMissingHandError as e:
        print(f"PASS: Correctly raised UnresolvedMissingHandError:\n  -> {e}")

    try:
        rep_lm.transform(window_missing)
        print("FAIL: Expected UnresolvedMissingHandError on landmark representation!")
        return 1
    except UnresolvedMissingHandError as e:
        print(
            f"PASS: Landmark representation correctly raised UnresolvedMissingHandError:\n  -> {e}"
        )

    # 5. Signer D Permanent Sequestration Invariant (and custom split invariant)
    print("\n--- Test 5: Signer D Sequestration Invariant ---")
    window_d = _build_synthetic_window(w=12, signer="D")
    try:
        rep_fv.transform(window_d)
        print("FAIL: Expected SignerSequestrationError but Signer D window was transformed!")
        return 1
    except SignerSequestrationError as e:
        print(
            f"PASS: Representation layer blocked Signer D via split_def.is_signer_sealed:\n  -> {e}"
        )

    # Verify custom split definition dynamically configures sealed signers
    from asl_translator.domain.temporal.models import SignerSplitDefinition

    custom_split = SignerSplitDefinition(sealed_signers=frozenset({"SealedSignerX"}))
    rep_custom = FeatureVectorTemporalRepresentation(split_def=custom_split)
    window_custom = _build_synthetic_window(w=12, signer="SealedSignerX")
    try:
        rep_custom.transform(window_custom)
        print("FAIL: Expected SignerSequestrationError for custom sealed signer!")
        return 1
    except SignerSequestrationError as e:
        print(f"PASS: Custom split sealed signer blocked via split_def.is_signer_sealed:\n  -> {e}")

    # 6. End-to-End Pipeline through Stub Model
    print("\n--- Test 6: End-to-End Synthetic Pipeline -> Stub Model -> Prediction ---")
    # Build continuous sequence (16 frames)
    frames_seq = tuple(_make_synthetic_frame(i, 1_000_000_000 + i * 33_333_333) for i in range(16))
    meta_seq = TemporalSequenceMetadata(
        signer_id="Signer01",
        session_id="Sess01",
        sequence_id="seq_synth_stream",
        total_frames=16,
        fps=30.0,
        start_timestamp_ns=frames_seq[0].timestamp_ns,
        end_timestamp_ns=frames_seq[-1].timestamp_ns,
    )
    sequence = TemporalSequence(metadata=meta_seq, frames=frames_seq)

    # Windowing
    builder = TemporalWindowBuilder(TemporalWindowConfig(window_size=10, stride=2))
    windows = builder.build_windows(sequence)
    print(f"Built {len(windows)} windows from 16-frame sequence (W=10, S=2)")

    # Transform & Predict
    adapter = StubTemporalModelAdapter(default_label="T")
    for idx, win in enumerate(windows):
        m_input = rep_fv.transform(win)
        prediction = adapter.predict_temporal(m_input)
        print(
            f"  Window {idx:02d}: ID={prediction.window_id} | "
            f"Frames=[{prediction.start_frame:02d}..{prediction.end_frame:02d}] | "
            f"Predicted Label='{prediction.predicted_label}' | "
            f"Span={prediction.temporal_span_ms:.2f}ms"
        )
        assert prediction.predicted_label == "T"
        assert prediction.window_id == win.metadata.window_id

    # Check that model adapter also blocks Signer D
    model_input_d = rep_fv.transform(_build_synthetic_window(w=10, signer="Signer01"))
    # Construct an input claiming signer D
    from dataclasses import replace

    bad_input_d = replace(model_input_d, signer_id="D")
    try:
        adapter.predict_temporal(bad_input_d)
        print("FAIL: Expected model adapter to block Signer D!")
        return 1
    except SignerSequestrationError as e:
        print(f"PASS: StubTemporalModelAdapter blocked Signer D:\n  -> {e}")

    print("\n" + "=" * 70)
    print("VERIFICATION RESULT: ALL M3 STRUCTURAL CONTRACTS VERIFIED (PASS)")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
