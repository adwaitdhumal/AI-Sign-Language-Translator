"""Stage 4 Milestone 5 (M5) Manual Verification CLI.

Demonstrates and verifies the deterministic M5 pipeline components:
1. Stable prediction stream
2. Jitter suppression
3. Sign activation (IDLE -> ACTIVATING -> SIGN_ACTIVE)
4. Sign transition (SIGN_ACTIVE -> TRANSITIONING -> SIGN_ACTIVE)
5. No-hand termination
6. Repeated-sign preservation (e.g. 'LL' in 'HELLO')
7. Deterministic rule-based translation
8. Partial vs. final result behavior
9. Output shape and contract compliance
10. Signer D governance invariant verification

STRICT GOVERNANCE NOTE:
Uses synthetic in-memory streams only.
Zero dataset file access. Zero Signer D data access.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure backend/src is on sys.path for standalone CLI execution
_src_dir = Path(__file__).resolve().parent.parent / "src"
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from asl_translator.domain.temporal.models import (  # noqa: E402
    SignerSplitDefinition,
    TemporalFrameState,
    TemporalSignPrediction,
)
from asl_translator.domain.translation.decoder import (  # noqa: E402
    TemporalDecoder,
    TemporalDecoderConfig,
)
from asl_translator.domain.translation.errors import SignerSequestrationError  # noqa: E402
from asl_translator.domain.translation.models import (  # noqa: E402
    DecodedSign,
    SignSequence,
    TemporalPredictionPacket,
)
from asl_translator.domain.translation.segmenter import (  # noqa: E402
    SignSegmenter,
    SignSegmenterConfig,
)
from asl_translator.infrastructure.translation.rule_based_adapter import (  # noqa: E402
    RuleBasedTranslationAdapter,
)


def _make_packet(
    frame_index: int,
    label: str = "A",
    confidence: float = 0.95,
    state: TemporalFrameState = TemporalFrameState.VALID,
    delta_time_ms: float = 33.3,
    signer_id: str = "B",
) -> TemporalPredictionPacket:
    timestamp_ns = frame_index * 33_333_333
    if state == TemporalFrameState.VALID:
        pred = TemporalSignPrediction(
            predicted_label=label,
            window_id=f"win_{frame_index}",
            signer_id=signer_id,
            session_id="sess_verify",
            sequence_id="seq_verify",
            start_frame=max(0, frame_index - 11),
            end_frame=frame_index,
            start_timestamp_ns=max(0, timestamp_ns - 366_666_666),
            end_timestamp_ns=timestamp_ns,
            temporal_span_ms=366.7,
            confidence=confidence,
            probabilities={label: confidence},
        )
    else:
        pred = None

    return TemporalPredictionPacket(
        packet_id=f"pkt_{frame_index}",
        frame_index=frame_index,
        timestamp_ns=timestamp_ns,
        delta_time_ms=delta_time_ms,
        state=state,
        prediction=pred,
    )


def run_verification() -> int:
    print("=" * 70)
    print("STAGE 4 MILESTONE 5 (M5) DETERMINISTIC BASELINE VERIFICATION")
    print("=" * 70)
    print("Execution mode: In-memory synthetic streams ONLY")
    print("Dataset access: ZERO (No parquet files opened)")
    print("Signer D access: ZERO (Sealed under domain invariant)")
    print("-" * 70)

    passed_count = 0
    total_steps = 10

    # -------------------------------------------------------------
    # 1. Stable prediction stream
    # -------------------------------------------------------------
    print("\n[Step 1/10] Verifying stable prediction stream...")
    decoder = TemporalDecoder(TemporalDecoderConfig(d_min=3))
    segmenter = SignSegmenter(SignSegmenterConfig(d_min=3), decoder=decoder)
    for i in range(6):
        pkt = _make_packet(i, label="A", confidence=0.95)
        s = decoder.decode(pkt)
        segmenter.process_frame(s)
    sign = segmenter.flush()
    assert sign is not None and sign.label == "A" and sign.frame_count == 6
    print(f"  PASS: Emitted DecodedSign(label={sign.label}, frames={sign.frame_count})")
    passed_count += 1

    # -------------------------------------------------------------
    # 2. Jitter suppression
    # -------------------------------------------------------------
    print("\n[Step 2/10] Verifying single-frame optical jitter suppression...")
    decoder = TemporalDecoder(TemporalDecoderConfig(d_min=3))
    segmenter = SignSegmenter(SignSegmenterConfig(d_min=3), decoder=decoder)
    stream = ["A", "A", "T", "A", "A", "A"]  # T is 1-frame optical noise
    signs: list[DecodedSign] = []
    for i, lbl in enumerate(stream):
        pkt = _make_packet(i, label=lbl, confidence=0.95)
        s = decoder.decode(pkt)
        res = segmenter.process_frame(s)
        if res:
            signs.append(res)
    last = segmenter.flush()
    if last:
        signs.append(last)
    assert len(signs) == 1 and signs[0].label == "A"
    print(f"  PASS: Transient noise 'T' suppressed, emitted only: {[s.label for s in signs]}")
    passed_count += 1

    # -------------------------------------------------------------
    # 3. Sign activation
    # -------------------------------------------------------------
    print("\n[Step 3/10] Verifying sign activation state progression...")
    decoder = TemporalDecoder(TemporalDecoderConfig(d_min=3))
    segmenter = SignSegmenter(SignSegmenterConfig(d_min=3), decoder=decoder)
    # Frame 0: IDLE -> ACTIVATING
    segmenter.process_frame(decoder.decode(_make_packet(0, label="B")))
    s0 = segmenter.state.value
    assert s0 == "ACTIVATING"
    # Frame 1: ACTIVATING (2/3)
    segmenter.process_frame(decoder.decode(_make_packet(1, label="B")))
    s1 = segmenter.state.value
    assert s1 == "ACTIVATING"
    # Frame 2: ACTIVATING -> SIGN_ACTIVE (3/3)
    segmenter.process_frame(decoder.decode(_make_packet(2, label="B")))
    s2 = segmenter.state.value
    assert s2 == "SIGN_ACTIVE"
    print("  PASS: State machine transitioned IDLE -> ACTIVATING -> SIGN_ACTIVE on D_min=3")
    passed_count += 1

    # -------------------------------------------------------------
    # 4. Sign transition
    # -------------------------------------------------------------
    print("\n[Step 4/10] Verifying competing-sign transition...")
    decoder = TemporalDecoder(TemporalDecoderConfig(d_min=3))
    segmenter = SignSegmenter(SignSegmenterConfig(d_min=3), decoder=decoder)
    for i in range(3):
        segmenter.process_frame(decoder.decode(_make_packet(i, label="A")))
    # Now transition to "C" over 4 frames (1 EMA smoothing transition + 3 debounce frames)
    transition_signs = []
    for i in range(3, 7):
        res = segmenter.process_frame(decoder.decode(_make_packet(i, label="C")))
        if res:
            transition_signs.append(res)
    last = segmenter.flush()
    if last:
        transition_signs.append(last)
    assert len(transition_signs) == 2
    assert transition_signs[0].label == "A" and transition_signs[1].label == "C"
    print(
        f"  PASS: Transition finalized 'A' and activated 'C': {[s.label for s in transition_signs]}"
    )
    passed_count += 1

    # -------------------------------------------------------------
    # 5. No-hand termination
    # -------------------------------------------------------------
    print("\n[Step 5/10] Verifying no-hand termination...")
    decoder = TemporalDecoder(TemporalDecoderConfig(d_min=2, n_loss=2))
    segmenter = SignSegmenter(SignSegmenterConfig(d_min=2, n_loss=2), decoder=decoder)
    segmenter.process_frame(decoder.decode(_make_packet(0, label="D")))
    segmenter.process_frame(decoder.decode(_make_packet(1, label="D")))
    # Hand lost
    segmenter.process_frame(
        decoder.decode(_make_packet(2, state=TemporalFrameState.NO_HAND_DETECTED))
    )
    cut_sign = segmenter.process_frame(
        decoder.decode(_make_packet(3, state=TemporalFrameState.NO_HAND_DETECTED))
    )
    assert cut_sign is not None and cut_sign.label == "D"
    assert segmenter.state.value == "IDLE"
    print("  PASS: Hand loss triggered sign finalization and reset to IDLE")
    passed_count += 1

    # -------------------------------------------------------------
    # 6. Repeated-sign preservation
    # -------------------------------------------------------------
    print("\n[Step 6/10] Verifying repeated-sign preservation...")
    sign_l1 = DecodedSign("s1", "L", 0, 100_000_000, 0, 3, 0.95, 0.90, 4, "v1", "4.0.0")
    sign_l2 = DecodedSign("s2", "L", 120_000_000, 220_000_000, 4, 7, 0.95, 0.90, 4, "v1", "4.0.0")
    seq_ll = SignSequence("seq_ll", "B", (sign_l1, sign_l2), is_final=True)
    assert seq_ll.token_sequence == ("L", "L")
    print(f"  PASS: Repeated signs preserved as distinct tokens: {seq_ll.token_sequence}")
    passed_count += 1

    # -------------------------------------------------------------
    # 7. Deterministic rule-based translation
    # -------------------------------------------------------------
    print("\n[Step 7/10] Verifying deterministic rule-based translation...")
    adapter = RuleBasedTranslationAdapter()
    tokens = ["H", "E", "L", "L", "O"]
    signs_list = []
    for idx, tok in enumerate(tokens):
        signs_list.append(
            DecodedSign(
                f"s_{idx}",
                tok,
                idx * 150_000_000,
                (idx + 1) * 150_000_000 - 10_000_000,
                idx * 5,
                idx * 5 + 4,
                0.95,
                0.90,
                5,
                "v1",
                "4.0.0",
            )
        )
    seq_hello = SignSequence("seq_hello", "B", tuple(signs_list), is_final=True)
    trans_res = adapter.translate(seq_hello)
    assert trans_res.text == "HELLO"
    assert trans_res.validation_state == "VALIDATED"
    assert trans_res.latency_ms >= 0.0
    print(
        f"  PASS: Translated tokens {tokens} -> '{trans_res.text}' "
        f"(state={trans_res.validation_state})"
    )
    passed_count += 1

    # -------------------------------------------------------------
    # 8. Partial vs final result behavior
    # -------------------------------------------------------------
    print("\n[Step 8/10] Verifying partial vs. final result semantics...")
    partial_seq = SignSequence("seq_part", "B", tuple(signs_list[:2]), is_final=False)
    partial_res = adapter.translate(partial_seq)
    assert partial_res.is_partial is True
    assert partial_res.text == "HE"
    assert trans_res.is_partial is False
    print(
        f"  PASS: Streaming partial flag: is_partial={partial_res.is_partial} "
        f"for '{partial_res.text}'"
    )
    passed_count += 1

    # -------------------------------------------------------------
    # 9. Output shape and contract compliance
    # -------------------------------------------------------------
    print("\n[Step 9/10] Verifying output contract compliance...")
    # Exact v1.1.3 contract checks:
    assert hasattr(trans_res, "sequence_id"), "sequence_id must be present"
    assert trans_res.sequence_id == "seq_hello", "sequence_id must match source sequence"
    assert hasattr(trans_res, "engine_name"), "engine_name must be present"
    assert trans_res.engine_name == "rule_based", "engine_name must be 'rule_based'"
    assert hasattr(trans_res, "latency_ms"), "latency_ms must be present"
    assert isinstance(trans_res.latency_ms, (int, float)), "latency_ms must be numeric scalar"
    assert not isinstance(trans_res.latency_ms, dict), "latency_ms must NOT be a dict"
    assert hasattr(trans_res, "metadata"), "metadata must be present"
    assert isinstance(trans_res.metadata, dict), "metadata must be dict"
    assert not hasattr(trans_res, "confidence"), "TranslationResult must NOT have confidence"
    assert not hasattr(
        trans_res, "source_sequence"
    ), "TranslationResult must NOT have source_sequence"
    assert not hasattr(
        trans_res, "latency_summary"
    ), "TranslationResult must NOT have latency_summary"
    print(
        "  PASS: TranslationResult conforms strictly to Section 10.2 contract "
        "(sequence_id, engine_name, scalar latency_ms, metadata, no confidence, "
        "no source_sequence, no latency_summary)"
    )
    passed_count += 1

    # -------------------------------------------------------------
    # 10. Signer D governance invariant verification
    # -------------------------------------------------------------
    print("\n[Step 10/10] Verifying Signer D sequestration invariant...")
    split_def = SignerSplitDefinition()
    assert split_def.is_signer_sealed("D") is True
    # Test packet rejection
    rejected_at_packet = False
    try:
        _make_packet(0, signer_id="D")
    except SignerSequestrationError:
        rejected_at_packet = True
    assert rejected_at_packet is True
    print("  PASS: Signer D strictly rejected via SignerSplitDefinition.is_signer_sealed")
    passed_count += 1

    print("\n" + "=" * 70)
    print(f"VERIFICATION COMPLETE: {passed_count}/{total_steps} checks PASSED.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(run_verification())
