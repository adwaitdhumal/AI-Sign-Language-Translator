"""End-to-end integration tests for Stage 4 M5 deterministic translation pipeline.

Verifies complete in-memory pipeline:
TemporalPredictionPacket
    -> TemporalDecoder
    -> SignSegmenter
    -> SignSequence
    -> RuleBasedTranslationAdapter
    -> TranslationResult

Tests on synthetic in-memory streams:
1. Stable stream (A A A A A A)
2. Single-frame optical jitter suppression (A A T A A A)
3. Sign transition (A A A T T T T)
4. Repeated sign preservation (H E L L O)
5. Hand disappearance termination (A A A NO_HAND NO_HAND NO_HAND)
6. Low-confidence handling
7. Dropped packet handling

Zero dataset access. Zero Signer D access.
"""

from __future__ import annotations


from asl_translator.domain.temporal.models import (
    TemporalFrameState,
    TemporalSignPrediction,
)
from asl_translator.domain.translation.decoder import (
    TemporalDecoder,
    TemporalDecoderConfig,
)
from asl_translator.domain.translation.models import (
    DecodedSign,
    SignSequence,
    TemporalPredictionPacket,
)
from asl_translator.domain.translation.segmenter import (
    SignSegmenter,
    SignSegmenterConfig,
)
from asl_translator.infrastructure.translation.rule_based_adapter import (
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
            session_id="sess_001",
            sequence_id="seq_e2e",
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


class TestPipelineE2E:
    """End-to-end integration tests using in-memory synthetic streams."""

    def test_stable_stream_e2e(self) -> None:
        decoder = TemporalDecoder(TemporalDecoderConfig(d_min=3))
        segmenter = SignSegmenter(SignSegmenterConfig(d_min=3), decoder=decoder)
        adapter = RuleBasedTranslationAdapter()

        decoded_signs: list[DecodedSign] = []
        # 6 consecutive frames of "A"
        for i in range(6):
            pkt = _make_packet(i, label="A", confidence=0.95)
            stabilized = decoder.decode(pkt)
            sign = segmenter.process_frame(stabilized)
            if sign is not None:
                decoded_signs.append(sign)

        # Flush at stream end
        final_sign = segmenter.flush()
        if final_sign is not None:
            decoded_signs.append(final_sign)

        assert len(decoded_signs) == 1
        assert decoded_signs[0].label == "A"
        assert decoded_signs[0].frame_count == 6

        seq = SignSequence(
            sequence_id="seq_stable",
            signer_id="B",
            signs=tuple(decoded_signs),
            is_final=True,
        )
        res = adapter.translate(seq)
        assert res.text == "A"
        assert res.validation_state in ("VALIDATED", "FALLBACK")
        assert res.latency_ms >= 0.0

    def test_jitter_suppression_e2e(self) -> None:
        # Stream: A, A, T (transient noise), A, A, A
        # The single frame of T should be suppressed by debounce d_min=3
        decoder = TemporalDecoder(TemporalDecoderConfig(d_min=3))
        segmenter = SignSegmenter(SignSegmenterConfig(d_min=3), decoder=decoder)
        adapter = RuleBasedTranslationAdapter()

        labels = ["A", "A", "T", "A", "A", "A"]
        decoded_signs: list[DecodedSign] = []
        for i, lbl in enumerate(labels):
            pkt = _make_packet(i, label=lbl, confidence=0.95)
            stabilized = decoder.decode(pkt)
            sign = segmenter.process_frame(stabilized)
            if sign is not None:
                decoded_signs.append(sign)

        final_sign = segmenter.flush()
        if final_sign is not None:
            decoded_signs.append(final_sign)

        # T was transient (1 frame) so it must NOT produce a DecodedSign('T')
        assert len(decoded_signs) == 1
        assert decoded_signs[0].label == "A"
        seq = SignSequence("seq_jitter", "B", tuple(decoded_signs), is_final=True)
        res = adapter.translate(seq)
        assert res.text == "A"

    def test_transition_stream_e2e(self) -> None:
        # Stream: 4 frames of "A", then 4 frames of "T"
        decoder = TemporalDecoder(TemporalDecoderConfig(d_min=3))
        segmenter = SignSegmenter(SignSegmenterConfig(d_min=3), decoder=decoder)
        adapter = RuleBasedTranslationAdapter()

        labels = ["A", "A", "A", "A", "T", "T", "T", "T"]
        decoded_signs: list[DecodedSign] = []
        for i, lbl in enumerate(labels):
            pkt = _make_packet(i, label=lbl, confidence=0.95)
            stabilized = decoder.decode(pkt)
            sign = segmenter.process_frame(stabilized)
            if sign is not None:
                decoded_signs.append(sign)

        final_sign = segmenter.flush()
        if final_sign is not None:
            decoded_signs.append(final_sign)

        assert len(decoded_signs) == 2
        assert decoded_signs[0].label == "A"
        assert decoded_signs[1].label == "T"
        seq = SignSequence("seq_trans", "B", tuple(decoded_signs), is_final=True)
        res = adapter.translate(seq)
        assert res.text == "AT"

    def test_hand_loss_termination_e2e(self) -> None:
        # Stream: 4 frames of "A", then 3 frames of NO_HAND
        decoder = TemporalDecoder(TemporalDecoderConfig(d_min=3, n_loss=3))
        segmenter = SignSegmenter(SignSegmenterConfig(d_min=3, n_loss=3), decoder=decoder)

        decoded_signs: list[DecodedSign] = []
        # 4 frames of "A"
        for i in range(4):
            pkt = _make_packet(i, label="A", confidence=0.95)
            stabilized = decoder.decode(pkt)
            sign = segmenter.process_frame(stabilized)
            if sign is not None:
                decoded_signs.append(sign)

        # 3 frames of NO_HAND
        for i in range(4, 7):
            pkt = _make_packet(i, state=TemporalFrameState.NO_HAND_DETECTED)
            stabilized = decoder.decode(pkt)
            sign = segmenter.process_frame(stabilized)
            if sign is not None:
                decoded_signs.append(sign)

        # Hand loss triggered automatic finalization of "A"
        assert len(decoded_signs) == 1
        assert decoded_signs[0].label == "A"
        assert decoded_signs[0].frame_count == 4

    def test_word_assembly_e2e_hello(self) -> None:
        # Assemble H, E, L, L, O into "HELLO"
        # Each letter is sustained for 3 frames with 1 transition/rest frame
        decoder = TemporalDecoder(TemporalDecoderConfig(d_min=3))
        segmenter = SignSegmenter(SignSegmenterConfig(d_min=3), decoder=decoder)
        adapter = RuleBasedTranslationAdapter()

        letters = ["H", "E", "L", "L", "O"]
        decoded_signs: list[DecodedSign] = []
        frame_idx = 0

        for letter in letters:
            # 3 frames of the letter
            for _ in range(3):
                pkt = _make_packet(frame_idx, label=letter, confidence=0.95)
                stabilized = decoder.decode(pkt)
                sign = segmenter.process_frame(stabilized)
                if sign is not None:
                    decoded_signs.append(sign)
                frame_idx += 1

            # 3 frames of hand drop between letters to clearly segment repeated 'L'
            for _ in range(3):
                pkt = _make_packet(frame_idx, state=TemporalFrameState.NO_HAND_DETECTED)
                stabilized = decoder.decode(pkt)
                sign = segmenter.process_frame(stabilized)
                if sign is not None:
                    decoded_signs.append(sign)
                frame_idx += 1

        final_sign = segmenter.flush()
        if final_sign is not None:
            decoded_signs.append(final_sign)

        assert len(decoded_signs) == 5
        assert [s.label for s in decoded_signs] == ["H", "E", "L", "L", "O"]

        seq = SignSequence(
            sequence_id="seq_hello",
            signer_id="B",
            signs=tuple(decoded_signs),
            is_final=True,
        )
        res = adapter.translate(seq)
        assert res.text == "HELLO"
        assert res.validation_state == "VALIDATED"
        assert res.metadata["strategy"] == "lexicon_matched"
        assert res.latency_ms >= 0.0

    def test_low_confidence_and_dropped_packets_e2e(self) -> None:
        decoder = TemporalDecoder(TemporalDecoderConfig(d_min=2, n_loss=2))
        segmenter = SignSegmenter(SignSegmenterConfig(d_min=2, n_loss=2), decoder=decoder)

        # 2 frames of "B" -> activates
        segmenter.process_frame(decoder.decode(_make_packet(0, label="B", confidence=0.95)))
        segmenter.process_frame(decoder.decode(_make_packet(1, label="B", confidence=0.95)))

        # 1 DROPPED frame
        s_drop = decoder.decode(_make_packet(2, state=TemporalFrameState.DROPPED))
        res_drop = segmenter.process_frame(s_drop)
        assert res_drop is None

        # 1 LOW_CONFIDENCE frame -> reaches n_loss=2 loss frames
        s_low = decoder.decode(_make_packet(3, state=TemporalFrameState.LOW_CONFIDENCE))
        res_low = segmenter.process_frame(s_low)
        assert res_low is not None
        assert res_low.label == "B"
