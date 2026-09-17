"""Unit tests for Stage 4 M5 TemporalDecoder.

Verifies:
- Deterministic causal progression
- Exponential Moving Average (EMA) probability smoothing
- Dual-threshold hysteresis (theta_enter, theta_sustain)
- Margin gating (delta_margin)
- Debounce behavior and state resets
- No-hand, low-confidence, and dropped packet handling
- Boundary gap flushing (> delta_t_max_ms)
- Injectable configuration
"""

from __future__ import annotations

import pytest

from asl_translator.domain.temporal.models import (
    TemporalFrameState,
    TemporalSignPrediction,
)
from asl_translator.domain.translation.decoder import (
    TemporalDecoder,
    TemporalDecoderConfig,
)
from asl_translator.domain.translation.errors import InvalidPacketOrderingError
from asl_translator.domain.translation.models import TemporalPredictionPacket


def _make_packet(
    frame_index: int,
    label: str = "A",
    confidence: float = 0.90,
    probabilities: dict[str, float] | None = None,
    state: TemporalFrameState = TemporalFrameState.VALID,
    delta_time_ms: float = 33.3,
    signer_id: str = "A",
) -> TemporalPredictionPacket:
    timestamp_ns = frame_index * 33_333_333
    if state == TemporalFrameState.VALID:
        if probabilities is None:
            probabilities = {label: confidence}
        pred = TemporalSignPrediction(
            predicted_label=label,
            window_id=f"win_{frame_index}",
            signer_id=signer_id,
            session_id="sess_001",
            sequence_id="seq_001",
            start_frame=max(0, frame_index - 11),
            end_frame=frame_index,
            start_timestamp_ns=max(0, timestamp_ns - 366_666_666),
            end_timestamp_ns=timestamp_ns,
            temporal_span_ms=366.7,
            confidence=confidence,
            probabilities=probabilities,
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


class TestTemporalDecoder:
    """Comprehensive test suite for TemporalDecoder."""

    def test_default_config(self) -> None:
        decoder = TemporalDecoder()
        assert decoder.config.alpha == 0.75
        assert decoder.config.theta_enter == 0.75
        assert decoder.config.theta_sustain == 0.55
        assert decoder.config.delta_margin == 0.20
        assert decoder.config.d_min == 3
        assert decoder.config.n_loss == 3
        assert decoder.config.delta_t_max_ms == 200.0

    def test_custom_config_injection(self) -> None:
        custom_cfg = TemporalDecoderConfig(
            alpha=0.60,
            theta_enter=0.80,
            theta_sustain=0.50,
            delta_margin=0.25,
            d_min=4,
            n_loss=2,
            delta_t_max_ms=150.0,
        )
        decoder = TemporalDecoder(config=custom_cfg)
        assert decoder.config.alpha == 0.60
        assert decoder.config.theta_enter == 0.80
        assert decoder.config.theta_sustain == 0.50
        assert decoder.config.delta_margin == 0.25
        assert decoder.config.d_min == 4
        assert decoder.config.n_loss == 2
        assert decoder.config.delta_t_max_ms == 150.0

    def test_invalid_config_parameters_raise(self) -> None:
        with pytest.raises(ValueError, match="alpha must be in"):
            TemporalDecoderConfig(alpha=0.0)

        with pytest.raises(ValueError, match="theta_sustain .* cannot exceed theta_enter"):
            TemporalDecoderConfig(theta_sustain=0.85, theta_enter=0.70)

        with pytest.raises(ValueError, match="d_min must be >= 1"):
            TemporalDecoderConfig(d_min=0)

    def test_causal_monotonicity_enforcement(self) -> None:
        decoder = TemporalDecoder()
        p1 = _make_packet(frame_index=5)
        decoder.decode(p1)

        # Regressing frame index
        p_regr = _make_packet(frame_index=4)
        with pytest.raises(InvalidPacketOrderingError, match="Frame index 4 <= previous 5"):
            decoder.decode(p_regr)

    def test_ema_probability_smoothing(self) -> None:
        # alpha = 0.75: s_1 = p_1, s_2 = 0.75 * p_2 + 0.25 * s_1
        decoder = TemporalDecoder(TemporalDecoderConfig(alpha=0.75))

        # Frame 0: p("A") = 1.0
        f0 = decoder.decode(_make_packet(0, label="A", probabilities={"A": 1.0, "B": 0.0}))
        assert f0.smoothed_probability == pytest.approx(1.0, abs=1e-3)
        assert f0.stabilized_label == "A"

        # Frame 1: sudden transient noise spike p("B") = 1.0
        # s_1("A") = 0.75 * 0.0 + 0.25 * 1.0 = 0.25
        # s_1("B") = 0.75 * 1.0 + 0.25 * 0.0 = 0.75
        f1 = decoder.decode(_make_packet(1, label="B", probabilities={"A": 0.0, "B": 1.0}))
        assert f1.raw_label == "B"
        # Since alpha=0.75, s_1("B") = 0.75, s_1("A") = 0.25, margin = 0.50
        assert f1.smoothed_probability == pytest.approx(0.75, abs=1e-3)

    def test_hysteresis_and_margin_gating(self) -> None:
        decoder = TemporalDecoder(
            TemporalDecoderConfig(
                alpha=1.0,  # disable EMA for direct threshold testing
                theta_enter=0.75,
                theta_sustain=0.55,
                delta_margin=0.20,
            )
        )

        # Frame 0: ambiguous prediction (A: 0.50, B: 0.40, C: 0.10 -> margin 0.10 < 0.20)
        f0 = decoder.decode(_make_packet(0, probabilities={"A": 0.50, "B": 0.40, "C": 0.10}))
        assert f0.stabilized_label is None
        assert f0.is_gated is False

        # Frame 1: confident entry (A: 0.85, B: 0.10, C: 0.05 -> margin 0.75 > 0.20, p >= 0.75)
        f1 = decoder.decode(_make_packet(1, probabilities={"A": 0.85, "B": 0.10, "C": 0.05}))
        assert f1.stabilized_label == "A"
        assert f1.is_gated is True

        # Inform decoder that "A" is now active
        decoder.set_active_label("A")

        # Frame 2: "A" drops to 0.60 (sustain is 0.55, so it stays active even though < enter 0.75)
        f2 = decoder.decode(_make_packet(2, probabilities={"A": 0.60, "B": 0.20, "C": 0.20}))
        assert f2.stabilized_label == "A"
        assert f2.is_gated is True

        # Frame 3: "A" drops below sustain (A: 0.45, B: 0.35, C: 0.20 -> 0.45 < 0.55)
        f3 = decoder.decode(_make_packet(3, probabilities={"A": 0.45, "B": 0.35, "C": 0.20}))
        assert f3.stabilized_label is None
        assert f3.is_gated is False

    def test_no_hand_reset_after_n_loss(self) -> None:
        decoder = TemporalDecoder(TemporalDecoderConfig(n_loss=3))
        # Initial active sign
        decoder.decode(_make_packet(0, label="A", confidence=0.95))
        decoder.set_active_label("A")
        assert decoder.active_label == "A"

        # 1st loss frame: retained
        f1 = decoder.decode(_make_packet(1, state=TemporalFrameState.NO_HAND_DETECTED))
        assert f1.stabilized_label is None
        assert decoder.active_label == "A"

        # 2nd loss frame: retained
        f2 = decoder.decode(_make_packet(2, state=TemporalFrameState.NO_HAND_DETECTED))
        assert f2.stabilized_label is None
        assert decoder.active_label == "A"

        # 3rd loss frame: reaches n_loss=3 -> reset triggered
        f3 = decoder.decode(_make_packet(3, state=TemporalFrameState.NO_HAND_DETECTED))
        assert f3.stabilized_label is None
        assert decoder.active_label is None

    def test_low_confidence_and_dropped_packets(self) -> None:
        decoder = TemporalDecoder(TemporalDecoderConfig(n_loss=2))
        decoder.decode(_make_packet(0, label="A", confidence=0.95))

        f_low = decoder.decode(_make_packet(1, state=TemporalFrameState.LOW_CONFIDENCE))
        assert f_low.state == TemporalFrameState.LOW_CONFIDENCE
        assert f_low.stabilized_label is None

        f_drop = decoder.decode(_make_packet(2, state=TemporalFrameState.DROPPED))
        assert f_drop.state == TemporalFrameState.DROPPED
        assert f_drop.stabilized_label is None

    def test_temporal_discontinuity_resets_state(self) -> None:
        decoder = TemporalDecoder(TemporalDecoderConfig(delta_t_max_ms=200.0))
        decoder.decode(_make_packet(0, label="A", confidence=0.95))
        decoder.set_active_label("A")

        # Delta time = 250 ms > 200 ms
        p_gap = _make_packet(1, label="B", confidence=0.95, delta_time_ms=250.0)
        decoder.decode(p_gap)
        # Internal state was flushed before processing p_gap
        assert decoder.active_label is None

    def test_reset_method(self) -> None:
        decoder = TemporalDecoder()
        decoder.decode(_make_packet(0, label="A", confidence=0.95))
        decoder.set_active_label("A")
        decoder.reset()
        assert decoder.active_label is None
        assert decoder._last_frame_index is None
        assert decoder._last_timestamp_ns is None
