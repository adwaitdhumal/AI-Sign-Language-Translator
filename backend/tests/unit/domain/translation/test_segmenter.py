"""Unit tests for Stage 4 M5 SignSegmenter.

Verifies:
- State transitions: IDLE -> ACTIVATING -> SIGN_ACTIVE -> TRANSITIONING -> IDLE / new SIGN_ACTIVE
- Minimum dwell debounce (d_min frames required to activate)
- Premature candidate cancellation on transient noise spikes
- Competing sign transition and emission of prior DecodedSign
- Hand loss termination after n_loss frames
- Flush method finalizing in-progress signs
- Provenance preservation in DecodedSign
"""

from __future__ import annotations


from asl_translator.domain.temporal.models import TemporalFrameState
from asl_translator.domain.translation.decoder import StabilizedFrame, TemporalDecoder
from asl_translator.domain.translation.segmenter import (
    SegmenterState,
    SignSegmenter,
    SignSegmenterConfig,
)


def _make_frame(
    frame_index: int,
    label: str | None = "A",
    is_gated: bool = True,
    smoothed_prob: float = 0.90,
    state: TemporalFrameState = TemporalFrameState.VALID,
) -> StabilizedFrame:
    return StabilizedFrame(
        packet_id=f"pkt_{frame_index}",
        frame_index=frame_index,
        timestamp_ns=frame_index * 33_333_333,
        state=state,
        stabilized_label=label if is_gated else None,
        smoothed_probability=smoothed_prob if is_gated else None,
        margin=0.5 if is_gated else None,
        raw_label=label,
        raw_probability=smoothed_prob,
        is_gated=is_gated,
        model_version="temporal_mlp_v1",
        schema_version="4.0.0",
    )


class TestSignSegmenter:
    """Test suite for SignSegmenter state machine."""

    def test_initial_state_idle(self) -> None:
        segmenter = SignSegmenter()
        assert segmenter.state == SegmenterState.IDLE
        assert segmenter.active_label is None

    def test_idle_to_activating_to_sign_active(self) -> None:
        # d_min = 3 frames
        segmenter = SignSegmenter(SignSegmenterConfig(d_min=3))

        # Frame 0: Candidate "A" emerges
        res0 = segmenter.process_frame(_make_frame(0, label="A"))
        assert res0 is None
        s_act1 = segmenter.state
        assert s_act1 == SegmenterState.ACTIVATING

        # Frame 1: Candidate "A" sustained (2/3)
        res1 = segmenter.process_frame(_make_frame(1, label="A"))
        assert res1 is None
        s_act2 = segmenter.state
        assert s_act2 == SegmenterState.ACTIVATING

        # Frame 2: Candidate "A" reaches 3/3 -> SIGN_ACTIVE!
        res2 = segmenter.process_frame(_make_frame(2, label="A"))
        assert res2 is None
        s_active = segmenter.state
        assert s_active == SegmenterState.SIGN_ACTIVE
        assert segmenter.active_label == "A"

    def test_premature_candidate_cancellation(self) -> None:
        # Candidate emerges for 1 frame then drops
        segmenter = SignSegmenter(SignSegmenterConfig(d_min=3))

        # Frame 0: "A" emerges
        segmenter.process_frame(_make_frame(0, label="A"))
        s_canc1 = segmenter.state
        assert s_canc1 == SegmenterState.ACTIVATING

        # Frame 1: Ungated noise frame
        segmenter.process_frame(_make_frame(1, label=None, is_gated=False))
        s_canc2 = segmenter.state
        assert s_canc2 == SegmenterState.IDLE
        assert segmenter.active_label is None

    def test_competing_sign_transition(self) -> None:
        # Active sign "A" transitions to "B" after d_min frames of "B"
        decoder = TemporalDecoder()
        segmenter = SignSegmenter(SignSegmenterConfig(d_min=3), decoder=decoder)

        # 3 frames of "A" -> activates "A"
        segmenter.process_frame(_make_frame(0, label="A"))
        segmenter.process_frame(_make_frame(1, label="A"))
        segmenter.process_frame(_make_frame(2, label="A"))
        s_trans0 = segmenter.state
        assert s_trans0 == SegmenterState.SIGN_ACTIVE
        assert segmenter.active_label == "A"

        # Frame 3: Competing sign "B" enters -> TRANSITIONING (1/3)
        res3 = segmenter.process_frame(_make_frame(3, label="B"))
        assert res3 is None
        s_trans1 = segmenter.state
        assert s_trans1 == SegmenterState.TRANSITIONING

        # Frame 4: "B" sustained (2/3)
        res4 = segmenter.process_frame(_make_frame(4, label="B"))
        assert res4 is None
        s_trans2 = segmenter.state
        assert s_trans2 == SegmenterState.TRANSITIONING

        # Frame 5: "B" reaches d_min (3/3) -> Finalizes "A", activates "B"!
        sign_a = segmenter.process_frame(_make_frame(5, label="B"))
        assert sign_a is not None
        assert sign_a.label == "A"
        assert sign_a.start_frame == 0
        assert sign_a.end_frame == 2
        assert sign_a.frame_count == 3
        assert sign_a.model_version == "temporal_mlp_v1"
        assert sign_a.schema_version == "4.0.0"

        s_trans3 = segmenter.state
        assert s_trans3 == SegmenterState.SIGN_ACTIVE
        assert segmenter.active_label == "B"

    def test_competing_candidate_aborts(self) -> None:
        segmenter = SignSegmenter(SignSegmenterConfig(d_min=3))

        # Activate "A"
        for i in range(3):
            segmenter.process_frame(_make_frame(i, label="A"))
        s_abort0 = segmenter.state
        assert s_abort0 == SegmenterState.SIGN_ACTIVE

        # 1 transient frame of "B"
        segmenter.process_frame(_make_frame(3, label="B"))
        s_abort1 = segmenter.state
        assert s_abort1 == SegmenterState.TRANSITIONING

        # "A" returns!
        segmenter.process_frame(_make_frame(4, label="A"))
        s_abort2 = segmenter.state
        assert s_abort2 == SegmenterState.SIGN_ACTIVE
        assert segmenter.active_label == "A"

    def test_hand_loss_terminates_active_sign(self) -> None:
        segmenter = SignSegmenter(SignSegmenterConfig(d_min=2, n_loss=2))

        # Activate "A"
        segmenter.process_frame(_make_frame(0, label="A"))
        segmenter.process_frame(_make_frame(1, label="A"))
        s_loss0 = segmenter.state
        assert s_loss0 == SegmenterState.SIGN_ACTIVE

        # Frame 2: Hand loss 1/2
        res2 = segmenter.process_frame(
            _make_frame(2, label=None, is_gated=False, state=TemporalFrameState.NO_HAND_DETECTED)
        )
        assert res2 is None
        s_loss1 = segmenter.state
        assert s_loss1 == SegmenterState.TRANSITIONING

        # Frame 3: Hand loss 2/2 -> Reaches n_loss! Finalizes "A" and resets to IDLE
        sign_a = segmenter.process_frame(
            _make_frame(3, label=None, is_gated=False, state=TemporalFrameState.NO_HAND_DETECTED)
        )
        assert sign_a is not None
        assert sign_a.label == "A"
        assert sign_a.start_frame == 0
        assert sign_a.end_frame == 1
        assert sign_a.frame_count == 2
        s_loss2 = segmenter.state
        assert s_loss2 == SegmenterState.IDLE
        assert segmenter.active_label is None

    def test_flush_finalizes_in_progress_sign(self) -> None:
        segmenter = SignSegmenter(SignSegmenterConfig(d_min=2))

        # Activate "A"
        segmenter.process_frame(_make_frame(0, label="A"))
        segmenter.process_frame(_make_frame(1, label="A"))
        s_flush0 = segmenter.state
        assert s_flush0 == SegmenterState.SIGN_ACTIVE

        # Flush at end of stream
        sign = segmenter.flush()
        assert sign is not None
        assert sign.label == "A"
        assert sign.start_frame == 0
        assert sign.end_frame == 1
        s_flush1 = segmenter.state
        assert s_flush1 == SegmenterState.IDLE

    def test_flush_on_idle_returns_none(self) -> None:
        segmenter = SignSegmenter()
        assert segmenter.flush() is None
