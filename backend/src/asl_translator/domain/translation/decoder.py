"""Deterministic temporal decoder for Stage 4 M5.

Consumes a causal stream of TemporalPredictionPacket objects and produces
stabilized prediction frames via:
1. Exponential Moving Average (EMA) probability smoothing
2. Dual-threshold hysteresis (theta_enter, theta_sustain)
3. Top-2 margin gating (delta_margin)
4. Explicit no-hand and temporal gap resets

Pure standard-library implementation independent of frameworks.
"""

from __future__ import annotations

from dataclasses import dataclass

from asl_translator.domain.temporal.models import (
    SignerSplitDefinition,
    TemporalFrameState,
)
from asl_translator.domain.translation.errors import (
    InvalidPacketOrderingError,
    SignerSequestrationError,
)
from asl_translator.domain.translation.models import TemporalPredictionPacket


@dataclass(frozen=True, slots=True)
class TemporalDecoderConfig:
    """Injectable configuration parameters for TemporalDecoder.

    Working engineering defaults per approved M5 architecture v1.1.3:
    NOTE: These are working engineering defaults, NOT production-validated thresholds.
    """

    alpha: float = 0.75  # EMA smoothing factor
    theta_enter: float = 0.75  # Confidence threshold to enter a sign
    theta_sustain: float = 0.55  # Confidence threshold to sustain active sign
    delta_margin: float = 0.20  # Minimum margin between top-1 and top-2 probabilities
    d_min: int = 3  # Minimum dwell frames for debounce
    n_loss: int = 3  # Tracking loss tolerance frames before IDLE/reset
    delta_t_max_ms: float = 200.0  # Discontinuity gap threshold in milliseconds

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha <= 1.0):
            raise ValueError(f"alpha must be in (0.0, 1.0], got {self.alpha}")
        if not (0.0 <= self.theta_sustain <= 1.0):
            raise ValueError(f"theta_sustain must be in [0.0, 1.0], got {self.theta_sustain}")
        if not (0.0 <= self.theta_enter <= 1.0):
            raise ValueError(f"theta_enter must be in [0.0, 1.0], got {self.theta_enter}")
        if self.theta_sustain > self.theta_enter:
            raise ValueError(
                f"theta_sustain ({self.theta_sustain}) cannot exceed "
                f"theta_enter ({self.theta_enter})"
            )
        if self.delta_margin < 0.0:
            raise ValueError(f"delta_margin must be non-negative, got {self.delta_margin}")
        if self.d_min < 1:
            raise ValueError(f"d_min must be >= 1, got {self.d_min}")
        if self.n_loss < 1:
            raise ValueError(f"n_loss must be >= 1, got {self.n_loss}")
        if self.delta_t_max_ms <= 0.0:
            raise ValueError(f"delta_t_max_ms must be positive, got {self.delta_t_max_ms}")


@dataclass(frozen=True, slots=True)
class StabilizedFrame:
    """Minimal immutable output contract emitted for each decoded frame.

    Preserves provenance, timestamps, smoothed probability, and gating state
    for consumption by SignSegmenter.
    """

    packet_id: str
    frame_index: int
    timestamp_ns: int
    state: TemporalFrameState
    stabilized_label: str | None
    smoothed_probability: float | None
    margin: float | None
    raw_label: str | None
    raw_probability: float | None
    is_gated: bool
    model_version: str = "temporal_mlp_v1"
    schema_version: str = "4.0.0"


class TemporalDecoder:
    """Framework-independent deterministic temporal decoder and stabilizer."""

    def __init__(self, config: TemporalDecoderConfig | None = None) -> None:
        self.config = config if config is not None else TemporalDecoderConfig()
        self._last_frame_index: int | None = None
        self._last_timestamp_ns: int | None = None
        self._smoothed_probs: dict[str, float] = {}
        self._active_label: str | None = None
        self._loss_counter: int = 0

    @property
    def active_label(self) -> str | None:
        """The currently active sign label recognized by the decoder."""
        return self._active_label

    def set_active_label(self, label: str | None) -> None:
        """Set or clear the active label reference (typically updated by SignSegmenter)."""
        self._active_label = label

    def reset(self) -> None:
        """Flush all internal smoothing and tracking state."""
        self._last_frame_index = None
        self._last_timestamp_ns = None
        self._smoothed_probs = {}
        self._active_label = None
        self._loss_counter = 0

    def decode(self, packet: TemporalPredictionPacket) -> StabilizedFrame:
        """Process an incoming TemporalPredictionPacket and produce a StabilizedFrame.

        Args:
            packet: Incoming temporal prediction packet.

        Returns:
            StabilizedFrame with smoothed probabilities, margin, and gating.

        Raises:
            InvalidPacketOrderingError: If frame index or timestamp regress.
            SignerSequestrationError: If packet originates from a sequestered signer.
        """
        # 1. Monotonicity validation
        if self._last_frame_index is not None and packet.frame_index <= self._last_frame_index:
            raise InvalidPacketOrderingError(
                f"Frame index {packet.frame_index} <= previous {self._last_frame_index}"
            )
        if self._last_timestamp_ns is not None and packet.timestamp_ns < self._last_timestamp_ns:
            raise InvalidPacketOrderingError(
                f"Timestamp {packet.timestamp_ns} < previous {self._last_timestamp_ns}"
            )

        # 2. Discontinuity detection (temporal gap > delta_t_max_ms)
        if (
            self._last_timestamp_ns is not None
            and packet.delta_time_ms > self.config.delta_t_max_ms
        ):
            self.reset()

        self._last_frame_index = packet.frame_index
        self._last_timestamp_ns = packet.timestamp_ns

        # 3. Handle non-VALID frame states (NO_HAND_DETECTED, LOW_CONFIDENCE, DROPPED)
        if packet.state != TemporalFrameState.VALID:
            self._loss_counter += 1
            if self._loss_counter >= self.config.n_loss:
                self.reset()
                self._last_frame_index = packet.frame_index
                self._last_timestamp_ns = packet.timestamp_ns

            return StabilizedFrame(
                packet_id=packet.packet_id,
                frame_index=packet.frame_index,
                timestamp_ns=packet.timestamp_ns,
                state=packet.state,
                stabilized_label=None,
                smoothed_probability=None,
                margin=None,
                raw_label=None,
                raw_probability=None,
                is_gated=False,
            )

        # Reset loss counter on valid frame
        self._loss_counter = 0

        # 4. Extract valid prediction and verify Signer D sequestration
        pred = packet.prediction
        assert pred is not None  # Guaranteed by TemporalPredictionPacket invariant

        if SignerSplitDefinition().is_signer_sealed(pred.signer_id):
            raise SignerSequestrationError(
                f"Prediction contains sequestered signer '{pred.signer_id}'"
            )

        # 5. Extract raw probabilities
        if pred.probabilities is not None and len(pred.probabilities) > 0:
            raw_probs = dict(pred.probabilities)
        else:
            raw_conf = pred.confidence if pred.confidence is not None else 1.0
            raw_probs = {pred.predicted_label: raw_conf}

        raw_label = pred.predicted_label
        raw_prob = raw_probs.get(raw_label, pred.confidence if pred.confidence is not None else 0.0)

        # 6. Exponential Moving Average (EMA) smoothing
        if not self._smoothed_probs:
            self._smoothed_probs = dict(raw_probs)
        else:
            all_classes = set(self._smoothed_probs.keys()) | set(raw_probs.keys())
            alpha = self.config.alpha
            new_smoothed: dict[str, float] = {}
            for cls_label in all_classes:
                p_t = raw_probs.get(cls_label, 0.0)
                s_prev = self._smoothed_probs.get(cls_label, 0.0)
                new_smoothed[cls_label] = alpha * p_t + (1.0 - alpha) * s_prev

            # Normalize to sum = 1.0 if positive sum
            total_sum = sum(new_smoothed.values())
            if total_sum > 1e-9:
                self._smoothed_probs = {k: v / total_sum for k, v in new_smoothed.items()}
            else:
                self._smoothed_probs = new_smoothed

        # 7. Compute top-1 and top-2 margin
        sorted_probs = sorted(self._smoothed_probs.items(), key=lambda item: item[1], reverse=True)
        top_label, top_prob = sorted_probs[0] if sorted_probs else (raw_label, 0.0)
        second_prob = sorted_probs[1][1] if len(sorted_probs) > 1 else 0.0
        margin = top_prob - second_prob

        # 8. Dual-Threshold Hysteresis and Margin Gating
        is_gated = False
        stabilized_label: str | None = None
        selected_prob: float = top_prob

        if self._active_label is not None:
            active_smoothed_prob = self._smoothed_probs.get(self._active_label, 0.0)

            # Competing sign switch check: candidate exceeds enter threshold & margin
            if (
                top_label != self._active_label
                and top_prob >= self.config.theta_enter
                and margin >= self.config.delta_margin
            ):
                stabilized_label = top_label
                selected_prob = top_prob
                is_gated = True
            elif active_smoothed_prob >= self.config.theta_sustain:
                # Sustain current active sign
                stabilized_label = self._active_label
                selected_prob = active_smoothed_prob
                is_gated = True
            else:
                # Active sign fell below sustain and no candidate passed enter threshold
                stabilized_label = None
                selected_prob = top_prob
                is_gated = False
        else:
            # In IDLE: requires theta_enter and margin
            if top_prob >= self.config.theta_enter and margin >= self.config.delta_margin:
                stabilized_label = top_label
                selected_prob = top_prob
                is_gated = True
            else:
                stabilized_label = None
                selected_prob = top_prob
                is_gated = False

        model_ver = pred.feature_schema_version or "temporal_mlp_v1"
        schema_ver = pred.feature_schema_version or "4.0.0"

        return StabilizedFrame(
            packet_id=packet.packet_id,
            frame_index=packet.frame_index,
            timestamp_ns=packet.timestamp_ns,
            state=packet.state,
            stabilized_label=stabilized_label,
            smoothed_probability=selected_prob,
            margin=margin,
            raw_label=raw_label,
            raw_probability=raw_prob,
            is_gated=is_gated,
            model_version=model_ver,
            schema_version=schema_ver,
        )


__all__ = [
    "TemporalDecoderConfig",
    "StabilizedFrame",
    "TemporalDecoder",
]
