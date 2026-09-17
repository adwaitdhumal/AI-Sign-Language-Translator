"""Deterministic sign segmenter state machine for Stage 4 M5.

Transforms a stabilized frame stream from TemporalDecoder into discrete,
immutable DecodedSign events across four states:
- IDLE
- ACTIVATING
- SIGN_ACTIVE
- TRANSITIONING

Pure standard-library implementation following hexagonal architecture.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from enum import Enum

from asl_translator.domain.temporal.models import TemporalFrameState
from asl_translator.domain.translation.decoder import StabilizedFrame, TemporalDecoder
from asl_translator.domain.translation.models import DecodedSign


class SegmenterState(Enum):
    """Structural state of the sign segmenter state machine."""

    IDLE = "IDLE"
    ACTIVATING = "ACTIVATING"
    SIGN_ACTIVE = "SIGN_ACTIVE"
    TRANSITIONING = "TRANSITIONING"


@dataclass(frozen=True, slots=True)
class SignSegmenterConfig:
    """Configuration for SignSegmenter.

    NOTE: Working engineering defaults per approved M5 architecture v1.1.3.
    """

    d_min: int = 3  # Minimum dwell frames required to confirm a sign
    n_loss: int = 3  # Hand-loss frame tolerance before terminating an active sign

    def __post_init__(self) -> None:
        if self.d_min < 1:
            raise ValueError(f"d_min must be >= 1, got {self.d_min}")
        if self.n_loss < 1:
            raise ValueError(f"n_loss must be >= 1, got {self.n_loss}")


class SignSegmenter:
    """Causal, deterministic state machine segmenting stabilized frames into DecodedSign objects."""

    def __init__(
        self,
        config: SignSegmenterConfig | None = None,
        decoder: TemporalDecoder | None = None,
    ) -> None:
        self.config = config if config is not None else SignSegmenterConfig()
        self.decoder = decoder

        self._state: SegmenterState = SegmenterState.IDLE
        self._active_label: str | None = None
        self._active_frames: list[StabilizedFrame] = []

        self._candidate_label: str | None = None
        self._candidate_frames: list[StabilizedFrame] = []

        self._competing_label: str | None = None
        self._competing_frames: list[StabilizedFrame] = []

        self._loss_frames: list[StabilizedFrame] = []

    @property
    def state(self) -> SegmenterState:
        """Current structural state of the segmenter."""
        return self._state

    @property
    def active_label(self) -> str | None:
        """The label of the currently recognized active sign, if any."""
        return self._active_label

    def reset(self) -> None:
        """Reset segmenter to initial IDLE state without finalizing current sign."""
        self._state = SegmenterState.IDLE
        self._active_label = None
        self._active_frames = []
        self._candidate_label = None
        self._candidate_frames = []
        self._competing_label = None
        self._competing_frames = []
        self._loss_frames = []
        if self.decoder is not None:
            self.decoder.set_active_label(None)

    def _create_decoded_sign(self, label: str, frames: list[StabilizedFrame]) -> DecodedSign:
        """Construct an immutable DecodedSign from accumulated active frames."""
        assert len(frames) >= 1
        probs = [
            f.smoothed_probability if f.smoothed_probability is not None else 0.0 for f in frames
        ]
        mean_p = sum(probs) / len(probs)
        min_p = min(probs)

        # Enforce valid bounds in [0.0, 1.0]
        mean_p = max(0.0, min(1.0, mean_p))
        min_p = max(0.0, min(1.0, min_p))
        if min_p > mean_p:
            min_p = mean_p

        first_f = frames[0]
        last_f = frames[-1]

        return DecodedSign(
            sign_id=f"sign_{uuid.uuid4().hex[:12]}",
            label=label,
            start_timestamp_ns=first_f.timestamp_ns,
            end_timestamp_ns=last_f.timestamp_ns,
            start_frame=first_f.frame_index,
            end_frame=last_f.frame_index,
            mean_probability=mean_p,
            min_probability=min_p,
            frame_count=len(frames),
            model_version=first_f.model_version,
            schema_version=first_f.schema_version,
        )

    def flush(self) -> DecodedSign | None:
        """Finalize and return any in-progress active sign, resetting to IDLE."""
        final_sign: DecodedSign | None = None
        if self._active_label is not None and len(self._active_frames) >= 1:
            final_sign = self._create_decoded_sign(self._active_label, self._active_frames)
        self.reset()
        return final_sign

    def process_frame(self, frame: StabilizedFrame) -> DecodedSign | None:
        """Process a stabilized frame through the segmentation state machine.

        Args:
            frame: Stabilized frame emitted by TemporalDecoder.

        Returns:
            DecodedSign when a sign gesture is finalized, or None otherwise.
        """
        emitted_sign: DecodedSign | None = None

        if self._state == SegmenterState.IDLE:
            if frame.is_gated and frame.stabilized_label is not None:
                self._candidate_label = frame.stabilized_label
                self._candidate_frames = [frame]
                if len(self._candidate_frames) >= self.config.d_min:
                    self._state = SegmenterState.SIGN_ACTIVE
                    self._active_label = self._candidate_label
                    self._active_frames = list(self._candidate_frames)
                    self._candidate_label = None
                    self._candidate_frames = []
                    if self.decoder is not None:
                        self.decoder.set_active_label(self._active_label)
                else:
                    self._state = SegmenterState.ACTIVATING

        elif self._state == SegmenterState.ACTIVATING:
            if frame.is_gated and frame.stabilized_label == self._candidate_label:
                self._candidate_frames.append(frame)
                if len(self._candidate_frames) >= self.config.d_min:
                    self._state = SegmenterState.SIGN_ACTIVE
                    self._active_label = self._candidate_label
                    self._active_frames = list(self._candidate_frames)
                    self._candidate_label = None
                    self._candidate_frames = []
                    if self.decoder is not None:
                        self.decoder.set_active_label(self._active_label)
            else:
                # Premature candidate cancellation (noise spike / rapid change)
                if frame.is_gated and frame.stabilized_label is not None:
                    # Switch candidate
                    self._candidate_label = frame.stabilized_label
                    self._candidate_frames = [frame]
                    if len(self._candidate_frames) >= self.config.d_min:
                        self._state = SegmenterState.SIGN_ACTIVE
                        self._active_label = self._candidate_label
                        self._active_frames = list(self._candidate_frames)
                        self._candidate_label = None
                        self._candidate_frames = []
                        if self.decoder is not None:
                            self.decoder.set_active_label(self._active_label)
                else:
                    self._state = SegmenterState.IDLE
                    self._candidate_label = None
                    self._candidate_frames = []

        elif self._state == SegmenterState.SIGN_ACTIVE:
            assert self._active_label is not None

            if frame.is_gated and frame.stabilized_label == self._active_label:
                # Active sign sustained
                self._active_frames.append(frame)

            elif frame.is_gated and frame.stabilized_label is not None:
                # Competing sign detected
                self._state = SegmenterState.TRANSITIONING
                self._competing_label = frame.stabilized_label
                self._competing_frames = [frame]
                if len(self._competing_frames) >= self.config.d_min:
                    # Competing sign immediately confirmed (e.g. d_min=1)
                    emitted_sign = self._create_decoded_sign(
                        self._active_label, self._active_frames
                    )
                    self._active_label = self._competing_label
                    self._active_frames = list(self._competing_frames)
                    self._competing_label = None
                    self._competing_frames = []
                    self._state = SegmenterState.SIGN_ACTIVE
                    if self.decoder is not None:
                        self.decoder.set_active_label(self._active_label)

            else:
                # Tracking lost or confidence dropped
                self._state = SegmenterState.TRANSITIONING
                self._loss_frames = [frame]
                if len(self._loss_frames) >= self.config.n_loss:
                    emitted_sign = self._create_decoded_sign(
                        self._active_label, self._active_frames
                    )
                    self.reset()

        elif self._state == SegmenterState.TRANSITIONING:
            assert self._active_label is not None

            if self._competing_label is not None:
                # Evaluating candidate competing sign
                if frame.is_gated and frame.stabilized_label == self._competing_label:
                    self._competing_frames.append(frame)
                    if len(self._competing_frames) >= self.config.d_min:
                        # Confirmed transition to competing sign
                        emitted_sign = self._create_decoded_sign(
                            self._active_label, self._active_frames
                        )
                        self._active_label = self._competing_label
                        self._active_frames = list(self._competing_frames)
                        self._competing_label = None
                        self._competing_frames = []
                        self._state = SegmenterState.SIGN_ACTIVE
                        if self.decoder is not None:
                            self.decoder.set_active_label(self._active_label)
                elif frame.is_gated and frame.stabilized_label == self._active_label:
                    # Abort competing candidate; previous active sign re-asserted
                    self._competing_label = None
                    self._competing_frames = []
                    self._active_frames.append(frame)
                    self._state = SegmenterState.SIGN_ACTIVE
                elif frame.state != TemporalFrameState.VALID:
                    # Hand lost during transition
                    emitted_sign = self._create_decoded_sign(
                        self._active_label, self._active_frames
                    )
                    self.reset()
                else:
                    # After d_min indeterminate frames, finalize active sign
                    self._competing_frames.append(frame)
                    if len(self._competing_frames) >= self.config.d_min:
                        emitted_sign = self._create_decoded_sign(
                            self._active_label, self._active_frames
                        )
                        self.reset()

            else:
                # Evaluating hand-loss or confidence degradation
                if frame.state != TemporalFrameState.VALID or not frame.is_gated:
                    self._loss_frames.append(frame)
                    if len(self._loss_frames) >= self.config.n_loss:
                        emitted_sign = self._create_decoded_sign(
                            self._active_label, self._active_frames
                        )
                        self.reset()
                elif frame.is_gated and frame.stabilized_label == self._active_label:
                    # Brief glitch recovered: resume active sign
                    self._loss_frames = []
                    self._active_frames.append(frame)
                    self._state = SegmenterState.SIGN_ACTIVE
                elif frame.is_gated and frame.stabilized_label is not None:
                    # New sign emerged after brief drop: finalize prior sign and activate new
                    emitted_sign = self._create_decoded_sign(
                        self._active_label, self._active_frames
                    )
                    self._active_label = None
                    self._active_frames = []
                    self._loss_frames = []
                    self._candidate_label = frame.stabilized_label
                    self._candidate_frames = [frame]
                    if len(self._candidate_frames) >= self.config.d_min:
                        self._state = SegmenterState.SIGN_ACTIVE
                        self._active_label = self._candidate_label
                        self._active_frames = list(self._candidate_frames)
                        self._candidate_label = None
                        self._candidate_frames = []
                        if self.decoder is not None:
                            self.decoder.set_active_label(self._active_label)
                    else:
                        self._state = SegmenterState.ACTIVATING
                        if self.decoder is not None:
                            self.decoder.set_active_label(None)

        return emitted_sign


__all__ = [
    "SegmenterState",
    "SignSegmenterConfig",
    "SignSegmenter",
]
