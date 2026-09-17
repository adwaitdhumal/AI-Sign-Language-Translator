"""Domain models for Stage 4 M5 temporal translation and sequence assembly.

Pure standard-library value objects following hexagonal architecture.
Zero dependencies on FastAPI, PyTorch, MediaPipe, or external NLP/LLM frameworks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from asl_translator.domain.temporal.models import (
    SignerSplitDefinition,
    TemporalFrameState,
    TemporalSignPrediction,
)
from asl_translator.domain.translation.errors import (
    InvalidPacketError,
    InvalidSignError,
    InvalidSignSequenceError,
    InvalidStatePredictionError,
    MalformedTranslationResultError,
    SignerSequestrationError,
)

# 24 static ASL alphabet letters (J and Z excluded per Stage 3/4 spec) plus SPACE
APPROVED_SIGN_VOCABULARY: Final[frozenset[str]] = frozenset(
    (
        "A",
        "B",
        "C",
        "D",
        "E",
        "F",
        "G",
        "H",
        "I",
        "K",
        "L",
        "M",
        "N",
        "O",
        "P",
        "Q",
        "R",
        "S",
        "T",
        "U",
        "V",
        "W",
        "X",
        "Y",
        "SPACE",
    )
)

VALIDATION_STATES: Final[frozenset[str]] = frozenset(
    (
        "VALIDATED",
        "FALLBACK",
        "UNVALIDATED",
    )
)


@dataclass(frozen=True, slots=True)
class TemporalPredictionPacket:
    """Standardized packet consumed by the Temporal Decoder.

    Attributes:
        packet_id: Unique identifier for this packet.
        frame_index: Terminal frame index of evaluated temporal window.
        timestamp_ns: Terminal timestamp in nanoseconds (hardware/monotonic).
        delta_time_ms: Interval since previous packet in milliseconds.
        state: Runtime validity state of frame (VALID, NO_HAND_DETECTED, LOW_CONFIDENCE, DROPPED).
        prediction: Populated when state == VALID; None otherwise.
    """

    packet_id: str
    frame_index: int
    timestamp_ns: int
    delta_time_ms: float
    state: TemporalFrameState
    prediction: TemporalSignPrediction | None = None

    def __post_init__(self) -> None:
        if not self.packet_id or not self.packet_id.strip():
            raise InvalidPacketError("packet_id must be a non-empty string")
        if self.frame_index < 0:
            raise InvalidPacketError(f"frame_index must be non-negative, got {self.frame_index}")
        if self.timestamp_ns < 0:
            raise InvalidPacketError(f"timestamp_ns must be non-negative, got {self.timestamp_ns}")
        if self.delta_time_ms < 0.0:
            raise InvalidPacketError(
                f"delta_time_ms must be non-negative, got {self.delta_time_ms}"
            )

        # State/prediction consistency validation
        if self.state == TemporalFrameState.VALID:
            if self.prediction is None:
                raise InvalidStatePredictionError(
                    f"Packet {self.packet_id} has state VALID but prediction is None"
                )
            if self.prediction.end_frame != self.frame_index:
                raise InvalidPacketError(
                    f"Packet frame_index ({self.frame_index}) does not match "
                    f"prediction end_frame ({self.prediction.end_frame})"
                )
            # Deterministic domain-level Signer D sequestration invariant check
            if SignerSplitDefinition().is_signer_sealed(self.prediction.signer_id):
                raise SignerSequestrationError(
                    f"Prediction contains sequestered signer '{self.prediction.signer_id}'"
                )
        else:
            if self.prediction is not None:
                raise InvalidStatePredictionError(
                    f"Packet {self.packet_id} has state {self.state.value} "
                    "but contains a non-None prediction"
                )


@dataclass(frozen=True, slots=True)
class DecodedSign:
    """An immutable, finalized sign event extracted from the video stream.

    Attributes:
        sign_id: Unique UUID identifying this decoded event.
        label: Recognized sign class (e.g., 'A', 'B', 'SPACE').
        start_timestamp_ns: Monotonic capture timestamp at sign start.
        end_timestamp_ns: Monotonic capture timestamp at sign finalization.
        start_frame: Initial video frame index.
        end_frame: Terminal video frame index.
        mean_probability: Mean probability score across active frames.
        min_probability: Minimum probability score during active interval.
        frame_count: Total video frames spanned by this sign.
        model_version: Model bundle used for inference provenance.
        schema_version: Feature schema version provenance (e.g., '4.0.0').
    """

    sign_id: str
    label: str
    start_timestamp_ns: int
    end_timestamp_ns: int
    start_frame: int
    end_frame: int
    mean_probability: float
    min_probability: float
    frame_count: int
    model_version: str
    schema_version: str

    def __post_init__(self) -> None:
        if not self.sign_id or not self.sign_id.strip():
            raise InvalidSignError("sign_id must be a non-empty string")
        if self.label not in APPROVED_SIGN_VOCABULARY:
            raise InvalidSignError(
                f"Sign label '{self.label}' is not in approved vocabulary: "
                f"{sorted(APPROVED_SIGN_VOCABULARY)}"
            )
        if self.start_timestamp_ns < 0:
            raise InvalidSignError(
                f"start_timestamp_ns must be non-negative, got {self.start_timestamp_ns}"
            )
        if self.end_timestamp_ns < self.start_timestamp_ns:
            raise InvalidSignError(
                f"end_timestamp_ns ({self.end_timestamp_ns}) must be >= "
                f"start_timestamp_ns ({self.start_timestamp_ns})"
            )
        if self.start_frame < 0:
            raise InvalidSignError(f"start_frame must be non-negative, got {self.start_frame}")
        if self.end_frame < self.start_frame:
            raise InvalidSignError(
                f"end_frame ({self.end_frame}) must be >= start_frame ({self.start_frame})"
            )
        if self.frame_count < 1:
            raise InvalidSignError(f"frame_count must be >= 1, got {self.frame_count}")
        if not (0.0 <= self.min_probability <= 1.0):
            raise InvalidSignError(
                f"min_probability must be in [0.0, 1.0], got {self.min_probability}"
            )
        if not (0.0 <= self.mean_probability <= 1.0):
            raise InvalidSignError(
                f"mean_probability must be in [0.0, 1.0], got {self.mean_probability}"
            )
        if self.min_probability > self.mean_probability + 1e-6:
            raise InvalidSignError(
                f"min_probability ({self.min_probability}) cannot exceed "
                f"mean_probability ({self.mean_probability})"
            )
        if not self.model_version or not self.model_version.strip():
            raise InvalidSignError("model_version must be a non-empty string")
        if not self.schema_version or not self.schema_version.strip():
            raise InvalidSignError("schema_version must be a non-empty string")

    @property
    def duration_ms(self) -> float:
        """Physical duration of the sign gesture in milliseconds."""
        return max(0.0, (self.end_timestamp_ns - self.start_timestamp_ns) / 1_000_000.0)


@dataclass(frozen=True, slots=True)
class SignSequence:
    """An immutable, chronologically ordered sequence of decoded sign events.

    Attributes:
        sequence_id: Unique identifier for signing sequence/utterance.
        signer_id: Signer identifier for provenance and partition isolation.
        signs: Strictly ordered tuple of decoded signs.
        is_final: True if sequence has terminated (e.g. hand dropped, session ended).
    """

    sequence_id: str
    signer_id: str
    signs: tuple[DecodedSign, ...]
    is_final: bool

    def __post_init__(self) -> None:
        if not self.sequence_id or not self.sequence_id.strip():
            raise InvalidSignSequenceError("sequence_id must be a non-empty string")
        if not self.signer_id or not self.signer_id.strip():
            raise InvalidSignSequenceError("signer_id must be a non-empty string")

        # Deterministic domain-level Signer D sequestration invariant check
        if SignerSplitDefinition().is_signer_sealed(self.signer_id):
            raise SignerSequestrationError(
                f"Cannot construct SignSequence for sequestered signer '{self.signer_id}'"
            )

        # Invariant 1: Strict chronological order and non-overlapping intervals
        for i in range(len(self.signs) - 1):
            curr_sign = self.signs[i]
            next_sign = self.signs[i + 1]
            if curr_sign.end_timestamp_ns > next_sign.start_timestamp_ns:
                raise InvalidSignSequenceError(
                    f"Overlapping sign timestamps at index {i} ({curr_sign.label}, "
                    f"end: {curr_sign.end_timestamp_ns}) and {i+1} ({next_sign.label}, "
                    f"start: {next_sign.start_timestamp_ns})"
                )
            if curr_sign.end_frame > next_sign.start_frame:
                raise InvalidSignSequenceError(
                    f"Overlapping sign frames at index {i} ({curr_sign.label}, "
                    f"end_frame: {curr_sign.end_frame}) and {i+1} ({next_sign.label}, "
                    f"start_frame: {next_sign.start_frame})"
                )

    @property
    def token_sequence(self) -> tuple[str, ...]:
        """Convenience accessor for token strings."""
        return tuple(s.label for s in self.signs)

    @property
    def total_duration_ms(self) -> float:
        """Total duration spanned from start of first sign to end of last sign."""
        if not self.signs:
            return 0.0
        return max(
            0.0,
            (self.signs[-1].end_timestamp_ns - self.signs[0].start_timestamp_ns) / 1_000_000.0,
        )


@dataclass(frozen=True, slots=True)
class TranslationResult:
    """Immutable result of translating a SignSequence.

    Attributes:
        translation_id: Unique translation event identifier.
        sequence_id: Identifier of the source SignSequence.
        text: Translated natural language text.
        is_partial: True if translation is streaming/incomplete.
        engine_name: Name of translation engine (e.g. 'RuleBasedTranslationAdapter').
        latency_ms: Execution latency in milliseconds.
        validation_state: Structural/semantic validation state
            ('VALIDATED', 'FALLBACK', 'UNVALIDATED').
        metadata: Provenance and engine-specific metrics (e.g. token_count, dictionary_match).
    """

    translation_id: str
    sequence_id: str
    text: str
    is_partial: bool
    engine_name: str
    latency_ms: float
    validation_state: str
    metadata: dict[str, str]

    def __post_init__(self) -> None:
        if not self.translation_id or not self.translation_id.strip():
            raise MalformedTranslationResultError("translation_id must be a non-empty string")
        if not self.sequence_id or not self.sequence_id.strip():
            raise MalformedTranslationResultError("sequence_id must be a non-empty string")
        if not self.engine_name or not self.engine_name.strip():
            raise MalformedTranslationResultError("engine_name must be a non-empty string")
        if self.latency_ms < 0.0:
            raise MalformedTranslationResultError(
                f"latency_ms must be non-negative, got {self.latency_ms}"
            )
        if self.validation_state not in VALIDATION_STATES:
            raise MalformedTranslationResultError(
                f"validation_state '{self.validation_state}' must be one of "
                f"{sorted(VALIDATION_STATES)}"
            )


__all__ = [
    "APPROVED_SIGN_VOCABULARY",
    "VALIDATION_STATES",
    "TemporalPredictionPacket",
    "DecodedSign",
    "SignSequence",
    "TranslationResult",
]
