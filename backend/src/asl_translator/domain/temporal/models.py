"""Domain models for Stage 4 temporal sequences and frame protocols.

Pure standard-library value objects following hexagonal architecture principles.
These classes have zero dependencies on NumPy, PyTorch, scikit-learn,
FastAPI, or MediaPipe runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from asl_translator.domain.recognition.models import SignPrediction
from asl_translator.domain.vision.models import Handedness, NormalizedHand


class TemporalFrameState(Enum):
    """Runtime validity/detection state of an ingested video frame."""

    VALID = "VALID"
    NO_HAND_DETECTED = "NO_HAND_DETECTED"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    DROPPED = "DROPPED"


class TemporalSegmentType(Enum):
    """Semantic classification of a continuous temporal segment within a sequence."""

    STEADY_STATE = "STEADY_STATE"
    TRANSITION = "TRANSITION"
    NEUTRAL = "NEUTRAL"


class SignerPartition(Enum):
    """Signer-aware evaluation partition."""

    TRAIN = "TRAIN"
    VALIDATION = "VALIDATION"
    TEST = "TEST"


@dataclass(frozen=True, slots=True)
class TemporalSegment:
    """An annotated continuous time interval within a temporal sequence.

    Attributes:
        label: Target sign or token label (e.g. 'A', 'B'), or None for neutral/transition.
        segment_type: STEADY_STATE, TRANSITION, or NEUTRAL.
        start_frame: Monotonic frame index marking interval start (inclusive).
        end_frame: Monotonic frame index marking interval end (inclusive).
        start_timestamp_ns: Capture timestamp at interval start in nanoseconds.
        end_timestamp_ns: Capture timestamp at interval end in nanoseconds.
        confidence: Optional annotator/model confidence in [0.0, 1.0].
        source: Optional origin of annotation (e.g., 'HUMAN_EXPERT', 'MODEL_PSEUDO').
    """

    segment_type: TemporalSegmentType
    start_frame: int
    end_frame: int
    start_timestamp_ns: int
    end_timestamp_ns: int
    label: str | None = None
    confidence: float | None = None
    source: str | None = None

    @property
    def frame_count(self) -> int:
        """Total frame duration spanned by this segment (inclusive)."""
        return max(0, self.end_frame - self.start_frame + 1)

    @property
    def duration_ms(self) -> float:
        """Continuous physical duration spanned by this segment in milliseconds."""
        return max(0.0, (self.end_timestamp_ns - self.start_timestamp_ns) / 1_000_000.0)


@dataclass(frozen=True, slots=True)
class TemporalFrameInput:
    """Standardized Stage 3 -> Stage 4 inter-stage frame packet.

    Conforms strictly to the Section 2 protocol contract in
    docs/STAGE_04_TEMPORAL_ARCHITECTURE.md.
    """

    # 1. Temporal Metadata
    frame_index: int
    timestamp_ns: int
    delta_time_ms: float

    # 2. Frame Validity & Landmarker Quality
    is_hand_detected: bool
    landmark_confidence: float

    # 3. Canonical Hand Data (when detected)
    hand: NormalizedHand | None = None
    handedness: Handedness = Handedness.UNKNOWN

    # 4. Stage 3 Feature Representation (when valid; pure standard-library tuple)
    feature_vector: tuple[float, ...] | None = None
    feature_schema_version: str | None = None

    # 5. Stage 3 Static Prediction (optional reference)
    static_prediction: SignPrediction | None = None

    # 6. Lifecycle & Annotation State
    frame_state: TemporalFrameState = TemporalFrameState.VALID
    annotation: TemporalSegment | None = None


@dataclass(frozen=True, slots=True)
class TemporalSequenceMetadata:
    """Metadata describing a contiguous temporal recording sequence or clip.

    Attributes:
        signer_id: Identifier of the signer (e.g., 'A', 'B', 'Signer01').
        session_id: Recording session or environment identifier.
        sequence_id: Globally unique identifier for this contiguous sequence.
        total_frames: Count of delivered frames in this sequence.
        fps: Nominal or measured capture frame rate.
        start_timestamp_ns: Hardware/capture timestamp of initial frame.
        end_timestamp_ns: Hardware/capture timestamp of terminal frame.
        extra_metadata: Immutable key-value pairs for additional dataset tags.
    """

    signer_id: str
    session_id: str
    sequence_id: str
    total_frames: int
    fps: float | None = None
    start_timestamp_ns: int = 0
    end_timestamp_ns: int = 0
    extra_metadata: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class TemporalSequence:
    """A fully instantiated contiguous temporal recording sequence.

    Attributes:
        metadata: Sequence identification and capture metadata.
        frames: Contiguous sequence of immutable temporal frame inputs.
        segments: Sequence of annotated segments (steady-state, transition, neutral).
    """

    metadata: TemporalSequenceMetadata
    frames: tuple[TemporalFrameInput, ...]
    segments: tuple[TemporalSegment, ...] = ()

    @property
    def frame_count(self) -> int:
        """Number of frames currently in the sequence."""
        return len(self.frames)

    @property
    def is_empty(self) -> bool:
        """True if the sequence contains zero frames."""
        return len(self.frames) == 0


@dataclass(frozen=True, slots=True)
class SignerSplitDefinition:
    """Signer-aware data partition definition for Stage 4 evaluation.

    Enforces strict signer disjointness across partitions and seals
    designated signers (e.g. Signer D).
    """

    train_signers: frozenset[str]
    val_signers: frozenset[str]
    test_signers: frozenset[str]
    sealed_signers: frozenset[str] = frozenset({"D"})

    def is_signer_sealed(self, signer_id: str) -> bool:
        """Check whether a given signer is permanently sequestered/sealed."""
        return signer_id in self.sealed_signers

    def get_partition_for_signer(self, signer_id: str) -> SignerPartition | None:
        """Determine which partition a signer belongs to, or None if unassigned."""
        if signer_id in self.train_signers:
            return SignerPartition.TRAIN
        if signer_id in self.val_signers:
            return SignerPartition.VALIDATION
        if signer_id in self.test_signers:
            return SignerPartition.TEST
        return None
