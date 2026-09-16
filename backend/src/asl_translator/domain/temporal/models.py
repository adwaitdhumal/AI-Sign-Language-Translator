"""Domain models for Stage 4 temporal sequences and frame protocols.

Pure standard-library value objects following hexagonal architecture principles.
These classes have zero dependencies on NumPy, PyTorch, scikit-learn,
FastAPI, or MediaPipe runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from asl_translator.domain.recognition.models import SignPrediction
from asl_translator.domain.temporal.errors import MissingFeatureVectorError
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

    train_signers: frozenset[str] = frozenset()
    val_signers: frozenset[str] = frozenset()
    test_signers: frozenset[str] = frozenset()
    sealed_signers: frozenset[str] = frozenset({"D"})

    def is_signer_sealed(self, signer_id: str) -> bool:
        """Check whether a given signer is permanently sequestered/sealed."""
        return signer_id in self.sealed_signers or signer_id.strip() in self.sealed_signers

    def get_partition_for_signer(self, signer_id: str) -> SignerPartition | None:
        """Determine which partition a signer belongs to, or None if unassigned."""
        if signer_id in self.train_signers:
            return SignerPartition.TRAIN
        if signer_id in self.val_signers:
            return SignerPartition.VALIDATION
        if signer_id in self.test_signers:
            return SignerPartition.TEST
        return None


class MissingHandPolicy(Enum):
    """Policy governing handling of frames where hand detection was lost."""

    """Policy governing handling of frames where hand detection was lost.

    - SKIP_WINDOW: Drops windows containing more than max_missing_hands missing-hand frames.
    - REJECT: Raises WindowMissingHandPolicyError when missing-hand frames exceed max_missing_hands.
    - ALLOW: Permits construction of a structurally valid TemporalWindow containing missing-hand
      frames, recording missing_hand_count in metadata.

    IMPORTANT CONTRACT NOTE:
    ALLOW permits the windowing pipeline to construct and emit a structurally valid TemporalWindow
    even when frames lack hand detections. However, ALLOW does NOT make the resulting window
    automatically model-ready: frames with missing hands strictly retain feature_vector=None.
    Calling window.to_feature_matrix() without explicit padding (the default pad_missing=False)
    will raise MissingFeatureVectorError. No synthetic or zero feature vectors are silently
    fabricated.
    """

    SKIP_WINDOW = "SKIP_WINDOW"
    REJECT = "REJECT"
    ALLOW = "ALLOW"


@dataclass(frozen=True, slots=True)
class TemporalWindowConfig:
    """Configuration for temporal window construction.

    Attributes:
        window_size: Number of consecutive frames W in each window (W >= 1).
        stride: Step size S between successive window starts (S >= 1).
        max_missing_hands: Maximum allowed missing-hand frames per window.
        missing_hand_policy: Action when missing-hand frames exceed max_missing_hands.
        max_gap_duration_ms: Maximum allowed gap between consecutive frames before
            a temporal discontinuity is declared (default 200.0 ms per M0 architecture).
        allow_cross_segment_boundaries: If False, windows cannot cross annotated segment boundaries.
        drop_incomplete_windows: If True, trailing frames (< W) are dropped. If False,
            raises IncompleteWindowError when trailing frames exist.
        target_feature_schema: Expected feature schema version (e.g. '4.0.0').
        expected_feature_dimension: Expected feature vector dimension (e.g. 111).
    """

    window_size: int = 12
    stride: int = 1
    max_missing_hands: int = 0
    missing_hand_policy: MissingHandPolicy = MissingHandPolicy.SKIP_WINDOW
    max_gap_duration_ms: float = 200.0
    allow_cross_segment_boundaries: bool = True
    drop_incomplete_windows: bool = True
    target_feature_schema: str = "4.0.0"
    expected_feature_dimension: int | None = 111


@dataclass(frozen=True, slots=True)
class TemporalWindowMetadata:
    """Metadata describing a fixed-size temporal window.

    Attributes:
        window_id: Deterministic identifier for this window.
        signer_id: Signer identifier inherited from source sequence.
        session_id: Session identifier inherited from source sequence.
        sequence_id: Sequence identifier inherited from source sequence.
        window_index: 0-based sequential window index within the source sequence.
        start_frame: frame_index of the initial frame in the window.
        end_frame: frame_index of the terminal frame in the window.
        start_timestamp_ns: timestamp_ns of the initial frame in the window.
        end_timestamp_ns: timestamp_ns of the terminal frame in the window.
        window_size: Number of frames W in this window.
        stride: Stride S used when constructing this window.
        feature_schema_version: Schema version of features within this window.
        feature_dimension: Dimension of feature vectors within this window.
        primary_label: Dominant or annotated sign label, or None.
        primary_segment_type: Segment type (STEADY_STATE, TRANSITION, NEUTRAL), or None.
        is_transition_window: True if window spans or contains an inter-sign transition.
        missing_hand_count: Number of frames in this window where hand was not detected.
        extra_metadata: Immutable key-value pairs for additional dataset tags.
    """

    window_id: str
    signer_id: str
    session_id: str
    sequence_id: str
    window_index: int
    start_frame: int
    end_frame: int
    start_timestamp_ns: int
    end_timestamp_ns: int
    window_size: int
    stride: int
    feature_schema_version: str | None
    feature_dimension: int | None
    primary_label: str | None = None
    primary_segment_type: TemporalSegmentType | None = None
    is_transition_window: bool = False
    missing_hand_count: int = 0
    extra_metadata: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class TemporalWindow:
    """A single contiguous temporal window of W frames.

    Attributes:
        metadata: Window identity, timing, schema, and boundary metadata.
        frames: Contiguous sequence of exactly W TemporalFrameInput instances.
    """

    metadata: TemporalWindowMetadata
    frames: tuple[TemporalFrameInput, ...]

    @property
    def frame_count(self) -> int:
        """Count of frames in this window."""
        return len(self.frames)

    @property
    def duration_ms(self) -> float:
        """Physical continuous duration spanned by this window in milliseconds."""
        return max(
            0.0,
            (self.metadata.end_timestamp_ns - self.metadata.start_timestamp_ns) / 1_000_000.0,
        )

    @property
    def temporal_span_ms(self) -> float:
        """Continuous physical duration spanned by the frames in this window: (W - 1) * delta_t."""
        return self.duration_ms

    @property
    def feature_dimension(self) -> int | None:
        """Feature vector dimension of frames in this window."""
        return self.metadata.feature_dimension

    def to_feature_matrix(
        self, pad_missing: bool = False, pad_value: float = 0.0
    ) -> tuple[tuple[float, ...], ...]:
        """Extract a [W, feature_dim] matrix as pure immutable tuples.

        Args:
            pad_missing: If True, frames lacking feature vectors are padded with pad_value.
                If False (default), frames with missing feature vectors raise
                MissingFeatureVectorError. Silent fabrication of synthetic feature vectors is
                strictly prohibited; callers must explicitly request padding if required.
            pad_value: Value to pad missing features with when pad_missing=True.

        Returns:
            A tuple of W tuples of length feature_dim representing [W, feature_dim].

        Raises:
            MissingFeatureVectorError: If any frame is missing feature_vector
                and pad_missing is False.
        """
        dim = self.metadata.feature_dimension or (
            111 if self.metadata.feature_schema_version == "4.0.0" else None
        )
        matrix: list[tuple[float, ...]] = []
        for idx, f in enumerate(self.frames):
            if f.feature_vector is not None:
                matrix.append(f.feature_vector)
            elif pad_missing and dim is not None:
                matrix.append(tuple(pad_value for _ in range(dim)))
            else:
                raise MissingFeatureVectorError(
                    f"Frame {f.frame_index} at position {idx} in window {self.metadata.window_id} "
                    f"has no feature vector"
                )
        return tuple(matrix)


@dataclass(frozen=True, slots=True)
class TemporalModelInput:
    """Standardized, model-ready temporal sequence tensor and metadata.

    Attributes:
        features: Dense immutable tuple of W tuples of length D representing [W, D].
        window_id: Deterministic window identifier inherited from TemporalWindow.
        signer_id: Signer identifier for partition isolation.
        session_id: Recording session identifier.
        sequence_id: Source continuous sequence identifier.
        start_frame: Initial frame index of the window.
        end_frame: Terminal frame index of the window.
        start_timestamp_ns: Initial capture timestamp in nanoseconds.
        end_timestamp_ns: Terminal capture timestamp in nanoseconds.
        window_size: Number of temporal steps W.
        feature_dimension: Dimension of feature vector at each step D.
        representation_name: Identifier of representation (e.g. 'feature_vector_v4',
            'raw_landmarks').
        feature_schema_version: Schema version string (e.g. '4.0.0') or None for raw landmarks.
    """

    features: tuple[tuple[float, ...], ...]
    window_id: str
    signer_id: str
    session_id: str
    sequence_id: str
    start_frame: int
    end_frame: int
    start_timestamp_ns: int
    end_timestamp_ns: int
    window_size: int
    feature_dimension: int
    representation_name: str
    feature_schema_version: str | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """Tensor shape [W, D]."""
        return (self.window_size, self.feature_dimension)

    @property
    def duration_ms(self) -> float:
        """Physical continuous duration in milliseconds."""
        return max(0.0, (self.end_timestamp_ns - self.start_timestamp_ns) / 1_000_000.0)


@dataclass(frozen=True, slots=True)
class TemporalSignPrediction:
    """Minimal typed result emitted by a temporal model interface.

    Attributes:
        predicted_label: Predicted sign or character label (e.g. 'A', 'B').
        window_id: Identifier of the source TemporalWindow / TemporalModelInput.
        signer_id: Signer identifier.
        session_id: Session identifier.
        sequence_id: Sequence identifier.
        start_frame: Initial frame index of evaluated window.
        end_frame: Terminal frame index of evaluated window.
        start_timestamp_ns: Initial timestamp in nanoseconds.
        end_timestamp_ns: Terminal timestamp in nanoseconds.
        temporal_span_ms: Continuous physical duration spanned by evaluated window.
        feature_schema_version: Feature schema version of model input, if applicable.
    """

    predicted_label: str
    window_id: str
    signer_id: str
    session_id: str
    sequence_id: str
    start_frame: int
    end_frame: int
    start_timestamp_ns: int
    end_timestamp_ns: int
    temporal_span_ms: float
    feature_schema_version: str | None = None
    confidence: float | None = None
    probabilities: dict[str, float] | None = None
