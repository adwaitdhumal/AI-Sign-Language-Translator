"""Domain models for Stage 4 Dataset C multi-tier annotation and QC.

Pure standard-library value objects conforming strictly to the approved
Stage 4 M7 collection and annotation protocol:
docs/STAGE_04_M7_DATA_COLLECTION_ANNOTATION_PROTOCOL.md

Implements:
- Tier 1: Frame-Level Record
- Tier 2: Sign Event (discrete physical hold epochs)
- Tier 3: Transition (kinematic movement trajectories)
- Tier 4: Sequence (lexical target strings and ordered signs)
- Provenance and Audit Revisions
- Explicit support for semantic uncertainty ([UNASSIGNED], [UNVERIFIED_PILOT_SEQUENCE])
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

UNASSIGNED_LABEL: str = "[UNASSIGNED]"
UNVERIFIED_TARGET: str = "[UNVERIFIED_PILOT_SEQUENCE]"


class TransitionType(StrEnum):
    """Kinematic transition classifications conforming to M7 Section 9.3."""

    INTER_SIGN = "INTER_SIGN"
    REPEATED_SIGN_PULSE = "REPEATED_SIGN_PULSE"
    ENTRY_FROM_REST = "ENTRY_FROM_REST"
    EXIT_TO_REST = "EXIT_TO_REST"
    COGNITIVE_PAUSE = "COGNITIVE_PAUSE"


class SignEventQCStatus(StrEnum):
    """Quality control lifecycle state of a Tier 2 sign event."""

    CANDIDATE = "CANDIDATE"
    PRIMARY_LABELLED = "PRIMARY_LABELLED"
    VERIFIED_CONSENSUS = "VERIFIED_CONSENSUS"
    FLAGGED_DISCREPANCY = "FLAGGED_DISCREPANCY"
    QUARANTINED = "QUARANTINED"


class FrameAccountedState(StrEnum):
    """Explicit non-sign/non-transition states for complete frame accounting."""

    SIGN = "SIGN"
    TRANSITION = "TRANSITION"
    REST = "REST"
    NO_HAND = "NO_HAND"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    DROPPED = "DROPPED"


@dataclass(frozen=True, slots=True)
class Tier1FrameRecord:
    """Per-frame ground truth record satisfying M7 Section 9.1."""

    clip_id: str
    frame_index: int
    timestamp_ms: float
    hand_detected: bool
    landmark_tracking_confidence: float
    active_tier2_sign_id: str | None = None
    active_tier3_trans_id: str | None = None
    frame_class_label: str = "NO_HAND"
    is_transition: bool = False
    frame_qc_state: str = "VALID"


@dataclass(frozen=True, slots=True)
class Tier2SignEvent:
    """Discrete physical hold epoch satisfying M7 Section 9.2."""

    sign_id: str
    clip_id: str
    label: str
    start_frame: int
    end_frame: int
    start_timestamp_ms: float
    end_timestamp_ms: float
    hold_duration_ms: float
    qc_status: SignEventQCStatus = SignEventQCStatus.CANDIDATE
    annotation_source: str = "PRIMARY_HUMAN"

    @property
    def frame_count(self) -> int:
        """Total frames spanned by this sign event (inclusive)."""
        return max(0, self.end_frame - self.start_frame + 1)

    @property
    def is_unassigned(self) -> bool:
        """True if the sign event has no verified semantic label."""
        return self.label == UNASSIGNED_LABEL


@dataclass(frozen=True, slots=True)
class Tier3Transition:
    """Kinematic movement trajectory satisfying M7 Section 9.3."""

    transition_id: str
    clip_id: str
    start_frame: int
    end_frame: int
    start_timestamp_ms: float
    end_timestamp_ms: float
    duration_ms: float
    preceding_sign_id: str | None = None
    succeeding_sign_id: str | None = None
    transition_type: TransitionType = TransitionType.INTER_SIGN
    preceding_label: str | None = None
    succeeding_label: str | None = None
    transition_qc_state: str = "VALID"
    review_metadata: dict[str, Any] | None = None

    @property
    def frame_count(self) -> int:
        """Total frames spanned by this transition interval (inclusive)."""
        return max(0, self.end_frame - self.start_frame + 1)


@dataclass(frozen=True, slots=True)
class AnnotationRevision:
    """Immutable audit log record capturing an individual annotation modification."""

    revision_id: str
    timestamp_utc: str
    reviewer_id: str
    previous_state: str
    new_state: str
    delta_summary: str
    rationale: str


@dataclass(frozen=True, slots=True)
class AnnotationProvenance:
    """Complete tamper-evident provenance record satisfying M7 Section 12.2."""

    schema_version: str
    created_at_utc: str
    primary_annotator_id: str
    audit_pass_stage: str
    source_clip_id: str
    source_clip_sha256: str
    git_commit_sha: str
    revisions: tuple[AnnotationRevision, ...] = ()


@dataclass(frozen=True, slots=True)
class Tier4SequenceAnnotation:
    """Sequence-level lexical ground truth satisfying M7 Section 9.4."""

    sequence_id: str
    clip_id: str
    signer_id: str
    session_id: str
    ordered_sign_ids: tuple[str, ...]
    ordered_sign_labels: tuple[str, ...]
    lexical_target: str
    total_frames: int
    total_duration_ms: float
    nominal_fps: float
    video_sha256: str
    provenance: AnnotationProvenance
    sign_events: tuple[Tier2SignEvent, ...] = ()
    transitions: tuple[Tier3Transition, ...] = ()
