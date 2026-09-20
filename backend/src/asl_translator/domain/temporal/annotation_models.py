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

# Authoritative Stage 3/M4 static fingerspelling manual alphabet (K=24 static letters)
VALID_ASL_ALPHABET: tuple[str, ...] = (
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
)


class SemanticCompletenessState(StrEnum):
    """Semantic maturity status of an annotation sequence."""

    UNASSIGNED_PILOT = "UNASSIGNED_PILOT"
    PARTIALLY_ASSIGNED = "PARTIALLY_ASSIGNED"
    VERIFIED_SEMANTIC_GROUND_TRUTH = "VERIFIED_SEMANTIC_GROUND_TRUTH"


class DispositionStatus(StrEnum):
    """Formal lifecycle disposition of a Dataset C session or clip."""

    PENDING = "pending"
    CANDIDATE = "candidate"
    QUARANTINED = "quarantined"
    REJECTED = "rejected"
    ADMITTED = "admitted"


class RepertoireCategory(StrEnum):
    """Authoritative 11 continuous signing categories from M7 Section 7.1."""

    ISOLATED_STATIC_CALIBRATION = "isolated_static_calibration"
    CONTINUOUS_WORDS = "continuous_words"
    REPEATED_SIGNS = "repeated_signs"
    CONTRASTING_TRANSITIONS = "contrasting_transitions"
    VARIABLE_SPEED = "variable_speed"
    VARIABLE_PAUSES = "variable_pauses"
    RESTING_POSTURES = "resting_postures"
    HAND_LOSS_OCCLUSION = "hand_loss_occlusion"
    CONFUSABLE_SUBSETS = "confusable_subsets"
    ALPHANUMERIC_SEQUENCES = "alphanumeric_sequences"
    CONVERSATIONAL_PHRASES = "conversational_phrases"

    # Backwards-compatibility aliases for early pilot metadata
    INGRESS_EGRESS = "ingress_egress"
    CONTROLLED_OCCLUSIONS = "controlled_occlusions"
    CONFUSABLE_SEQUENCES = "confusable_sequences"
    COARTICULATION = "coarticulation"
    UNSPECIFIED = "unspecified"


class SpeedTier(StrEnum):
    """Observational signing tempo categories from M7 Section 7.1 (PROPOSED / UNVALIDATED)."""

    SLOW = "slow"  # 1-2 signs/s (Proposed / Unvalidated)
    NORMAL = "normal"  # 2-4 signs/s (Proposed / Unvalidated)
    FAST = "fast"  # >4 signs/s  (Proposed / Unvalidated)
    UNSPECIFIED = "unspecified"


class PauseTier(StrEnum):
    """Observational pause duration categories from M7 Section 7.1 (PROPOSED / UNVALIDATED)."""

    MICRO = "micro"  # 50-150 ms (Proposed / Unvalidated)
    LEXICAL = "lexical"  # 300-800 ms (Proposed / Unvalidated)
    EXTENDED = "extended"  # >1000 ms (Proposed / Unvalidated)
    NONE = "none"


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


# CRITICAL GOVERNANCE INVARIANT ON GAP:
# 'GAP' is an internal structural / QC diagnostic condition indicating
# missing, discontinuous, or unaccounted frame coverage intervals.
# 'GAP' is strictly NOT:
# - a member of FrameAccountedState
# - a semantic ground-truth class or label
# - a member of VALID_ASL_ALPHABET
# - an admitted dataset label
# Frame accounting requires every valid frame to resolve to one of the canonical
# FrameAccountedState members below.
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

    @property
    def is_valid_alphabet_letter(self) -> bool:
        """True if label is one of the 24 valid static ASL alphabet letters."""
        return self.label in VALID_ASL_ALPHABET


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

    @property
    def has_unassigned_labels(self) -> bool:
        """True if any Tier 2 sign event retains the [UNASSIGNED] placeholder."""
        return any(e.is_unassigned for e in self.sign_events)

    @property
    def has_unverified_target(self) -> bool:
        """True if Tier 4 lexical target retains the [UNVERIFIED_PILOT_SEQUENCE] placeholder."""
        return self.lexical_target == UNVERIFIED_TARGET

    @property
    def is_semantically_complete(self) -> bool:
        """True if all sign events are valid ASL letters and lexical target is verified."""
        if not self.sign_events:
            return False
        all_letters_valid = all(e.is_valid_alphabet_letter for e in self.sign_events)
        target_verified = not self.has_unverified_target
        return all_letters_valid and target_verified

    @property
    def semantic_state(self) -> SemanticCompletenessState:
        """Current semantic maturity status of the sequence."""
        if self.has_unassigned_labels:
            if any(e.is_valid_alphabet_letter for e in self.sign_events):
                return SemanticCompletenessState.PARTIALLY_ASSIGNED
            return SemanticCompletenessState.UNASSIGNED_PILOT
        if self.is_semantically_complete:
            return SemanticCompletenessState.VERIFIED_SEMANTIC_GROUND_TRUTH
        return SemanticCompletenessState.PARTIALLY_ASSIGNED


@dataclass(frozen=True, slots=True)
class SemanticValidationResult:
    """Validation report evaluating semantic ground truth readiness."""

    is_verified_ground_truth: bool
    semantic_state: SemanticCompletenessState
    total_events: int
    verified_events_count: int
    unassigned_events_count: int
    lexical_target: str
    lexical_target_verified: bool
    issues: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ExternalGovernanceAuthorization:
    """External governance authorization boundary record.

    CRITICAL GOVERNANCE INVARIANT:
    Software tokens, application code, or internal service methods CANNOT
    self-manufacture governance approval. An authorization token represents
    an external programmatic safety lock, not evidence of governance consensus.

    The three states must never be conflated:
    1. Proposal (analysis recommendation / audit finding)
    2. Authorization Evidence (external multi-party signed governance record)
    3. Manifest Mutation (gated, authorized operational execution)
    """

    authorization_token: str
    approver_id: str
    approval_reference: str  # e.g., "STAGE4-GOV-M8-APPROVAL-REF-..."
    evidence_document: (
        str  # e.g., "docs/STAGE_04_M8E_DATASET_C_GOVERNANCE_RESOLUTION_AND_EXPANSION_PLAN.md"
    )
    issued_at_utc: str


@dataclass(frozen=True, slots=True)
class DispositionProposal:
    """Formal, immutable disposition proposal record for Senior Lead review.

    CRITICAL GOVERNANCE INVARIANTS:
    1. A DispositionProposal is strictly an analysis recommendation/proposal,
       NEVER an authoritative disposition or approval.
    2. Generating or holding a DispositionProposal NEVER mutates the dataset manifest.
    3. is_authoritative defaults to False and can only be marked True when applied
       via an authorized governance workflow with formal ExternalGovernanceAuthorization evidence.
    """

    proposal_id: str
    target_type: str  # "SESSION" | "CLIP"
    target_id: str  # e.g., "SES01", "C-S001-SES01-CLIP001"
    signer_id: str
    session_id: str
    current_status: str
    proposed_status: str  # "quarantined" | "rejected" | "admitted"
    rationale: str
    evidence_summary: dict[str, Any]
    created_at_utc: str
    proposal_label: str = ""  # e.g., "QUARANTINE — PROPOSAL / PENDING AUTHORIZATION"
    is_authoritative: bool = False
    requires_authorization: bool = True
    applied: bool = False
    applied_at_utc: str | None = None
    authorized_by: str | None = None


@dataclass(frozen=True, slots=True)
class CollectionMetadata:
    """Comprehensive capture metadata conforming to M7 Section 4 and M8-E.

    Captures device, resolution, tempo, and kinematic variation metadata.
    """

    signer_id: str
    session_id: str
    clip_id: str
    repertoire_category: str
    camera_device_id: int | str
    resolution: tuple[int, int]
    nominal_fps: float
    speed_tier: str = SpeedTier.UNSPECIFIED.value
    pause_tier: str = PauseTier.NONE.value
    is_repeated_sign_sample: bool = False
    has_ingress_egress: bool = False
    has_hand_loss_occlusion: bool = False
    notes: str = ""
    operator_id: str = "operator"
    captured_at_utc: str = ""
