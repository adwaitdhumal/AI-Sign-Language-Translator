"""Deterministic domain validation rules for multi-tier annotations.

Enforces structural validity, boundary integrity, mutual non-overlap,
repeated-sign pulse invariants, lexical alignment, complete frame accounting,
and provenance standards without external framework dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
import re

from asl_translator.domain.temporal.annotation_models import (
    UNASSIGNED_LABEL,
    UNVERIFIED_TARGET,
    VALID_ASL_ALPHABET,
    AnnotationProvenance,
    FrameAccountedState,
    SemanticValidationResult,
    Tier1FrameRecord,
    Tier2SignEvent,
    Tier3Transition,
    Tier4SequenceAnnotation,
    TransitionType,
)
from asl_translator.domain.temporal.errors import (
    AnnotationValidationError,
    DuplicateEventIdError,
    FrameAccountingError,
    InvalidSegmentBoundaryError,
    InvalidSignerSessionClipHierarchyError,
    InvalidTransitionError,
    OverlappingSegmentsError,
    RepeatedSignPulseMissingError,
    SemanticGroundTruthError,
    SignerSequestrationError,
    UnverifiedLexicalTargetError,
)

SHA256_HEX_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
CLIP_HIERARCHY_PATTERN = re.compile(r"^C-(S\d{3})-(SES\d{2})-CLIP\d{3}$")


def validate_sign_event(
    event: Tier2SignEvent,
    total_frames: int | None = None,
) -> None:
    """Validate a single Tier 2 discrete sign event."""
    if not event.sign_id or not event.sign_id.strip():
        raise AnnotationValidationError("Tier 2 sign_id cannot be empty")

    if not event.clip_id or not event.clip_id.strip():
        raise AnnotationValidationError("Tier 2 clip_id cannot be empty")

    if not event.label or not event.label.strip():
        raise AnnotationValidationError("Tier 2 label cannot be empty")

    if event.start_frame < 0:
        raise InvalidSegmentBoundaryError(
            f"Sign event start_frame must be non-negative, got {event.start_frame}"
        )

    if event.end_frame < event.start_frame:
        raise InvalidSegmentBoundaryError(
            f"Sign event end_frame ({event.end_frame}) cannot precede "
            f"start_frame ({event.start_frame})"
        )

    if event.start_timestamp_ms < 0.0:
        raise InvalidSegmentBoundaryError(
            f"Sign event start_timestamp_ms must be non-negative, got {event.start_timestamp_ms}"
        )

    if event.end_timestamp_ms < event.start_timestamp_ms:
        raise InvalidSegmentBoundaryError(
            f"Sign event end_timestamp_ms ({event.end_timestamp_ms}) cannot precede "
            f"start_timestamp_ms ({event.start_timestamp_ms})"
        )

    if event.hold_duration_ms < 0.0:
        raise AnnotationValidationError(
            f"Sign event hold_duration_ms must be non-negative, got {event.hold_duration_ms}"
        )

    if total_frames is not None:
        if event.start_frame >= total_frames:
            raise InvalidSegmentBoundaryError(
                f"Sign event start_frame ({event.start_frame}) must be < {total_frames}"
            )
        if event.end_frame >= total_frames:
            raise InvalidSegmentBoundaryError(
                f"Sign event end_frame ({event.end_frame}) must be < {total_frames}"
            )


def validate_transition(
    transition: Tier3Transition,
    total_frames: int | None = None,
) -> None:
    """Validate a single Tier 3 kinematic transition."""
    if not transition.transition_id or not transition.transition_id.strip():
        raise InvalidTransitionError("Tier 3 transition_id cannot be empty")

    if not transition.clip_id or not transition.clip_id.strip():
        raise InvalidTransitionError("Tier 3 clip_id cannot be empty")

    if transition.start_frame < 0:
        raise InvalidSegmentBoundaryError(
            f"Transition start_frame must be non-negative, got {transition.start_frame}"
        )

    if transition.end_frame < transition.start_frame:
        raise InvalidSegmentBoundaryError(
            f"Transition end_frame ({transition.end_frame}) cannot precede "
            f"start_frame ({transition.start_frame})"
        )

    if transition.start_timestamp_ms < 0.0:
        raise InvalidSegmentBoundaryError(
            "Transition start_timestamp_ms must be non-negative, "
            f"got {transition.start_timestamp_ms}"
        )

    if transition.end_timestamp_ms < transition.start_timestamp_ms:
        raise InvalidSegmentBoundaryError(
            f"Transition end_timestamp_ms ({transition.end_timestamp_ms}) cannot precede "
            f"start_timestamp_ms ({transition.start_timestamp_ms})"
        )

    if transition.duration_ms < 0.0:
        raise InvalidTransitionError(
            f"Transition duration_ms must be non-negative, got {transition.duration_ms}"
        )

    if total_frames is not None:
        if transition.start_frame >= total_frames:
            raise InvalidSegmentBoundaryError(
                f"Transition start_frame ({transition.start_frame}) must be < "
                f"total_frames ({total_frames})"
            )
        if transition.end_frame >= total_frames:
            raise InvalidSegmentBoundaryError(
                f"Transition end_frame ({transition.end_frame}) must be < "
                f"total_frames ({total_frames})"
            )

    # Canonical TransitionType validation: composite / slash-separated types strictly forbidden
    type_raw = transition.transition_type
    type_str = type_raw.value if isinstance(type_raw, TransitionType) else str(type_raw)
    if "/" in type_str:
        raise InvalidTransitionError(
            f"Composite slash-separated transition type '{type_str}' is strictly forbidden. "
            "Every transition must have exactly one canonical TransitionType."
        )
    if not isinstance(type_raw, TransitionType):
        try:
            TransitionType(type_raw)
        except (ValueError, TypeError) as err:
            raise InvalidTransitionError(
                f"Invalid canonical transition type '{type_raw}'. Must be a valid TransitionType."
            ) from err

    if transition.review_metadata is not None and not isinstance(transition.review_metadata, dict):
        raise InvalidTransitionError("Transition review_metadata must be a dictionary if present")

    # Transition topology rules
    if transition.transition_type == TransitionType.ENTRY_FROM_REST:
        if transition.succeeding_sign_id is None:
            raise InvalidTransitionError(
                "ENTRY_FROM_REST transition must specify succeeding_sign_id"
            )
    elif transition.transition_type == TransitionType.EXIT_TO_REST:
        if transition.preceding_sign_id is None:
            raise InvalidTransitionError("EXIT_TO_REST transition must specify preceding_sign_id")
    elif transition.transition_type in (
        TransitionType.INTER_SIGN,
        TransitionType.REPEATED_SIGN_PULSE,
        TransitionType.COGNITIVE_PAUSE,
    ) and (not transition.preceding_sign_id or not transition.succeeding_sign_id):
        raise InvalidTransitionError(
            f"{transition.transition_type.value} transition must specify both "
            f"preceding_sign_id and succeeding_sign_id"
        )


# Alias for explicit tier naming consistency
validate_tier3_transition = validate_transition


def validate_provenance(prov: AnnotationProvenance) -> None:
    """Validate completeness and cryptographic integrity of annotation provenance."""
    if not prov.schema_version or not prov.schema_version.strip():
        raise AnnotationValidationError("AnnotationProvenance schema_version cannot be empty")

    if not prov.primary_annotator_id or not prov.primary_annotator_id.strip():
        raise AnnotationValidationError("AnnotationProvenance primary_annotator_id cannot be empty")

    if not prov.source_clip_id or not prov.source_clip_id.strip():
        raise AnnotationValidationError("AnnotationProvenance source_clip_id cannot be empty")

    if not prov.source_clip_sha256 or not SHA256_HEX_PATTERN.match(prov.source_clip_sha256):
        raise AnnotationValidationError(
            f"AnnotationProvenance source_clip_sha256 must be a valid 64-char hex string, "
            f"got '{prov.source_clip_sha256}'"
        )

    if not prov.git_commit_sha or len(prov.git_commit_sha.strip()) < 7:
        raise AnnotationValidationError(
            f"AnnotationProvenance git_commit_sha must be at least 7 chars, "
            f"got '{prov.git_commit_sha}'"
        )

    if not prov.created_at_utc or not prov.created_at_utc.strip():
        raise AnnotationValidationError("AnnotationProvenance created_at_utc cannot be empty")


def validate_signer_session_clip_hierarchy(
    signer_id: str,
    session_id: str,
    clip_id: str,
) -> None:
    """Validate hierarchical consistency among signer, session, and clip identifiers.

    Enforces deterministic Signer D sequestration and verifies that structured
    Dataset C clip identifiers match their declaring session and signer.
    """
    clean_signer = signer_id.strip()
    upper_signer = clean_signer.upper()
    if upper_signer in ("D", "SIGNERD", "SIGNER_D", "SIGNER-D", "C-SD") or upper_signer == "D":
        raise SignerSequestrationError(
            f"Signer identifier '{signer_id}' violates Signer D sequestration. "
            "Stage 3 sealed test Signer D is strictly sequestered from Dataset C."
        )

    clean_session = session_id.strip().upper()
    match = CLIP_HIERARCHY_PATTERN.match(clip_id.strip())
    if match:
        clip_signer_token, clip_session = match.group(1), match.group(2)
        if clean_session != clip_session:
            raise InvalidSignerSessionClipHierarchyError(
                f"Session ID '{session_id}' does not match session in '{clip_id}'"
            )
        signer_normalized = upper_signer.removeprefix("C-")
        if signer_normalized != clip_signer_token:
            raise InvalidSignerSessionClipHierarchyError(
                f"Signer ID '{signer_id}' does not match signer in '{clip_id}'"
            )


def validate_tier4_sequence_annotation(
    seq: Tier4SequenceAnnotation,
    frame_records: Sequence[Tier1FrameRecord] | None = None,
) -> None:
    """Validate sequence-level consistency across all four annotation tiers."""
    if not seq.sequence_id or not seq.sequence_id.strip():
        raise AnnotationValidationError("Sequence sequence_id cannot be empty")

    if not seq.clip_id or not seq.clip_id.strip():
        raise AnnotationValidationError("Sequence clip_id cannot be empty")

    if seq.sequence_id != seq.clip_id:
        raise AnnotationValidationError(
            f"Sequence sequence_id ('{seq.sequence_id}') must match clip_id ('{seq.clip_id}')"
        )

    if not seq.signer_id or not seq.signer_id.strip():
        raise AnnotationValidationError("Sequence signer_id cannot be empty")

    if not seq.session_id or not seq.session_id.strip():
        raise AnnotationValidationError("Sequence session_id cannot be empty")

    # Enforce hierarchy and Signer D sequestration
    validate_signer_session_clip_hierarchy(seq.signer_id, seq.session_id, seq.clip_id)

    # Validate uniqueness of Tier 2 sign_ids and Tier 3 transition_ids
    seen_event_ids: set[str] = set()
    for e in seq.sign_events:
        if e.sign_id in seen_event_ids:
            raise DuplicateEventIdError(
                f"Duplicate event ID '{e.sign_id}' detected in sequence '{seq.sequence_id}'"
            )
        seen_event_ids.add(e.sign_id)

    for t in seq.transitions:
        if t.transition_id in seen_event_ids:
            raise DuplicateEventIdError(
                f"Duplicate event ID '{t.transition_id}' detected in sequence '{seq.sequence_id}'"
            )
        seen_event_ids.add(t.transition_id)

    if seq.total_frames <= 0:
        raise AnnotationValidationError(
            f"Sequence total_frames must be strictly positive, got {seq.total_frames}"
        )

    if seq.total_duration_ms <= 0.0:
        raise AnnotationValidationError(
            f"Sequence total_duration_ms must be strictly positive, got {seq.total_duration_ms}"
        )

    if seq.nominal_fps <= 0.0:
        raise AnnotationValidationError(
            f"Sequence nominal_fps must be strictly positive, got {seq.nominal_fps}"
        )

    if not seq.video_sha256 or not SHA256_HEX_PATTERN.match(seq.video_sha256):
        raise AnnotationValidationError(
            f"Sequence video_sha256 must be a valid 64-char hex string, got '{seq.video_sha256}'"
        )

    # Validate provenance linkages
    validate_provenance(seq.provenance)
    if seq.provenance.source_clip_id != seq.clip_id:
        raise AnnotationValidationError(
            f"Provenance source_clip_id ('{seq.provenance.source_clip_id}') does not match "
            f"sequence clip_id ('{seq.clip_id}')"
        )
    if seq.provenance.source_clip_sha256.lower() != seq.video_sha256.lower():
        raise AnnotationValidationError(
            f"Provenance source_clip_sha256 ('{seq.provenance.source_clip_sha256}') does not match "
            f"sequence video_sha256 ('{seq.video_sha256}')"
        )

    # Validate Tier 2 Sign Events
    for e in seq.sign_events:
        validate_sign_event(e, total_frames=seq.total_frames)
        if e.clip_id != seq.clip_id:
            raise AnnotationValidationError(
                f"Sign event {e.sign_id} clip_id ('{e.clip_id}') != sequence ('{seq.clip_id}')"
            )

    # Validate Tier 3 Transitions
    for t in seq.transitions:
        validate_transition(t, total_frames=seq.total_frames)
        if t.clip_id != seq.clip_id:
            raise AnnotationValidationError(
                f"Transition {t.transition_id} clip ('{t.clip_id}') != sequence ('{seq.clip_id}')"
            )

    # 1. Chronological order & non-overlap among Tier 2 events
    prev_event: Tier2SignEvent | None = None
    for e in seq.sign_events:
        if prev_event is not None and e.start_frame <= prev_event.end_frame:
            raise OverlappingSegmentsError(
                f"Tier 2 sign event {e.sign_id} (frames {e.start_frame}..{e.end_frame}) "
                f"overlaps with previous event {prev_event.sign_id} "
                f"(frames {prev_event.start_frame}..{prev_event.end_frame})"
            )
        prev_event = e

    # 2. Chronological order & non-overlap among Tier 3 transitions
    prev_trans: Tier3Transition | None = None
    for t in seq.transitions:
        if prev_trans is not None and t.start_frame <= prev_trans.end_frame:
            raise OverlappingSegmentsError(
                f"Tier 3 transition {t.transition_id} (frames {t.start_frame}..{t.end_frame}) "
                f"overlaps with previous transition {prev_trans.transition_id} "
                f"(frames {prev_trans.start_frame}..{prev_trans.end_frame})"
            )
        prev_trans = t

    # 3. Mutual non-overlap between Tier 2 events and Tier 3 transitions
    for e in seq.sign_events:
        for t in seq.transitions:
            # Overlap condition: max(start_A, start_B) <= min(end_A, end_B)
            if max(e.start_frame, t.start_frame) <= min(e.end_frame, t.end_frame):
                raise OverlappingSegmentsError(
                    f"Sign event {e.sign_id} ({e.start_frame}..{e.end_frame}) overlaps with "
                    f"transition {t.transition_id} ({t.start_frame}..{t.end_frame})"
                )

    # 4. Tier 4 sequence alignment
    actual_sign_ids = tuple(e.sign_id for e in seq.sign_events)
    if seq.ordered_sign_ids != actual_sign_ids:
        raise AnnotationValidationError(
            f"Tier 4 ordered_sign_ids {seq.ordered_sign_ids} does not match "
            f"actual sign events {actual_sign_ids}"
        )

    actual_sign_labels = tuple(e.label for e in seq.sign_events)
    if seq.ordered_sign_labels != actual_sign_labels:
        raise AnnotationValidationError(
            f"Tier 4 ordered_sign_labels {seq.ordered_sign_labels} does not match "
            f"actual sign event labels {actual_sign_labels}"
        )

    if seq.lexical_target != UNVERIFIED_TARGET and not any(
        e.is_unassigned for e in seq.sign_events
    ):
        expected_target = "".join(seq.ordered_sign_labels)
        if expected_target != seq.lexical_target:
            raise AnnotationValidationError(
                f"Tier 4 lexical_target '{seq.lexical_target}' does not match concatenated "
                f"sign event labels '{expected_target}'"
            )

    # 5. Repeated-Sign Pulse Invariant: require pulse transition between identical signs
    for i in range(len(seq.sign_events) - 1):
        e1 = seq.sign_events[i]
        e2 = seq.sign_events[i + 1]
        if e1.label == e2.label and not e1.is_unassigned:
            # Find connecting transition
            connecting_trans = next(
                (
                    t
                    for t in seq.transitions
                    if t.preceding_sign_id == e1.sign_id and t.succeeding_sign_id == e2.sign_id
                ),
                None,
            )
            if connecting_trans is None:
                raise RepeatedSignPulseMissingError(
                    f"Adjacent repeated sign events {e1.sign_id} and {e2.sign_id} "
                    f"(label '{e1.label}') require an intervening transition connecting them"
                )
            if connecting_trans.transition_type != TransitionType.REPEATED_SIGN_PULSE:
                type_val = connecting_trans.transition_type.value
                raise RepeatedSignPulseMissingError(
                    f"Adjacent repeated sign events {e1.sign_id} and {e2.sign_id} "
                    f"(label '{e1.label}') must be connected by REPEATED_SIGN_PULSE, got {type_val}"
                )

    # 6. Complete Frame Accounting: verify every frame index is accounted for
    if frame_records is not None:
        if len(frame_records) != seq.total_frames:
            raise FrameAccountingError(
                f"Frame records count ({len(frame_records)}) != total_frames ({seq.total_frames})"
            )

        event_map: dict[int, Tier2SignEvent] = {}
        for e in seq.sign_events:
            for f in range(e.start_frame, e.end_frame + 1):
                event_map[f] = e

        trans_map: dict[int, Tier3Transition] = {}
        for t in seq.transitions:
            for f in range(t.start_frame, t.end_frame + 1):
                trans_map[f] = t

        for f_idx, rec in enumerate(frame_records):
            if rec.frame_index != f_idx:
                raise FrameAccountingError(
                    f"Frame record index mismatch: expected {f_idx}, got {rec.frame_index}"
                )

            # Check coverage
            if f_idx in event_map:
                ev = event_map[f_idx]
                if rec.active_tier2_sign_id != ev.sign_id:
                    raise FrameAccountingError(
                        f"Frame {f_idx} is in sign event {ev.sign_id}, but record has "
                        f"active_tier2_sign_id '{rec.active_tier2_sign_id}'"
                    )
            elif f_idx in trans_map:
                tr = trans_map[f_idx]
                if rec.active_tier3_trans_id != tr.transition_id:
                    raise FrameAccountingError(
                        f"Frame {f_idx} is in transition {tr.transition_id}, but record has "
                        f"active_tier3_trans_id '{rec.active_tier3_trans_id}'"
                    )
            else:
                # Frame is outside signs and transitions: must have explicit accounted state
                accounted_labels = {s.value for s in FrameAccountedState}
                if (
                    rec.frame_class_label not in accounted_labels
                    and rec.frame_qc_state not in accounted_labels
                ):
                    raise FrameAccountingError(
                        f"Frame {f_idx} unexplained gap: "
                        f"unclassified state '{rec.frame_class_label}' / '{rec.frame_qc_state}'"
                    )


def validate_semantic_ground_truth(
    seq: Tier4SequenceAnnotation,
    allow_unassigned: bool = True,
) -> SemanticValidationResult:
    """Validate semantic ground truth completeness and fidelity for a sequence.

    Checks sign event labels against the approved static ASL fingerspelling
    alphabet (K=24 letters) and validates the Tier 4 lexical target.

    If allow_unassigned is False, raises SemanticGroundTruthError or
    UnverifiedLexicalTargetError if any placeholders remain.
    """
    issues: list[str] = []
    verified_count = 0
    unassigned_count = 0

    if not seq.sign_events:
        issues.append("Sequence contains no sign events")

    for e in seq.sign_events:
        if e.is_unassigned:
            unassigned_count += 1
            if not allow_unassigned:
                raise SemanticGroundTruthError(
                    f"Sign event '{e.sign_id}' retains '{UNASSIGNED_LABEL}'. "
                    "Verified semantic ground truth requires all events to have confirmed labels."
                )
        elif e.label in VALID_ASL_ALPHABET:
            verified_count += 1
        else:
            err_msg = (
                f"Sign event '{e.sign_id}' has invalid label '{e.label}'. "
                f"Must be in VALID_ASL_ALPHABET ({len(VALID_ASL_ALPHABET)} static letters) "
                f"or '{UNASSIGNED_LABEL}'."
            )
            issues.append(err_msg)
            if not allow_unassigned:
                raise SemanticGroundTruthError(err_msg)

    target_verified = not seq.has_unverified_target
    if not target_verified and not allow_unassigned:
        raise UnverifiedLexicalTargetError(
            f"Sequence '{seq.sequence_id}' retains lexical target '{UNVERIFIED_TARGET}'. "
            "Verified semantic ground truth requires a confirmed lexical target."
        )

    # Check alignment between target and labels if both are verified
    if (
        target_verified
        and unassigned_count == 0
        and verified_count == len(seq.sign_events)
        and verified_count > 0
    ):
        expected_target = "".join(seq.ordered_sign_labels)
        if expected_target != seq.lexical_target:
            issues.append(
                f"Lexical target '{seq.lexical_target}' does not match "
                f"concatenated sign event labels '{expected_target}'"
            )

    is_verified = (
        len(issues) == 0
        and unassigned_count == 0
        and verified_count == len(seq.sign_events)
        and verified_count > 0
        and target_verified
    )

    state = seq.semantic_state

    return SemanticValidationResult(
        is_verified_ground_truth=is_verified,
        semantic_state=state,
        total_events=len(seq.sign_events),
        verified_events_count=verified_count,
        unassigned_events_count=unassigned_count,
        lexical_target=seq.lexical_target,
        lexical_target_verified=target_verified,
        issues=tuple(issues),
    )
