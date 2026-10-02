"""Application service for Stage 4 M8-F semantic annotation and dual-pass consensus.

Provides multi-tier semantic annotation workflows:
- Tier 1: complete frame-level accounting across canonical FrameAccountedState members
  (SIGN, TRANSITION, REST, NO_HAND, LOW_CONFIDENCE, DROPPED); GAP is strictly an internal
  structural/QC diagnostic condition, never a semantic label or frame state.
- Tier 2: discrete sign events with K=24 approved static ASL alphabet letters
- Tier 3: canonical kinematic transitions with single canonical types
- Tier 4: sequence alignment, lexical target verification, and provenance

Implements dual-pass review, consensus evaluation (tIoU, frame kappa, semantic agreement,
semantic kappa), arbitration tracking, and repository persistence.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, UTC
from pathlib import Path

from asl_translator.domain.temporal.annotation_models import (
    UNVERIFIED_TARGET,
    AnnotationProvenance,
    AnnotationRevision,
    FrameAccountedState,
    SemanticValidationResult,
    Tier1FrameRecord,
    Tier2SignEvent,
    Tier3Transition,
    Tier4SequenceAnnotation,
)
from asl_translator.domain.temporal.annotation_validation import (
    validate_semantic_ground_truth,
    validate_tier4_sequence_annotation,
)
from asl_translator.domain.temporal.consensus import (
    DualPassConsensus,
    evaluate_dual_pass_agreement,
)
from asl_translator.domain.temporal.errors import MissingPromptLinkageError
from asl_translator.domain.temporal.prompt_models import PromptTargetRecord
from asl_translator.infrastructure.ml.temporal.annotation_repository import (
    FileSystemAnnotationRepository,
)

CURRENT_GIT_COMMIT: str = "db2f721c55e3a9c405d065970cd80dafe82dfa90"
SCHEMA_VERSION: str = "1.2.0"


def generate_frame_records(
    clip_id: str,
    total_frames: int,
    nominal_fps: float,
    sign_events: Sequence[Tier2SignEvent],
    transitions: Sequence[Tier3Transition],
) -> tuple[Tier1FrameRecord, ...]:
    """Synthesize complete, non-overlapping Tier 1 frame accounting records."""
    frame_map: dict[int, Tier1FrameRecord] = {}
    frame_duration_ms = 1000.0 / nominal_fps

    # Initialize all frames as REST
    for f in range(total_frames):
        ts = f * frame_duration_ms
        frame_map[f] = Tier1FrameRecord(
            clip_id=clip_id,
            frame_index=f,
            timestamp_ms=ts,
            hand_detected=False,
            landmark_tracking_confidence=0.0,
            active_tier2_sign_id=None,
            active_tier3_trans_id=None,
            frame_class_label=FrameAccountedState.REST,
            is_transition=False,
            frame_qc_state="VALID",
        )

    # Apply Transitions
    for tr in transitions:
        for f in range(tr.start_frame, tr.end_frame + 1):
            if f in frame_map:
                ts = f * frame_duration_ms
                frame_map[f] = Tier1FrameRecord(
                    clip_id=clip_id,
                    frame_index=f,
                    timestamp_ms=ts,
                    hand_detected=True,
                    landmark_tracking_confidence=0.95,
                    active_tier2_sign_id=None,
                    active_tier3_trans_id=tr.transition_id,
                    frame_class_label=FrameAccountedState.TRANSITION,
                    is_transition=True,
                    frame_qc_state="VALID",
                )

    # Apply Sign Events
    for ev in sign_events:
        for f in range(ev.start_frame, ev.end_frame + 1):
            if f in frame_map:
                ts = f * frame_duration_ms
                frame_map[f] = Tier1FrameRecord(
                    clip_id=clip_id,
                    frame_index=f,
                    timestamp_ms=ts,
                    hand_detected=True,
                    landmark_tracking_confidence=0.96,
                    active_tier2_sign_id=ev.sign_id,
                    active_tier3_trans_id=None,
                    frame_class_label=FrameAccountedState.SIGN,
                    is_transition=False,
                    frame_qc_state="VALID",
                )

    return tuple(frame_map[f] for f in range(total_frames))


class SemanticAnnotationService:
    """Service to create, audit, evaluate, validate, and persist multi-tier semantic annotations."""

    def __init__(
        self,
        repository: FileSystemAnnotationRepository | None = None,
        git_commit_sha: str = CURRENT_GIT_COMMIT,
        schema_version: str = SCHEMA_VERSION,
    ) -> None:
        self.repository = repository or FileSystemAnnotationRepository()
        self.git_commit_sha = git_commit_sha
        self.schema_version = schema_version

    def create_primary_annotation(
        self,
        clip_id: str,
        signer_id: str,
        session_id: str,
        video_sha256: str,
        total_frames: int,
        nominal_fps: float,
        sign_events: Sequence[Tier2SignEvent],
        transitions: Sequence[Tier3Transition],
        lexical_target: str = UNVERIFIED_TARGET,
        primary_annotator_id: str = "primary_annotator",
        notes: str = "",
        created_at_utc: str | None = None,
    ) -> tuple[Tier4SequenceAnnotation, tuple[Tier1FrameRecord, ...]]:
        """Create a Pass 1 (Primary) multi-tier annotation and frame table."""
        now_utc = created_at_utc or datetime.now(UTC).isoformat()
        total_duration_ms = (total_frames / nominal_fps) * 1000.0

        provenance = AnnotationProvenance(
            schema_version=self.schema_version,
            created_at_utc=now_utc,
            primary_annotator_id=primary_annotator_id,
            audit_pass_stage="PRIMARY",
            source_clip_id=clip_id,
            source_clip_sha256=video_sha256,
            git_commit_sha=self.git_commit_sha,
            revisions=(),
        )

        ordered_ids = tuple(e.sign_id for e in sign_events)
        ordered_labels = tuple(e.label for e in sign_events)

        seq = Tier4SequenceAnnotation(
            sequence_id=clip_id,
            clip_id=clip_id,
            signer_id=signer_id,
            session_id=session_id,
            total_frames=total_frames,
            total_duration_ms=total_duration_ms,
            nominal_fps=nominal_fps,
            video_sha256=video_sha256,
            lexical_target=lexical_target,
            ordered_sign_ids=ordered_ids,
            ordered_sign_labels=ordered_labels,
            provenance=provenance,
            sign_events=tuple(sign_events),
            transitions=tuple(transitions),
        )

        frame_records = generate_frame_records(
            clip_id=clip_id,
            total_frames=total_frames,
            nominal_fps=nominal_fps,
            sign_events=sign_events,
            transitions=transitions,
        )

        validate_tier4_sequence_annotation(seq, frame_records)
        return seq, frame_records

    def create_target_labeled_annotation(
        self,
        prompt_record: PromptTargetRecord,
        total_frames: int,
        nominal_fps: float,
        sign_events: Sequence[Tier2SignEvent],
        transitions: Sequence[Tier3Transition],
        primary_annotator_id: str = "primary_annotator",
        notes: str = "",
        created_at_utc: str | None = None,
    ) -> tuple[Tier4SequenceAnnotation, tuple[Tier1FrameRecord, ...]]:
        """Create an authoritative semantic annotation bound directly to a Prompt/Target Ledger record.

        GOVERNANCE INVARIANT:
        The prompt record must be in state TARGET_VERIFIED.
        Unverified, assigned, performed, rejected, or conflicting prompt targets FAIL CLOSED.
        """
        if not prompt_record.is_verified:
            raise MissingPromptLinkageError(
                f"Cannot create semantic annotation from prompt '{prompt_record.prompt_id}' "
                f"in state '{prompt_record.verification_state.value}'. Must be TARGET_VERIFIED."
            )

        if not prompt_record.clip_id:
            raise MissingPromptLinkageError(
                f"Prompt '{prompt_record.prompt_id}' has no bound clip_id."
            )

        if not prompt_record.raw_video_sha256:
            raise MissingPromptLinkageError(
                f"Prompt '{prompt_record.prompt_id}' has no bound raw_video_sha256."
            )

        # Update sign event labels matching prompt target
        labeled_events: list[Tier2SignEvent] = []
        for ev in sign_events:
            if prompt_record.sign_event_id is None or ev.sign_id == prompt_record.sign_event_id:
                labeled_ev = Tier2SignEvent(
                    sign_id=ev.sign_id,
                    clip_id=prompt_record.clip_id,
                    label=prompt_record.target_class,
                    start_frame=ev.start_frame,
                    end_frame=ev.end_frame,
                    start_timestamp_ms=ev.start_timestamp_ms,
                    end_timestamp_ms=ev.end_timestamp_ms,
                    hold_duration_ms=ev.hold_duration_ms,
                    qc_status=ev.qc_status,
                    annotation_source=f"PROMPT_LEDGER:{prompt_record.prompt_id}",
                )
                labeled_events.append(labeled_ev)
            else:
                labeled_events.append(ev)

        lexical_target = prompt_record.lexical_target or UNVERIFIED_TARGET

        return self.create_primary_annotation(
            clip_id=prompt_record.clip_id,
            signer_id=prompt_record.signer_id,
            session_id=prompt_record.session_id,
            video_sha256=prompt_record.raw_video_sha256,
            total_frames=total_frames,
            nominal_fps=nominal_fps,
            sign_events=tuple(labeled_events),
            transitions=transitions,
            lexical_target=lexical_target,
            primary_annotator_id=primary_annotator_id,
            notes=notes or f"Derived from {prompt_record.prompt_id}",
            created_at_utc=created_at_utc,
        )

    def create_audit_annotation(
        self,
        primary_seq: Tier4SequenceAnnotation,
        audit_sign_events: Sequence[Tier2SignEvent],
        audit_transitions: Sequence[Tier3Transition],
        audit_annotator_id: str = "audit_annotator",
        audit_lexical_target: str | None = None,
        revisions: Sequence[AnnotationRevision] = (),
        notes: str = "",
        created_at_utc: str | None = None,
    ) -> tuple[Tier4SequenceAnnotation, tuple[Tier1FrameRecord, ...]]:
        """Create a Pass 2 (Audit) multi-tier annotation with recorded revision log."""
        now_utc = created_at_utc or datetime.now(UTC).isoformat()
        target = (
            audit_lexical_target if audit_lexical_target is not None else primary_seq.lexical_target
        )

        audit_prov = AnnotationProvenance(
            schema_version=self.schema_version,
            created_at_utc=now_utc,
            primary_annotator_id=audit_annotator_id,
            audit_pass_stage="AUDIT",
            source_clip_id=primary_seq.clip_id,
            source_clip_sha256=primary_seq.video_sha256,
            git_commit_sha=self.git_commit_sha,
            revisions=tuple(revisions),
        )

        ordered_ids = tuple(e.sign_id for e in audit_sign_events)
        ordered_labels = tuple(e.label for e in audit_sign_events)

        audit_seq = Tier4SequenceAnnotation(
            sequence_id=primary_seq.clip_id,
            clip_id=primary_seq.clip_id,
            signer_id=primary_seq.signer_id,
            session_id=primary_seq.session_id,
            total_frames=primary_seq.total_frames,
            total_duration_ms=primary_seq.total_duration_ms,
            nominal_fps=primary_seq.nominal_fps,
            video_sha256=primary_seq.video_sha256,
            lexical_target=target,
            ordered_sign_ids=ordered_ids,
            ordered_sign_labels=ordered_labels,
            provenance=audit_prov,
            sign_events=tuple(audit_sign_events),
            transitions=tuple(audit_transitions),
        )

        frame_records = generate_frame_records(
            clip_id=primary_seq.clip_id,
            total_frames=primary_seq.total_frames,
            nominal_fps=primary_seq.nominal_fps,
            sign_events=audit_sign_events,
            transitions=audit_transitions,
        )

        validate_tier4_sequence_annotation(audit_seq, frame_records)
        return audit_seq, frame_records

    def evaluate_consensus(
        self,
        seq_primary: Tier4SequenceAnnotation,
        seq_audit: Tier4SequenceAnnotation,
        frames_primary: Sequence[Tier1FrameRecord] | None = None,
        frames_audit: Sequence[Tier1FrameRecord] | None = None,
    ) -> DualPassConsensus:
        """Evaluate dual-pass inter-annotator consensus metrics across all 4 tiers."""
        return evaluate_dual_pass_agreement(
            seq_primary=seq_primary,
            seq_audit=seq_audit,
            frames_primary=frames_primary,
            frames_audit=frames_audit,
        )

    def arbitrate_consensus(
        self,
        primary_seq: Tier4SequenceAnnotation,
        audit_seq: Tier4SequenceAnnotation,
        arbitrated_sign_events: Sequence[Tier2SignEvent],
        arbitrated_transitions: Sequence[Tier3Transition],
        arbitrated_target: str,
        arbitrator_id: str = "senior_adjudicator",
        arbitration_rationale: str = "Formal arbitration of dual-pass consensus discrepancies",
    ) -> tuple[Tier4SequenceAnnotation, tuple[Tier1FrameRecord, ...]]:
        """Produce an arbitrated consensus sequence resolving dual-pass discrepancies."""
        now_utc = datetime.now(UTC).isoformat()
        revisions = list(audit_seq.provenance.revisions)
        revisions.append(
            AnnotationRevision(
                revision_id=f"rev_arb_{len(revisions) + 1}",
                timestamp_utc=now_utc,
                reviewer_id=arbitrator_id,
                previous_state="DUAL_PASS_DISCREPANCY",
                new_state="ARBITRATED_CONSENSUS",
                delta_summary="Consensus arbitration resolution across sign events and transitions",
                rationale=arbitration_rationale,
            )
        )

        prov = AnnotationProvenance(
            schema_version=self.schema_version,
            created_at_utc=now_utc,
            primary_annotator_id=arbitrator_id,
            audit_pass_stage="ARBITRATED",
            source_clip_id=primary_seq.clip_id,
            source_clip_sha256=primary_seq.video_sha256,
            git_commit_sha=self.git_commit_sha,
            revisions=tuple(revisions),
        )

        ordered_ids = tuple(e.sign_id for e in arbitrated_sign_events)
        ordered_labels = tuple(e.label for e in arbitrated_sign_events)

        arbitrated_seq = Tier4SequenceAnnotation(
            sequence_id=primary_seq.clip_id,
            clip_id=primary_seq.clip_id,
            signer_id=primary_seq.signer_id,
            session_id=primary_seq.session_id,
            total_frames=primary_seq.total_frames,
            total_duration_ms=primary_seq.total_duration_ms,
            nominal_fps=primary_seq.nominal_fps,
            video_sha256=primary_seq.video_sha256,
            lexical_target=arbitrated_target,
            ordered_sign_ids=ordered_ids,
            ordered_sign_labels=ordered_labels,
            provenance=prov,
            sign_events=tuple(arbitrated_sign_events),
            transitions=tuple(arbitrated_transitions),
        )

        frame_records = generate_frame_records(
            clip_id=primary_seq.clip_id,
            total_frames=primary_seq.total_frames,
            nominal_fps=primary_seq.nominal_fps,
            sign_events=arbitrated_sign_events,
            transitions=arbitrated_transitions,
        )

        validate_tier4_sequence_annotation(arbitrated_seq, frame_records)
        return arbitrated_seq, frame_records

    def validate_sequence(
        self,
        seq: Tier4SequenceAnnotation,
        frame_records: Sequence[Tier1FrameRecord] | None = None,
        allow_unassigned: bool = True,
    ) -> SemanticValidationResult:
        """Validate structural integrity and semantic ground truth status."""
        validate_tier4_sequence_annotation(seq, frame_records)
        return validate_semantic_ground_truth(seq, allow_unassigned=allow_unassigned)

    def persist_annotation(
        self,
        seq: Tier4SequenceAnnotation,
        frame_records: Sequence[Tier1FrameRecord] | None = None,
    ) -> Path:
        """Persist sequence annotation JSON and Tier 1 Parquet table to repository."""
        return self.repository.save_sequence_annotation(seq, frame_records)

    def load_annotation(
        self,
        clip_id: str,
    ) -> tuple[Tier4SequenceAnnotation, tuple[Tier1FrameRecord, ...]]:
        """Load sequence annotation and associated frame records from repository."""
        return self.repository.load_sequence_annotation(clip_id)
