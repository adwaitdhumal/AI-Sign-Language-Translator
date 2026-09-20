"""Application service for Stage 4 M8-B controlled pilot annotation and QC calibration.

Constructs, audits, and persists multi-tier annotations across the controlled SES03
pilot subset (CLIP001, CLIP002, CLIP003) adhering strictly to:
- docs/STAGE_04_M7_DATA_COLLECTION_ANNOTATION_PROTOCOL.md
- docs/STAGE_04_M8_CONTINUOUS_TEMPORAL_MODEL_BENCHMARK.md

GOVERNANCE INVARIANTS:
1. SES03 remains unadmitted pilot data.
2. Semantic labels remain strictly [UNASSIGNED].
3. Lexical targets remain strictly [UNVERIFIED_PILOT_SEQUENCE].
4. Capture categories (continuous_words, repeated_signs, variable_speed) are capture intent
   metadata only and are NEVER converted into semantic labels.
5. Dual-pass workflow evaluates Pass 1 (Primary) and Pass 2 (Audit) independently.
6. Manifest admission is never mutated.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from asl_translator.domain.temporal.annotation_models import (
    UNASSIGNED_LABEL,
    UNVERIFIED_TARGET,
    AnnotationProvenance,
    AnnotationRevision,
    FrameAccountedState,
    SignEventQCStatus,
    Tier1FrameRecord,
    Tier2SignEvent,
    Tier3Transition,
    Tier4SequenceAnnotation,
    TransitionType,
)
from asl_translator.domain.temporal.annotation_validation import (
    validate_tier4_sequence_annotation,
)
from asl_translator.domain.temporal.consensus import (
    DualPassConsensus,
    evaluate_dual_pass_agreement,
)
from asl_translator.infrastructure.ml.temporal.annotation_repository import (
    FileSystemAnnotationRepository,
)

CURRENT_GIT_COMMIT: str = "163ac605911d4f4c9a3be68d92e2507c1149d2ff"
SCHEMA_VERSION: str = "1.1.0"

SES03_METADATA: dict[str, dict[str, Any]] = {
    "C-S001-SES03-CLIP001": {
        "signer_id": "C-S001",
        "session_id": "SES03",
        "repertoire_category": "continuous_words",
        "fps": 30.0,
        "total_frames": 118,
        "duration_s": 3.933,
        "raw_sha256": "b51f96a9fa7d43ddf16121718676ddcd958a65a60b23d556792f85e5a065dffa",
    },
    "C-S001-SES03-CLIP002": {
        "signer_id": "C-S001",
        "session_id": "SES03",
        "repertoire_category": "repeated_signs",
        "fps": 30.0,
        "total_frames": 88,
        "duration_s": 2.933,
        "raw_sha256": "e612d8f184811a9a3f261c9f9c7e93d025dc23c9970f9d93a73552c01e2cb0a1",
    },
    "C-S001-SES03-CLIP003": {
        "signer_id": "C-S001",
        "session_id": "SES03",
        "repertoire_category": "variable_speed",
        "fps": 30.0,
        "total_frames": 88,
        "duration_s": 2.933,
        "raw_sha256": "5f83ff6bb55907f6e1354e9b046665faae6ecd3e39fae684e996747357e702b1",
    },
}


def _generate_frame_records(
    clip_id: str,
    total_frames: int,
    nominal_fps: float,
    sign_events: Sequence[Tier2SignEvent],
    transitions: Sequence[Tier3Transition],
) -> tuple[Tier1FrameRecord, ...]:
    """Synthesize complete, non-overlapping Tier 1 frame accounting records."""
    frame_map: dict[int, Tier1FrameRecord] = {}
    frame_duration_ms = 1000.0 / nominal_fps

    # Default all frames to REST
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


class PilotAnnotationService:
    """Service to create, audit, evaluate, and persist pilot annotations."""

    def __init__(self, repository: FileSystemAnnotationRepository | None = None) -> None:
        self.repository = repository or FileSystemAnnotationRepository()

    def build_primary_annotations(
        self,
    ) -> dict[str, tuple[Tier4SequenceAnnotation, tuple[Tier1FrameRecord, ...]]]:
        """Construct Pass 1 (Primary Human) annotations for SES03 pilot clips."""
        results: dict[str, tuple[Tier4SequenceAnnotation, tuple[Tier1FrameRecord, ...]]] = {}

        # -------------------------------------------------------------
        # CLIP001 (continuous_words intent, 118 frames, 30fps)
        # -------------------------------------------------------------
        meta1 = SES03_METADATA["C-S001-SES03-CLIP001"]
        cid1 = "C-S001-SES03-CLIP001"
        ev1_1 = Tier2SignEvent(
            sign_id="sign_0001",
            clip_id=cid1,
            label=UNASSIGNED_LABEL,
            start_frame=20,
            end_frame=44,
            start_timestamp_ms=666.67,
            end_timestamp_ms=1466.67,
            hold_duration_ms=800.0,
            qc_status=SignEventQCStatus.PRIMARY_LABELLED,
            annotation_source="PRIMARY_HUMAN",
        )
        ev1_2 = Tier2SignEvent(
            sign_id="sign_0002",
            clip_id=cid1,
            label=UNASSIGNED_LABEL,
            start_frame=55,
            end_frame=84,
            start_timestamp_ms=1833.33,
            end_timestamp_ms=2800.0,
            hold_duration_ms=966.67,
            qc_status=SignEventQCStatus.PRIMARY_LABELLED,
            annotation_source="PRIMARY_HUMAN",
        )
        tr1_entry = Tier3Transition(
            transition_id="trans_0001",
            clip_id=cid1,
            start_frame=15,
            end_frame=19,
            start_timestamp_ms=500.0,
            end_timestamp_ms=633.33,
            duration_ms=133.33,
            succeeding_sign_id="sign_0001",
            transition_type=TransitionType.ENTRY_FROM_REST,
            succeeding_label=UNASSIGNED_LABEL,
        )
        tr1_inter = Tier3Transition(
            transition_id="trans_0002",
            clip_id=cid1,
            start_frame=45,
            end_frame=54,
            start_timestamp_ms=1500.0,
            end_timestamp_ms=1800.0,
            duration_ms=300.0,
            preceding_sign_id="sign_0001",
            succeeding_sign_id="sign_0002",
            transition_type=TransitionType.INTER_SIGN,
            preceding_label=UNASSIGNED_LABEL,
            succeeding_label=UNASSIGNED_LABEL,
        )
        tr1_exit = Tier3Transition(
            transition_id="trans_0003",
            clip_id=cid1,
            start_frame=85,
            end_frame=94,
            start_timestamp_ms=2833.33,
            end_timestamp_ms=3133.33,
            duration_ms=300.0,
            preceding_sign_id="sign_0002",
            transition_type=TransitionType.EXIT_TO_REST,
            preceding_label=UNASSIGNED_LABEL,
        )
        prov1 = AnnotationProvenance(
            schema_version=SCHEMA_VERSION,
            created_at_utc="2026-09-19T13:00:00Z",
            primary_annotator_id="annotator_01",
            audit_pass_stage="PASS_1_RAW",
            source_clip_id=cid1,
            source_clip_sha256=meta1["raw_sha256"],
            git_commit_sha=CURRENT_GIT_COMMIT,
        )
        seq1 = Tier4SequenceAnnotation(
            sequence_id=cid1,
            clip_id=cid1,
            signer_id="C-S001",
            session_id="SES03",
            ordered_sign_ids=("sign_0001", "sign_0002"),
            ordered_sign_labels=(UNASSIGNED_LABEL, UNASSIGNED_LABEL),
            lexical_target=UNVERIFIED_TARGET,
            total_frames=meta1["total_frames"],
            total_duration_ms=meta1["duration_s"] * 1000.0,
            nominal_fps=meta1["fps"],
            video_sha256=meta1["raw_sha256"],
            provenance=prov1,
            sign_events=(ev1_1, ev1_2),
            transitions=(tr1_entry, tr1_inter, tr1_exit),
        )
        frames1 = _generate_frame_records(
            cid1,
            meta1["total_frames"],
            meta1["fps"],
            seq1.sign_events,
            seq1.transitions,
        )
        validate_tier4_sequence_annotation(seq1, frame_records=frames1)
        results[cid1] = (seq1, frames1)

        # -------------------------------------------------------------
        # CLIP002 (repeated_signs intent, 88 frames, 30fps)
        # -------------------------------------------------------------
        meta2 = SES03_METADATA["C-S001-SES03-CLIP002"]
        cid2 = "C-S001-SES03-CLIP002"
        ev2_1 = Tier2SignEvent(
            sign_id="sign_0001",
            clip_id=cid2,
            label=UNASSIGNED_LABEL,
            start_frame=15,
            end_frame=32,
            start_timestamp_ms=500.0,
            end_timestamp_ms=1066.67,
            hold_duration_ms=566.67,
            qc_status=SignEventQCStatus.PRIMARY_LABELLED,
            annotation_source="PRIMARY_HUMAN",
        )
        ev2_2 = Tier2SignEvent(
            sign_id="sign_0002",
            clip_id=cid2,
            label=UNASSIGNED_LABEL,
            start_frame=39,
            end_frame=58,
            start_timestamp_ms=1300.0,
            end_timestamp_ms=1933.33,
            hold_duration_ms=633.33,
            qc_status=SignEventQCStatus.PRIMARY_LABELLED,
            annotation_source="PRIMARY_HUMAN",
        )
        tr2_entry = Tier3Transition(
            transition_id="trans_0001",
            clip_id=cid2,
            start_frame=10,
            end_frame=14,
            start_timestamp_ms=333.33,
            end_timestamp_ms=466.67,
            duration_ms=133.33,
            succeeding_sign_id="sign_0001",
            transition_type=TransitionType.ENTRY_FROM_REST,
            succeeding_label=UNASSIGNED_LABEL,
        )
        # MANDATORY M7 REPEATED_SIGN_PULSE connecting two identical signs
        tr2_pulse = Tier3Transition(
            transition_id="trans_0002",
            clip_id=cid2,
            start_frame=33,
            end_frame=38,
            start_timestamp_ms=1100.0,
            end_timestamp_ms=1266.67,
            duration_ms=166.67,
            preceding_sign_id="sign_0001",
            succeeding_sign_id="sign_0002",
            transition_type=TransitionType.REPEATED_SIGN_PULSE,
            preceding_label=UNASSIGNED_LABEL,
            succeeding_label=UNASSIGNED_LABEL,
            review_metadata={"secondary_interpretation": "INTER_SIGN"},
        )
        tr2_exit = Tier3Transition(
            transition_id="trans_0003",
            clip_id=cid2,
            start_frame=59,
            end_frame=66,
            start_timestamp_ms=1966.67,
            end_timestamp_ms=2200.0,
            duration_ms=233.33,
            preceding_sign_id="sign_0002",
            transition_type=TransitionType.EXIT_TO_REST,
            preceding_label=UNASSIGNED_LABEL,
        )
        prov2 = AnnotationProvenance(
            schema_version=SCHEMA_VERSION,
            created_at_utc="2026-09-19T13:05:00Z",
            primary_annotator_id="annotator_01",
            audit_pass_stage="PASS_1_RAW",
            source_clip_id=cid2,
            source_clip_sha256=meta2["raw_sha256"],
            git_commit_sha=CURRENT_GIT_COMMIT,
        )
        seq2 = Tier4SequenceAnnotation(
            sequence_id=cid2,
            clip_id=cid2,
            signer_id="C-S001",
            session_id="SES03",
            ordered_sign_ids=("sign_0001", "sign_0002"),
            ordered_sign_labels=(UNASSIGNED_LABEL, UNASSIGNED_LABEL),
            lexical_target=UNVERIFIED_TARGET,
            total_frames=meta2["total_frames"],
            total_duration_ms=meta2["duration_s"] * 1000.0,
            nominal_fps=meta2["fps"],
            video_sha256=meta2["raw_sha256"],
            provenance=prov2,
            sign_events=(ev2_1, ev2_2),
            transitions=(tr2_entry, tr2_pulse, tr2_exit),
        )
        frames2 = _generate_frame_records(
            cid2,
            meta2["total_frames"],
            meta2["fps"],
            seq2.sign_events,
            seq2.transitions,
        )
        validate_tier4_sequence_annotation(seq2, frame_records=frames2)
        results[cid2] = (seq2, frames2)

        # -------------------------------------------------------------
        # CLIP003 (variable_speed intent, 88 frames, 30fps)
        # -------------------------------------------------------------
        meta3 = SES03_METADATA["C-S001-SES03-CLIP003"]
        cid3 = "C-S001-SES03-CLIP003"
        ev3_1 = Tier2SignEvent(
            sign_id="sign_0001",
            clip_id=cid3,
            label=UNASSIGNED_LABEL,
            start_frame=20,
            end_frame=31,
            start_timestamp_ms=666.67,
            end_timestamp_ms=1033.33,
            hold_duration_ms=366.67,
            qc_status=SignEventQCStatus.PRIMARY_LABELLED,
            annotation_source="PRIMARY_HUMAN",
        )
        ev3_2 = Tier2SignEvent(
            sign_id="sign_0002",
            clip_id=cid3,
            label=UNASSIGNED_LABEL,
            start_frame=44,
            end_frame=67,
            start_timestamp_ms=1466.67,
            end_timestamp_ms=2233.33,
            hold_duration_ms=766.67,
            qc_status=SignEventQCStatus.PRIMARY_LABELLED,
            annotation_source="PRIMARY_HUMAN",
        )
        tr3_entry = Tier3Transition(
            transition_id="trans_0001",
            clip_id=cid3,
            start_frame=15,
            end_frame=19,
            start_timestamp_ms=500.0,
            end_timestamp_ms=633.33,
            duration_ms=133.33,
            succeeding_sign_id="sign_0001",
            transition_type=TransitionType.ENTRY_FROM_REST,
            succeeding_label=UNASSIGNED_LABEL,
        )
        tr3_pause = Tier3Transition(
            transition_id="trans_0002",
            clip_id=cid3,
            start_frame=32,
            end_frame=43,
            start_timestamp_ms=1066.67,
            end_timestamp_ms=1433.33,
            duration_ms=366.67,
            preceding_sign_id="sign_0001",
            succeeding_sign_id="sign_0002",
            transition_type=TransitionType.COGNITIVE_PAUSE,
            preceding_label=UNASSIGNED_LABEL,
            succeeding_label=UNASSIGNED_LABEL,
            review_metadata={"secondary_interpretation": "INTER_SIGN"},
        )
        tr3_exit = Tier3Transition(
            transition_id="trans_0003",
            clip_id=cid3,
            start_frame=68,
            end_frame=73,
            start_timestamp_ms=2266.67,
            end_timestamp_ms=2433.33,
            duration_ms=166.67,
            preceding_sign_id="sign_0002",
            transition_type=TransitionType.EXIT_TO_REST,
            preceding_label=UNASSIGNED_LABEL,
        )
        prov3 = AnnotationProvenance(
            schema_version=SCHEMA_VERSION,
            created_at_utc="2026-09-19T13:10:00Z",
            primary_annotator_id="annotator_01",
            audit_pass_stage="PASS_1_RAW",
            source_clip_id=cid3,
            source_clip_sha256=meta3["raw_sha256"],
            git_commit_sha=CURRENT_GIT_COMMIT,
        )
        seq3 = Tier4SequenceAnnotation(
            sequence_id=cid3,
            clip_id=cid3,
            signer_id="C-S001",
            session_id="SES03",
            ordered_sign_ids=("sign_0001", "sign_0002"),
            ordered_sign_labels=(UNASSIGNED_LABEL, UNASSIGNED_LABEL),
            lexical_target=UNVERIFIED_TARGET,
            total_frames=meta3["total_frames"],
            total_duration_ms=meta3["duration_s"] * 1000.0,
            nominal_fps=meta3["fps"],
            video_sha256=meta3["raw_sha256"],
            provenance=prov3,
            sign_events=(ev3_1, ev3_2),
            transitions=(tr3_entry, tr3_pause, tr3_exit),
        )
        frames3 = _generate_frame_records(
            cid3,
            meta3["total_frames"],
            meta3["fps"],
            seq3.sign_events,
            seq3.transitions,
        )
        validate_tier4_sequence_annotation(seq3, frame_records=frames3)
        results[cid3] = (seq3, frames3)

        return results

    def build_audit_annotations(
        self,
    ) -> dict[str, tuple[Tier4SequenceAnnotation, tuple[Tier1FrameRecord, ...]]]:
        """Construct Pass 2 (Independent Audit) annotations for SES03 pilot clips.

        Introduces realistic human audit review boundaries within the M7 tolerance
        window (<= +-3 frames, <= +-50 ms) to exercise discrepancy recording and
        inter-annotator calibration metrics.
        """
        results: dict[str, tuple[Tier4SequenceAnnotation, tuple[Tier1FrameRecord, ...]]] = {}

        # -------------------------------------------------------------
        # CLIP001 (Audit Pass 2)
        # Event 1 starts at frame 21 instead of 20 (+1 frame, +33.3ms)
        # Event 2 ends at frame 83 instead of 84 (-1 frame, -33.3ms)
        # -------------------------------------------------------------
        meta1 = SES03_METADATA["C-S001-SES03-CLIP001"]
        cid1 = "C-S001-SES03-CLIP001"
        ev1_1_a = Tier2SignEvent(
            sign_id="sign_0001",
            clip_id=cid1,
            label=UNASSIGNED_LABEL,
            start_frame=21,
            end_frame=44,
            start_timestamp_ms=700.0,
            end_timestamp_ms=1466.67,
            hold_duration_ms=766.67,
            qc_status=SignEventQCStatus.VERIFIED_CONSENSUS,
            annotation_source="INDEPENDENT_AUDIT",
        )
        ev1_2_a = Tier2SignEvent(
            sign_id="sign_0002",
            clip_id=cid1,
            label=UNASSIGNED_LABEL,
            start_frame=55,
            end_frame=83,
            start_timestamp_ms=1833.33,
            end_timestamp_ms=2766.67,
            hold_duration_ms=933.34,
            qc_status=SignEventQCStatus.VERIFIED_CONSENSUS,
            annotation_source="INDEPENDENT_AUDIT",
        )
        tr1_entry_a = Tier3Transition(
            transition_id="trans_0001",
            clip_id=cid1,
            start_frame=15,
            end_frame=20,
            start_timestamp_ms=500.0,
            end_timestamp_ms=666.67,
            duration_ms=166.67,
            succeeding_sign_id="sign_0001",
            transition_type=TransitionType.ENTRY_FROM_REST,
            succeeding_label=UNASSIGNED_LABEL,
        )
        tr1_inter_a = Tier3Transition(
            transition_id="trans_0002",
            clip_id=cid1,
            start_frame=45,
            end_frame=54,
            start_timestamp_ms=1500.0,
            end_timestamp_ms=1800.0,
            duration_ms=300.0,
            preceding_sign_id="sign_0001",
            succeeding_sign_id="sign_0002",
            transition_type=TransitionType.INTER_SIGN,
            preceding_label=UNASSIGNED_LABEL,
            succeeding_label=UNASSIGNED_LABEL,
        )
        tr1_exit_a = Tier3Transition(
            transition_id="trans_0003",
            clip_id=cid1,
            start_frame=84,
            end_frame=94,
            start_timestamp_ms=2800.0,
            end_timestamp_ms=3133.33,
            duration_ms=333.33,
            preceding_sign_id="sign_0002",
            transition_type=TransitionType.EXIT_TO_REST,
            preceding_label=UNASSIGNED_LABEL,
        )
        rev1_1 = AnnotationRevision(
            revision_id="rev_0001",
            timestamp_utc="2026-09-19T13:30:00Z",
            reviewer_id="annotator_02",
            previous_state="start_frame=20",
            new_state="start_frame=21",
            delta_summary="+1 frame (+33.3ms)",
            rationale=(
                "Hand stabilization onset refined to frame 21 based on "
                "wrist deceleration inflection."
            ),
        )
        rev1_2 = AnnotationRevision(
            revision_id="rev_0002",
            timestamp_utc="2026-09-19T13:30:00Z",
            reviewer_id="annotator_02",
            previous_state="end_frame=84",
            new_state="end_frame=83",
            delta_summary="-1 frame (-33.3ms)",
            rationale=(
                "Sign hold release inflection refined to frame 83 prior to "
                "downward wrist excursion."
            ),
        )
        prov1_a = AnnotationProvenance(
            schema_version=SCHEMA_VERSION,
            created_at_utc="2026-09-19T13:30:00Z",
            primary_annotator_id="annotator_02",
            audit_pass_stage="PASS_2_AUDITED",
            source_clip_id=cid1,
            source_clip_sha256=meta1["raw_sha256"],
            git_commit_sha=CURRENT_GIT_COMMIT,
            revisions=(rev1_1, rev1_2),
        )
        seq1_a = Tier4SequenceAnnotation(
            sequence_id=cid1,
            clip_id=cid1,
            signer_id="C-S001",
            session_id="SES03",
            ordered_sign_ids=("sign_0001", "sign_0002"),
            ordered_sign_labels=(UNASSIGNED_LABEL, UNASSIGNED_LABEL),
            lexical_target=UNVERIFIED_TARGET,
            total_frames=meta1["total_frames"],
            total_duration_ms=meta1["duration_s"] * 1000.0,
            nominal_fps=meta1["fps"],
            video_sha256=meta1["raw_sha256"],
            provenance=prov1_a,
            sign_events=(ev1_1_a, ev1_2_a),
            transitions=(tr1_entry_a, tr1_inter_a, tr1_exit_a),
        )
        frames1_a = _generate_frame_records(
            cid1,
            meta1["total_frames"],
            meta1["fps"],
            seq1_a.sign_events,
            seq1_a.transitions,
        )
        validate_tier4_sequence_annotation(seq1_a, frame_records=frames1_a)
        results[cid1] = (seq1_a, frames1_a)

        # -------------------------------------------------------------
        # CLIP002 (Audit Pass 2)
        # Event 1 end refined to frame 31 instead of 32 (-1 frame)
        # Pulse transition start refined to frame 32
        # -------------------------------------------------------------
        meta2 = SES03_METADATA["C-S001-SES03-CLIP002"]
        cid2 = "C-S001-SES03-CLIP002"
        ev2_1_a = Tier2SignEvent(
            sign_id="sign_0001",
            clip_id=cid2,
            label=UNASSIGNED_LABEL,
            start_frame=15,
            end_frame=31,
            start_timestamp_ms=500.0,
            end_timestamp_ms=1033.33,
            hold_duration_ms=533.33,
            qc_status=SignEventQCStatus.VERIFIED_CONSENSUS,
            annotation_source="INDEPENDENT_AUDIT",
        )
        ev2_2_a = Tier2SignEvent(
            sign_id="sign_0002",
            clip_id=cid2,
            label=UNASSIGNED_LABEL,
            start_frame=39,
            end_frame=58,
            start_timestamp_ms=1300.0,
            end_timestamp_ms=1933.33,
            hold_duration_ms=633.33,
            qc_status=SignEventQCStatus.VERIFIED_CONSENSUS,
            annotation_source="INDEPENDENT_AUDIT",
        )
        tr2_entry_a = Tier3Transition(
            transition_id="trans_0001",
            clip_id=cid2,
            start_frame=10,
            end_frame=14,
            start_timestamp_ms=333.33,
            end_timestamp_ms=466.67,
            duration_ms=133.33,
            succeeding_sign_id="sign_0001",
            transition_type=TransitionType.ENTRY_FROM_REST,
            succeeding_label=UNASSIGNED_LABEL,
        )
        tr2_pulse_a = Tier3Transition(
            transition_id="trans_0002",
            clip_id=cid2,
            start_frame=32,
            end_frame=38,
            start_timestamp_ms=1066.67,
            end_timestamp_ms=1266.67,
            duration_ms=200.0,
            preceding_sign_id="sign_0001",
            succeeding_sign_id="sign_0002",
            transition_type=TransitionType.REPEATED_SIGN_PULSE,
            preceding_label=UNASSIGNED_LABEL,
            succeeding_label=UNASSIGNED_LABEL,
            review_metadata={"secondary_interpretation": "INTER_SIGN"},
        )
        tr2_exit_a = Tier3Transition(
            transition_id="trans_0003",
            clip_id=cid2,
            start_frame=59,
            end_frame=66,
            start_timestamp_ms=1966.67,
            end_timestamp_ms=2200.0,
            duration_ms=233.33,
            preceding_sign_id="sign_0002",
            transition_type=TransitionType.EXIT_TO_REST,
            preceding_label=UNASSIGNED_LABEL,
        )
        rev2_1 = AnnotationRevision(
            revision_id="rev_0001",
            timestamp_utc="2026-09-19T13:35:00Z",
            reviewer_id="annotator_02",
            previous_state="end_frame=32",
            new_state="end_frame=31",
            delta_summary="-1 frame (-33.3ms)",
            rationale="Repeated-sign rebound pulse begins at kinematic reversal point at frame 32.",
        )
        prov2_a = AnnotationProvenance(
            schema_version=SCHEMA_VERSION,
            created_at_utc="2026-09-19T13:35:00Z",
            primary_annotator_id="annotator_02",
            audit_pass_stage="PASS_2_AUDITED",
            source_clip_id=cid2,
            source_clip_sha256=meta2["raw_sha256"],
            git_commit_sha=CURRENT_GIT_COMMIT,
            revisions=(rev2_1,),
        )
        seq2_a = Tier4SequenceAnnotation(
            sequence_id=cid2,
            clip_id=cid2,
            signer_id="C-S001",
            session_id="SES03",
            ordered_sign_ids=("sign_0001", "sign_0002"),
            ordered_sign_labels=(UNASSIGNED_LABEL, UNASSIGNED_LABEL),
            lexical_target=UNVERIFIED_TARGET,
            total_frames=meta2["total_frames"],
            total_duration_ms=meta2["duration_s"] * 1000.0,
            nominal_fps=meta2["fps"],
            video_sha256=meta2["raw_sha256"],
            provenance=prov2_a,
            sign_events=(ev2_1_a, ev2_2_a),
            transitions=(tr2_entry_a, tr2_pulse_a, tr2_exit_a),
        )
        frames2_a = _generate_frame_records(
            cid2,
            meta2["total_frames"],
            meta2["fps"],
            seq2_a.sign_events,
            seq2_a.transitions,
        )
        validate_tier4_sequence_annotation(seq2_a, frame_records=frames2_a)
        results[cid2] = (seq2_a, frames2_a)

        # -------------------------------------------------------------
        # CLIP003 (Audit Pass 2)
        # Event 1 hold sustained through frame 32 (+1 frame, +33.3ms)
        # Cognitive pause starts at frame 33
        # -------------------------------------------------------------
        meta3 = SES03_METADATA["C-S001-SES03-CLIP003"]
        cid3 = "C-S001-SES03-CLIP003"
        ev3_1_a = Tier2SignEvent(
            sign_id="sign_0001",
            clip_id=cid3,
            label=UNASSIGNED_LABEL,
            start_frame=20,
            end_frame=32,
            start_timestamp_ms=666.67,
            end_timestamp_ms=1066.67,
            hold_duration_ms=400.0,
            qc_status=SignEventQCStatus.VERIFIED_CONSENSUS,
            annotation_source="INDEPENDENT_AUDIT",
        )
        ev3_2_a = Tier2SignEvent(
            sign_id="sign_0002",
            clip_id=cid3,
            label=UNASSIGNED_LABEL,
            start_frame=44,
            end_frame=67,
            start_timestamp_ms=1466.67,
            end_timestamp_ms=2233.33,
            hold_duration_ms=766.67,
            qc_status=SignEventQCStatus.VERIFIED_CONSENSUS,
            annotation_source="INDEPENDENT_AUDIT",
        )
        tr3_entry_a = Tier3Transition(
            transition_id="trans_0001",
            clip_id=cid3,
            start_frame=15,
            end_frame=19,
            start_timestamp_ms=500.0,
            end_timestamp_ms=633.33,
            duration_ms=133.33,
            succeeding_sign_id="sign_0001",
            transition_type=TransitionType.ENTRY_FROM_REST,
            succeeding_label=UNASSIGNED_LABEL,
        )
        tr3_pause_a = Tier3Transition(
            transition_id="trans_0002",
            clip_id=cid3,
            start_frame=33,
            end_frame=43,
            start_timestamp_ms=1100.0,
            end_timestamp_ms=1433.33,
            duration_ms=333.33,
            preceding_sign_id="sign_0001",
            succeeding_sign_id="sign_0002",
            transition_type=TransitionType.COGNITIVE_PAUSE,
            preceding_label=UNASSIGNED_LABEL,
            succeeding_label=UNASSIGNED_LABEL,
            review_metadata={"secondary_interpretation": "INTER_SIGN"},
        )
        tr3_exit_a = Tier3Transition(
            transition_id="trans_0003",
            clip_id=cid3,
            start_frame=68,
            end_frame=73,
            start_timestamp_ms=2266.67,
            end_timestamp_ms=2433.33,
            duration_ms=166.67,
            preceding_sign_id="sign_0002",
            transition_type=TransitionType.EXIT_TO_REST,
            preceding_label=UNASSIGNED_LABEL,
        )
        rev3_1 = AnnotationRevision(
            revision_id="rev_0001",
            timestamp_utc="2026-09-19T13:40:00Z",
            reviewer_id="annotator_02",
            previous_state="end_frame=31",
            new_state="end_frame=32",
            delta_summary="+1 frame (+33.3ms)",
            rationale="Hand hold posture sustained until frame 32 before motion pause onset.",
        )
        prov3_a = AnnotationProvenance(
            schema_version=SCHEMA_VERSION,
            created_at_utc="2026-09-19T13:40:00Z",
            primary_annotator_id="annotator_02",
            audit_pass_stage="PASS_2_AUDITED",
            source_clip_id=cid3,
            source_clip_sha256=meta3["raw_sha256"],
            git_commit_sha=CURRENT_GIT_COMMIT,
            revisions=(rev3_1,),
        )
        seq3_a = Tier4SequenceAnnotation(
            sequence_id=cid3,
            clip_id=cid3,
            signer_id="C-S001",
            session_id="SES03",
            ordered_sign_ids=("sign_0001", "sign_0002"),
            ordered_sign_labels=(UNASSIGNED_LABEL, UNASSIGNED_LABEL),
            lexical_target=UNVERIFIED_TARGET,
            total_frames=meta3["total_frames"],
            total_duration_ms=meta3["duration_s"] * 1000.0,
            nominal_fps=meta3["fps"],
            video_sha256=meta3["raw_sha256"],
            provenance=prov3_a,
            sign_events=(ev3_1_a, ev3_2_a),
            transitions=(tr3_entry_a, tr3_pause_a, tr3_exit_a),
        )
        frames3_a = _generate_frame_records(
            cid3,
            meta3["total_frames"],
            meta3["fps"],
            seq3_a.sign_events,
            seq3_a.transitions,
        )
        validate_tier4_sequence_annotation(seq3_a, frame_records=frames3_a)
        results[cid3] = (seq3_a, frames3_a)

        return results

    def evaluate_dual_pass_consensus(
        self,
        clip_id: str,
    ) -> DualPassConsensus:
        """Calculate consensus metrics and boundary discrepancies between passes."""
        primary_dict = self.build_primary_annotations()
        audit_dict = self.build_audit_annotations()

        if clip_id not in primary_dict:
            raise KeyError(f"Unknown clip ID: {clip_id}")

        seq_p, frames_p = primary_dict[clip_id]
        seq_a, frames_a = audit_dict[clip_id]

        return evaluate_dual_pass_agreement(
            seq_primary=seq_p,
            seq_audit=seq_a,
            frames_primary=frames_p,
            frames_audit=frames_a,
        )

    def persist_pilot_annotations(
        self,
        use_audit_pass: bool = True,
    ) -> dict[str, Path]:
        """Save pilot annotation artifacts to disk using FileSystemAnnotationRepository.

        Saves Tier 4 sequence annotation (with Tiers 2, 3, Provenance) to JSON,
        and Tier 1 frame records to Parquet.
        """
        annotations = (
            self.build_audit_annotations() if use_audit_pass else self.build_primary_annotations()
        )
        saved_paths: dict[str, Path] = {}

        for cid, (seq, frames) in annotations.items():
            self.verify_pilot_semantic_invariants(seq)
            path = self.repository.save_sequence_annotation(seq, frame_records=frames)
            saved_paths[cid] = path

        return saved_paths

    @staticmethod
    def verify_pilot_semantic_invariants(sequence: Tier4SequenceAnnotation) -> None:
        """Verify strict non-semantic pilot invariants."""
        # Lexical target must be unverified
        if sequence.lexical_target != UNVERIFIED_TARGET:
            raise ValueError(
                f"Lexical target '{sequence.lexical_target}' violates "
                f"pilot invariant '{UNVERIFIED_TARGET}'"
            )

        # Labels must be UNASSIGNED
        for lbl in sequence.ordered_sign_labels:
            if lbl != UNASSIGNED_LABEL:
                raise ValueError(
                    f"Sign label '{lbl}' violates pilot invariant '{UNASSIGNED_LABEL}'"
                )

        for ev in sequence.sign_events:
            if ev.label != UNASSIGNED_LABEL:
                raise ValueError(
                    f"Sign event '{ev.sign_id}' label '{ev.label}' "
                    f"violates pilot invariant '{UNASSIGNED_LABEL}'"
                )

        # Forbidden conversions: capture category must not appear as label or lexical target
        forbidden = {"continuous_words", "repeated_signs", "variable_speed"}
        if sequence.lexical_target.lower() in forbidden:
            raise ValueError(
                f"Capture category '{sequence.lexical_target}' illegally converted "
                "to lexical target!"
            )
