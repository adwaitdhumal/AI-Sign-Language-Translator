"""Application service for Dataset C quality control and admission evaluation.

Coordinates:
1. Capture QC (resolution, fps, stream decodability, dropped frames)
2. Tracking QC (landmark tracking confidence over active frames)
3. Annotation Structural QC (boundary non-overlap, pulses, frame accounting)
4. Consensus QC (inter-annotator agreement metrics)
5. Admission Evaluation (returns structured evaluation without mutating manifest)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from asl_translator.domain.temporal.annotation_models import (
    Tier1FrameRecord,
    Tier4SequenceAnnotation,
)
from asl_translator.domain.temporal.annotation_validation import (
    validate_tier4_sequence_annotation,
)
from asl_translator.domain.temporal.errors import (
    AnnotationValidationError,
    FrameAccountingError,
    RepeatedSignPulseMissingError,
    TemporalValidationError,
)


@dataclass(frozen=True, slots=True)
class CaptureQCResult:
    """Evaluation of physical video container, timestamps, and camera stream."""

    passed: bool
    width: int
    height: int
    fps: float
    total_frames: int
    duration_s: float
    dropped_frame_rate: float
    decodable: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TrackingQCResult:
    """Evaluation of hand landmarker detection quality across active signing frames."""

    passed: bool
    active_frames_count: int
    high_confidence_frames_count: int
    high_confidence_ratio: float
    target_threshold: float = 0.95
    min_confidence_cutoff: float = 0.80
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AnnotationQCResult:
    """Evaluation of structural annotation consistency and M7 tier compliance."""

    passed: bool
    has_repeated_sign_pulse_compliance: bool
    has_complete_frame_accounting: bool
    has_lexical_alignment: bool
    lead_in_buffer_ms: float
    lead_out_buffer_ms: float
    rest_buffer_provisional_status: (
        str  # "SATISFIED" | "PROVISIONAL_UNDER_REVIEW" | "NOT_APPLICABLE"
    )
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ConsensusQCResult:
    """Evaluation of dual-pass inter-annotator agreement.

    GOVERNANCE NOTE:
    Thresholds (tIoU >= 0.80, Kappa >= 0.90) are PROVISIONAL_UNDER_REVIEW reference
    comparisons, NOT frozen production gates. Dual-pass metric calculation is reported
    for Senior Lead empirical calibration and review.
    """

    passed: bool
    tiou_score: float | None
    kappa_score: float | None
    tiou_threshold: float = 0.80
    kappa_threshold: float = 0.90
    tiou_threshold_status: str = "PROVISIONAL_UNDER_REVIEW"
    kappa_threshold_status: str = "PROVISIONAL_UNDER_REVIEW"
    provisional_status: str = "PROVISIONAL_UNDER_REVIEW"
    is_production_gate: bool = False
    tiou_reference_met: bool | None = None
    kappa_reference_met: bool | None = None
    reasons: tuple[str, ...] = ()
    provisional_notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ClipAdmissionEvaluation:
    """Structured admission proposal for Senior Lead review.

    GOVERNANCE NOTE:
    Evaluating admission does NOT alter candidate admission status in the manifest.
    Final admission requires explicit Senior Lead review and approval.
    """

    clip_id: str
    signer_id: str
    session_id: str
    current_status: str
    capture_qc: CaptureQCResult
    tracking_qc: TrackingQCResult | None
    annotation_qc: AnnotationQCResult | None
    consensus_qc: ConsensusQCResult | None
    all_criteria_met: bool
    recommendation: str  # "PILOT_QC_PASS" | "RECOMMEND_QUARANTINE" | "PENDING_PREREQUISITES"
    admission_proposal_status: str = "ADMISSION_PROPOSAL_PENDING_REVIEW"
    provisional_notes: tuple[str, ...] = ()
    manifest_mutation_authorized: bool = False


class DatasetCQCCoordinator:
    """Service coordinating end-to-end quality control and admission evaluation."""

    def evaluate_capture_qc(self, video_meta: dict[str, Any]) -> CaptureQCResult:
        """Evaluate raw capture video integrity against M7 Section 4 standards."""
        reasons: list[str] = []

        # Support both flat video_meta and manifest clip dict schemas
        resolution = video_meta.get("resolution")
        if isinstance(resolution, (list, tuple)) and len(resolution) >= 2:
            width = int(resolution[0])
            height = int(resolution[1])
        else:
            width = int(video_meta.get("width", 0))
            height = int(video_meta.get("height", 0))

        fps = float(video_meta.get("fps") or video_meta.get("capture_fps", 0.0))
        total_frames = int(video_meta.get("total_frames", 0))
        duration_s = float(video_meta.get("duration_s", 0.0))

        decodable_val = video_meta.get("decodable")
        if decodable_val is None:
            # Manifest entries with non-empty files and valid sha256 passed intake inspection
            decodable = bool(
                video_meta.get("file_size_bytes", 0) > 0 or video_meta.get("raw_sha256")
            )
        else:
            decodable = bool(decodable_val)

        dropped_frames = int(video_meta.get("dropped_frames", 0))

        if not decodable:
            reasons.append("Video container is corrupt or stream cannot be decoded")

        if width < 1280 or height < 720:
            reasons.append(f"Resolution {width}x{height} below minimum required 720p (1280x720)")

        if fps < 30.0:
            reasons.append(f"Frame rate {fps:.2f} fps below minimum required 30.0 fps")

        dropped_frame_rate = dropped_frames / total_frames if total_frames > 0 else 0.0
        if dropped_frame_rate > 0.01:
            reasons.append(f"Dropped frame rate {dropped_frame_rate:.2%} exceeds 1.0% limit")

        passed = len(reasons) == 0
        return CaptureQCResult(
            passed=passed,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_s=duration_s,
            dropped_frame_rate=dropped_frame_rate,
            decodable=decodable,
            reasons=tuple(reasons),
        )

    def evaluate_tracking_qc(
        self,
        confidences: Sequence[float],
        min_confidence: float = 0.80,
        target_ratio: float = 0.95,
    ) -> TrackingQCResult:
        """Evaluate landmark tracking quality against M7 Section 15.1 standards."""
        reasons: list[str] = []
        active_count = len(confidences)

        if active_count == 0:
            return TrackingQCResult(
                passed=False,
                active_frames_count=0,
                high_confidence_frames_count=0,
                high_confidence_ratio=0.0,
                target_threshold=target_ratio,
                min_confidence_cutoff=min_confidence,
                reasons=("No active signing frames provided for tracking QC evaluation",),
            )

        high_conf_count = sum(1 for c in confidences if c >= min_confidence)
        ratio = high_conf_count / active_count

        if ratio < target_ratio:
            reasons.append(
                f"High confidence tracking ratio {ratio:.1%} below target {target_ratio:.1%} "
                f"({high_conf_count}/{active_count} frames >= {min_confidence})"
            )

        passed = len(reasons) == 0
        return TrackingQCResult(
            passed=passed,
            active_frames_count=active_count,
            high_confidence_frames_count=high_conf_count,
            high_confidence_ratio=ratio,
            target_threshold=target_ratio,
            min_confidence_cutoff=min_confidence,
            reasons=tuple(reasons),
        )

    def evaluate_annotation_qc(
        self,
        sequence: Tier4SequenceAnnotation,
        frame_records: Sequence[Tier1FrameRecord] | None = None,
    ) -> AnnotationQCResult:
        """Evaluate structural validity and M7 compliance of annotation artifacts."""
        reasons: list[str] = []
        pulse_compliant = True
        accounting_compliant = True
        lexical_compliant = True

        try:
            validate_tier4_sequence_annotation(sequence, frame_records=frame_records)
        except RepeatedSignPulseMissingError as err:
            pulse_compliant = False
            reasons.append(f"Repeated sign pulse violation: {err}")
        except FrameAccountingError as err:
            accounting_compliant = False
            reasons.append(f"Frame accounting violation: {err}")
        except (AnnotationValidationError, TemporalValidationError) as err:
            lexical_compliant = False
            reasons.append(f"Structural annotation error: {err}")

        # Measure rest buffers if available
        lead_in_ms = 0.0
        lead_out_ms = 0.0
        if sequence.sign_events:
            first_event = sequence.sign_events[0]
            last_event = sequence.sign_events[-1]
            lead_in_ms = first_event.start_timestamp_ms
            lead_out_ms = sequence.total_duration_ms - last_event.end_timestamp_ms

        # Note: M7 Section 8.2 proposes 1.0s rest buffer, classified as PROVISIONAL_UNDER_REVIEW
        provisional_status = (
            "SATISFIED"
            if (lead_in_ms >= 1000.0 and lead_out_ms >= 1000.0)
            else "PROVISIONAL_UNDER_REVIEW"
        )

        passed = len(reasons) == 0
        return AnnotationQCResult(
            passed=passed,
            has_repeated_sign_pulse_compliance=pulse_compliant,
            has_complete_frame_accounting=accounting_compliant,
            has_lexical_alignment=lexical_compliant,
            lead_in_buffer_ms=lead_in_ms,
            lead_out_buffer_ms=lead_out_ms,
            rest_buffer_provisional_status=provisional_status,
            reasons=tuple(reasons),
        )

    def evaluate_consensus_qc(
        self,
        tiou_score: float | None = None,
        kappa_score: float | None = None,
        tiou_threshold: float = 0.80,
        kappa_threshold: float = 0.90,
    ) -> ConsensusQCResult:
        """Evaluate dual-pass annotator consensus against M7 Section 11.4 targets.

        GOVERNANCE NOTE:
        Thresholds (tIoU >= 0.80, Kappa >= 0.90) are PROVISIONAL_UNDER_REVIEW reference
        comparisons, NOT frozen production gates. Dual-pass metric calculation is reported
        for Senior Lead empirical calibration and review.
        """
        reasons: list[str] = []
        provisional_notes: list[str] = []

        tiou_ref_met: bool | None = None
        if tiou_score is None:
            reasons.append("Temporal IoU (tIoU) score not provided (dual-pass audit pending)")
        else:
            tiou_ref_met = tiou_score >= tiou_threshold
            status_desc = "meets" if tiou_ref_met else "below"
            provisional_notes.append(
                f"tIoU {tiou_score:.3f} {status_desc} provisional reference threshold "
                f"{tiou_threshold:.2f} (PROVISIONAL_UNDER_REVIEW: not a frozen production gate)"
            )

        kappa_ref_met: bool | None = None
        if kappa_score is None:
            reasons.append("Cohen's Kappa score not provided (dual-pass audit pending)")
        else:
            kappa_ref_met = kappa_score >= kappa_threshold
            status_desc = "meets" if kappa_ref_met else "below"
            provisional_notes.append(
                f"Cohen's Kappa {kappa_score:.3f} {status_desc} provisional reference threshold "
                f"{kappa_threshold:.2f} (PROVISIONAL_UNDER_REVIEW: not a frozen production gate)"
            )

        passed = len(reasons) == 0
        return ConsensusQCResult(
            passed=passed,
            tiou_score=tiou_score,
            kappa_score=kappa_score,
            tiou_threshold=tiou_threshold,
            kappa_threshold=kappa_threshold,
            tiou_threshold_status="PROVISIONAL_UNDER_REVIEW",
            kappa_threshold_status="PROVISIONAL_UNDER_REVIEW",
            provisional_status="PROVISIONAL_UNDER_REVIEW",
            is_production_gate=False,
            tiou_reference_met=tiou_ref_met,
            kappa_reference_met=kappa_ref_met,
            reasons=tuple(reasons),
            provisional_notes=tuple(provisional_notes),
        )

    def evaluate_clip_admission(
        self,
        clip_metadata: dict[str, Any],
        sequence_annotation: Tier4SequenceAnnotation | None = None,
        frame_records: Sequence[Tier1FrameRecord] | None = None,
        tracking_confidences: Sequence[float] | None = None,
        tiou_score: float | None = None,
        kappa_score: float | None = None,
    ) -> ClipAdmissionEvaluation:
        """Perform unified multi-phase admission evaluation without mutating dataset manifest."""
        clip_id = str(clip_metadata.get("clip_id", "UNKNOWN"))
        signer_id = str(clip_metadata.get("signer_id", "UNKNOWN"))
        session_id = str(clip_metadata.get("session_id", "UNKNOWN"))
        current_status = str(clip_metadata.get("admission_status", "pending"))

        capture_qc = self.evaluate_capture_qc(clip_metadata)

        tracking_qc = None
        if tracking_confidences is not None:
            tracking_qc = self.evaluate_tracking_qc(tracking_confidences)

        annotation_qc = None
        if sequence_annotation is not None:
            annotation_qc = self.evaluate_annotation_qc(
                sequence_annotation, frame_records=frame_records
            )

        consensus_qc = None
        if tiou_score is not None or kappa_score is not None:
            consensus_qc = self.evaluate_consensus_qc(
                tiou_score=tiou_score, kappa_score=kappa_score
            )

        provisional_notes: list[str] = []

        if not capture_qc.passed:
            recommendation = "RECOMMEND_QUARANTINE"
            admission_proposal_status = "QUARANTINE_PROPOSAL_PENDING_REVIEW"
            all_criteria_met = False
        elif sequence_annotation is None or tracking_qc is None or consensus_qc is None:
            recommendation = "PENDING_PREREQUISITES"
            admission_proposal_status = "PREREQUISITES_INCOMPLETE"
            all_criteria_met = False
            if sequence_annotation is None:
                provisional_notes.append(
                    "Annotation artifacts not yet produced for this candidate clip"
                )
            if tracking_qc is None:
                provisional_notes.append("Full landmark tracking audit not yet executed")
            if consensus_qc is None:
                provisional_notes.append("Dual-pass audit consensus verification not yet executed")
        else:
            all_criteria_met = (
                capture_qc.passed
                and tracking_qc.passed
                and annotation_qc.passed
                and consensus_qc.passed
            )
            if all_criteria_met:
                recommendation = "PILOT_QC_PASS"
                admission_proposal_status = "ADMISSION_PROPOSAL_PENDING_REVIEW"
                provisional_notes.append(
                    "PILOT_QC_PASS: Pilot QC passed under provisional rules; "
                    "actual Dataset C admission remains pending Senior Lead review "
                    "and authorization."
                )
            else:
                recommendation = "RECOMMEND_QUARANTINE"
                admission_proposal_status = "QUARANTINE_PROPOSAL_PENDING_REVIEW"

            if annotation_qc.rest_buffer_provisional_status == "PROVISIONAL_UNDER_REVIEW":
                provisional_notes.append(
                    f"Lead-in buffer ({annotation_qc.lead_in_buffer_ms:.0f}ms) or "
                    f"lead-out buffer ({annotation_qc.lead_out_buffer_ms:.0f}ms) below provisional "
                    f"1000ms guideline (requires explicit Senior Lead approval)"
                )

            if consensus_qc is not None:
                for cnote in consensus_qc.provisional_notes:
                    provisional_notes.append(cnote)
                provisional_notes.append(
                    "Consensus thresholds (tIoU >= 0.80, Kappa >= 0.90) are "
                    "PROVISIONAL_UNDER_REVIEW; final admission requires explicit "
                    "Senior Lead review and approval."
                )

        return ClipAdmissionEvaluation(
            clip_id=clip_id,
            signer_id=signer_id,
            session_id=session_id,
            current_status=current_status,
            capture_qc=capture_qc,
            tracking_qc=tracking_qc,
            annotation_qc=annotation_qc,
            consensus_qc=consensus_qc,
            all_criteria_met=all_criteria_met,
            recommendation=recommendation,
            admission_proposal_status=admission_proposal_status,
            provisional_notes=tuple(provisional_notes),
            manifest_mutation_authorized=False,
        )
