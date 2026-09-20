"""Domain models and algorithms for inter-annotator agreement and consensus QC.

Implements M7 Section 11.4 dual-pass consensus metrics:
- Temporal Intersection-over-Union (tIoU) across sign event boundaries
- Cohen's Kappa (kappa) for frame-level state classification
- Boundary delta tolerance analysis (<= +-3 frames, <= +-50 ms)
- Multi-tier disagreement tracking (event counts, transitions, frame accounting)

GOVERNANCE MANDATE:
Consensus metrics and reference targets (tIoU >= 0.80, Kappa >= 0.90) are
PROVISIONAL_UNDER_REVIEW comparisons for calibration, NOT frozen production gates.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from asl_translator.domain.temporal.annotation_models import (
    Tier1FrameRecord,
    Tier2SignEvent,
    Tier4SequenceAnnotation,
)

TOLERANCE_FRAMES: int = 3
TOLERANCE_MS: float = 50.0


@dataclass(frozen=True, slots=True)
class BoundaryDelta:
    """Frame and timestamp difference for a paired sign event boundary."""

    sign_index: int
    event_id_primary: str
    event_id_audit: str
    start_frame_delta: int  # audit - primary
    end_frame_delta: int  # audit - primary
    start_ms_delta: float
    end_ms_delta: float
    start_within_tolerance: bool
    end_within_tolerance: bool

    @property
    def is_fully_within_tolerance(self) -> bool:
        """True if both start and end boundaries are within M7 review tolerances."""
        return self.start_within_tolerance and self.end_within_tolerance


@dataclass(frozen=True, slots=True)
class ConsensusDisagreement:
    """Explicit discrepancy between primary and audit annotator passes."""

    disagreement_type: str
    # Types: "BOUNDARY_TOLERANCE_EXCEEDED" | "EVENT_COUNT_MISMATCH" |
    #        "TRANSITION_TYPE_MISMATCH" | "FRAME_STATE_MISMATCH"
    location_desc: str
    primary_value: Any
    audit_value: Any
    rationale: str = ""


@dataclass(frozen=True, slots=True)
class DualPassConsensus:
    """Comprehensive inter-annotator consensus evaluation record."""

    clip_id: str
    primary_annotator_id: str
    audit_annotator_id: str
    tiou_score: float
    kappa_score: float
    tiou_reference_threshold: float = 0.80
    kappa_reference_threshold: float = 0.90
    tiou_reference_met: bool = False
    kappa_reference_met: bool = False
    tiou_status: str = "PROVISIONAL_UNDER_REVIEW"
    kappa_status: str = "PROVISIONAL_UNDER_REVIEW"
    is_production_gate: bool = False
    event_count_primary: int = 0
    event_count_audit: int = 0
    event_count_delta: int = 0
    boundary_deltas: tuple[BoundaryDelta, ...] = ()
    disagreements: tuple[ConsensusDisagreement, ...] = ()
    frame_state_disagreements_count: int = 0
    transition_disagreements_count: int = 0
    # Semantic consensus metrics (Proposed / Unvalidated reference targets)
    semantic_agreement_score: float = 1.0
    semantic_kappa_score: float = 1.0
    semantic_kappa_reference_threshold: float = 0.85
    semantic_kappa_reference_met: bool = False
    semantic_kappa_status: str = "PROPOSED_UNVALIDATED"
    semantic_disagreements_count: int = 0
    notes: tuple[str, ...] = ()


def calculate_temporal_iou(
    events_a: Sequence[Tier2SignEvent],
    events_b: Sequence[Tier2SignEvent],
    total_frames: int | None = None,
) -> float:
    """Compute temporal Intersection-over-Union (tIoU) across sign events.

    Calculates aggregate active-frame overlap:
    tIoU = |Active_A ∩ Active_B| / |Active_A ∪ Active_B|
    """
    if not events_a and not events_b:
        return 1.0
    if not events_a or not events_b:
        return 0.0

    active_frames_a: set[int] = set()
    for ev in events_a:
        for f in range(ev.start_frame, ev.end_frame + 1):
            active_frames_a.add(f)

    active_frames_b: set[int] = set()
    for ev in events_b:
        for f in range(ev.start_frame, ev.end_frame + 1):
            active_frames_b.add(f)

    intersection = len(active_frames_a & active_frames_b)
    union = len(active_frames_a | active_frames_b)

    return float(intersection / union) if union > 0 else 0.0


def calculate_cohens_kappa(
    states_a: Sequence[str],
    states_b: Sequence[str],
) -> float:
    """Compute Cohen's Kappa for categorical sequence annotations.

    κ = (Po - Pe) / (1 - Pe)
    where:
    Po = observed proportional agreement
    Pe = expected chance agreement
    """
    if len(states_a) != len(states_b):
        raise ValueError(
            f"Sequence lengths must match: len(states_a)={len(states_a)} "
            f"!= len(states_b)={len(states_b)}"
        )
    n = len(states_a)
    if n == 0:
        return 1.0

    observed_matches = sum(1 for a, b in zip(states_a, states_b, strict=True) if a == b)
    p_o = observed_matches / n

    counts_a = Counter(states_a)
    counts_b = Counter(states_b)
    all_categories = set(counts_a.keys()) | set(counts_b.keys())

    p_e = sum((counts_a[cat] / n) * (counts_b[cat] / n) for cat in all_categories)

    if p_e >= 1.0:
        return 1.0 if p_o >= 1.0 else 0.0

    kappa = (p_o - p_e) / (1.0 - p_e)
    return float(kappa)


def calculate_semantic_agreement(
    events_a: Sequence[Tier2SignEvent],
    events_b: Sequence[Tier2SignEvent],
) -> float:
    """Calculate raw semantic label agreement across paired sign events.

    Returns the proportion of paired sign events where label_a == label_b.
    If both sequences are empty, returns 1.0. If one is empty, returns 0.0.
    """
    if not events_a and not events_b:
        return 1.0
    if not events_a or not events_b:
        return 0.0

    paired_count = min(len(events_a), len(events_b))
    matches = sum(1 for i in range(paired_count) if events_a[i].label == events_b[i].label)
    total_compared = max(len(events_a), len(events_b))
    return float(matches / total_compared) if total_compared > 0 else 1.0


def calculate_semantic_cohens_kappa(
    labels_a: Sequence[str],
    labels_b: Sequence[str],
) -> float:
    """Calculate Cohen's Kappa across paired semantic labels.

    Evaluates chance-corrected inter-annotator agreement on sign classification.
    """
    paired_len = min(len(labels_a), len(labels_b))
    if paired_len == 0:
        return 1.0
    return calculate_cohens_kappa(labels_a[:paired_len], labels_b[:paired_len])


def calculate_boundary_deltas(
    events_primary: Sequence[Tier2SignEvent],
    events_audit: Sequence[Tier2SignEvent],
    tolerance_frames: int = TOLERANCE_FRAMES,
    tolerance_ms: float = TOLERANCE_MS,
) -> tuple[BoundaryDelta, ...]:
    """Calculate boundary differences and tolerance checks for paired sign events."""
    deltas: list[BoundaryDelta] = []
    paired_count = min(len(events_primary), len(events_audit))

    for idx in range(paired_count):
        ev_p = events_primary[idx]
        ev_a = events_audit[idx]

        d_start_frame = ev_a.start_frame - ev_p.start_frame
        d_end_frame = ev_a.end_frame - ev_p.end_frame
        d_start_ms = ev_a.start_timestamp_ms - ev_p.start_timestamp_ms
        d_end_ms = ev_a.end_timestamp_ms - ev_p.end_timestamp_ms

        start_ok = abs(d_start_frame) <= tolerance_frames and abs(d_start_ms) <= tolerance_ms
        end_ok = abs(d_end_frame) <= tolerance_frames and abs(d_end_ms) <= tolerance_ms

        deltas.append(
            BoundaryDelta(
                sign_index=idx,
                event_id_primary=ev_p.sign_id,
                event_id_audit=ev_a.sign_id,
                start_frame_delta=d_start_frame,
                end_frame_delta=d_end_frame,
                start_ms_delta=d_start_ms,
                end_ms_delta=d_end_ms,
                start_within_tolerance=start_ok,
                end_within_tolerance=end_ok,
            )
        )

    return tuple(deltas)


def evaluate_dual_pass_agreement(
    seq_primary: Tier4SequenceAnnotation,
    seq_audit: Tier4SequenceAnnotation,
    frames_primary: Sequence[Tier1FrameRecord] | None = None,
    frames_audit: Sequence[Tier1FrameRecord] | None = None,
) -> DualPassConsensus:
    """Evaluate agreement metrics and identify discrepancies between dual annotation passes."""
    clip_id = seq_primary.clip_id
    prim_annotator = seq_primary.provenance.primary_annotator_id
    audit_annotator = seq_audit.provenance.primary_annotator_id

    # 1. tIoU Calculation
    tiou = calculate_temporal_iou(
        seq_primary.sign_events,
        seq_audit.sign_events,
        total_frames=seq_primary.total_frames,
    )

    # 2. Cohen's Kappa on Frame States
    if frames_primary is not None and frames_audit is not None:
        states_primary = [f.frame_class_label for f in frames_primary]
        states_audit = [f.frame_class_label for f in frames_audit]
        kappa = calculate_cohens_kappa(states_primary, states_audit)
        frame_state_disagreements = sum(
            1 for p, a in zip(states_primary, states_audit, strict=True) if p != a
        )
    else:
        # Fallback: synthesize per-frame state classification from sequence sign events
        tot = seq_primary.total_frames
        p_states = ["REST"] * tot
        a_states = ["REST"] * tot
        for ev in seq_primary.sign_events:
            for f in range(max(0, ev.start_frame), min(tot, ev.end_frame + 1)):
                p_states[f] = "SIGN"
        for tr in seq_primary.transitions:
            for f in range(max(0, tr.start_frame), min(tot, tr.end_frame + 1)):
                p_states[f] = "TRANSITION"
        for ev in seq_audit.sign_events:
            for f in range(max(0, ev.start_frame), min(tot, ev.end_frame + 1)):
                a_states[f] = "SIGN"
        for tr in seq_audit.transitions:
            for f in range(max(0, tr.start_frame), min(tot, tr.end_frame + 1)):
                a_states[f] = "TRANSITION"

        kappa = calculate_cohens_kappa(p_states, a_states)
        frame_state_disagreements = sum(
            1 for p, a in zip(p_states, a_states, strict=True) if p != a
        )

    # 3. Boundary Deltas
    deltas = calculate_boundary_deltas(seq_primary.sign_events, seq_audit.sign_events)

    # 4. Disagreements and Discrepancies
    disagreements: list[ConsensusDisagreement] = []

    # Event count mismatch
    n_prim = len(seq_primary.sign_events)
    n_aud = len(seq_audit.sign_events)
    ev_delta = n_aud - n_prim
    if ev_delta != 0:
        disagreements.append(
            ConsensusDisagreement(
                disagreement_type="EVENT_COUNT_MISMATCH",
                location_desc=f"{clip_id} sign event count",
                primary_value=n_prim,
                audit_value=n_aud,
                rationale=f"Primary identified {n_prim} events, audit identified {n_aud} events",
            )
        )

    # Boundary tolerance exceeded
    for d in deltas:
        if not d.is_fully_within_tolerance:
            disagreements.append(
                ConsensusDisagreement(
                    disagreement_type="BOUNDARY_TOLERANCE_EXCEEDED",
                    location_desc=f"Sign event index {d.sign_index} ({d.event_id_primary})",
                    primary_value=(d.start_frame_delta, d.end_frame_delta),
                    audit_value=(d.start_ms_delta, d.end_ms_delta),
                    rationale=(
                        f"Boundary delta exceeds +-3 frames / +-50ms tolerance: "
                        f"start={d.start_frame_delta}f, end={d.end_frame_delta}f"
                    ),
                )
            )

    # Transition type comparisons
    trans_disagreements = 0
    p_trans_types = [t.transition_type for t in seq_primary.transitions]
    a_trans_types = [t.transition_type for t in seq_audit.transitions]
    if p_trans_types != a_trans_types:
        trans_disagreements = sum(
            1 for pt, at in zip(p_trans_types, a_trans_types, strict=False) if pt != at
        ) + abs(len(p_trans_types) - len(a_trans_types))
        disagreements.append(
            ConsensusDisagreement(
                disagreement_type="TRANSITION_TYPE_MISMATCH",
                location_desc=f"{clip_id} transitions",
                primary_value=tuple(str(t) for t in p_trans_types),
                audit_value=tuple(str(t) for t in a_trans_types),
                rationale="Discrepancy in kinematic transition classifications",
            )
        )

    # Semantic label and target comparisons
    semantic_disagreements = 0
    paired_event_count = min(len(seq_primary.sign_events), len(seq_audit.sign_events))
    for idx in range(paired_event_count):
        ep = seq_primary.sign_events[idx]
        ea = seq_audit.sign_events[idx]
        if ep.label != ea.label:
            semantic_disagreements += 1
            disagreements.append(
                ConsensusDisagreement(
                    disagreement_type="SEMANTIC_LABEL_MISMATCH",
                    location_desc=f"Sign event index {idx} ({ep.sign_id} vs {ea.sign_id})",
                    primary_value=ep.label,
                    audit_value=ea.label,
                    rationale=f"Primary label '{ep.label}' != audit label '{ea.label}'",
                )
            )

    if seq_primary.lexical_target != seq_audit.lexical_target:
        disagreements.append(
            ConsensusDisagreement(
                disagreement_type="LEXICAL_TARGET_MISMATCH",
                location_desc=f"{clip_id} lexical target",
                primary_value=seq_primary.lexical_target,
                audit_value=seq_audit.lexical_target,
                rationale="Lexical target mismatch between primary and audit passes",
            )
        )

    # Semantic metrics calculation
    p_labels = [e.label for e in seq_primary.sign_events]
    a_labels = [e.label for e in seq_audit.sign_events]
    semantic_agree = calculate_semantic_agreement(seq_primary.sign_events, seq_audit.sign_events)
    semantic_kappa = calculate_semantic_cohens_kappa(p_labels, a_labels)

    tiou_ref_met = tiou >= 0.80
    kappa_ref_met = kappa >= 0.90
    semantic_kappa_ref_met = semantic_kappa >= 0.85

    tiou_tag = "MET" if tiou_ref_met else "BELOW"
    kappa_tag = "MET" if kappa_ref_met else "BELOW"
    semantic_tag = "MET" if semantic_kappa_ref_met else "BELOW"
    notes = (
        f"tIoU: {tiou:.4f} (provisional reference target: >= 0.80) [{tiou_tag}]",
        f"Cohen's Kappa: {kappa:.4f} (provisional reference target: >= 0.90) [{kappa_tag}]",
        f"Semantic Kappa: {semantic_kappa:.4f} (proposed ref >= 0.85) [{semantic_tag}] "
        "[PROPOSED_UNVALIDATED]",
        "Consensus thresholds are PROVISIONAL_UNDER_REVIEW reference targets, "
        "NOT frozen production gates.",
    )

    return DualPassConsensus(
        clip_id=clip_id,
        primary_annotator_id=prim_annotator,
        audit_annotator_id=audit_annotator,
        tiou_score=tiou,
        kappa_score=kappa,
        tiou_reference_threshold=0.80,
        kappa_reference_threshold=0.90,
        tiou_reference_met=tiou_ref_met,
        kappa_reference_met=kappa_ref_met,
        tiou_status="PROVISIONAL_UNDER_REVIEW",
        kappa_status="PROVISIONAL_UNDER_REVIEW",
        is_production_gate=False,
        event_count_primary=n_prim,
        event_count_audit=n_aud,
        event_count_delta=ev_delta,
        boundary_deltas=deltas,
        disagreements=tuple(disagreements),
        frame_state_disagreements_count=frame_state_disagreements,
        transition_disagreements_count=trans_disagreements,
        semantic_agreement_score=semantic_agree,
        semantic_kappa_score=semantic_kappa,
        semantic_kappa_reference_threshold=0.85,
        semantic_kappa_reference_met=semantic_kappa_ref_met,
        semantic_kappa_status="PROPOSED_UNVALIDATED",
        semantic_disagreements_count=semantic_disagreements,
        notes=notes,
    )
