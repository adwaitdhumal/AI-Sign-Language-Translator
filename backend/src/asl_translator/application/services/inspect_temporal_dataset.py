"""Service for inspecting and summarizing temporal ASL dataset properties.

Provides feasibility diagnostics assessing whether a dataset contains genuine
continuous multi-sign sequences, inter-sign transitions, and required metadata.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from asl_translator.application.ports.temporal_dataset import TemporalDatasetReaderPort
from asl_translator.domain.temporal.models import TemporalSegmentType, TemporalSequence


@dataclass(frozen=True, slots=True)
class TemporalDatasetInspectionReport:
    """Diagnostic report summarizing temporal dataset structure and feasibility."""

    total_signers: int
    signers: tuple[str, ...]
    total_sessions: int
    total_sequences: int
    total_frames: int
    frames_per_sequence_min: int
    frames_per_sequence_max: int
    frames_per_sequence_mean: float

    # Timing and FPS
    observed_fps_mean: float | None
    delta_time_ms_mean: float | None
    delta_time_ms_min: float | None
    delta_time_ms_max: float | None

    # Detection quality
    detected_hand_frames: int
    missing_hand_frames: int
    hand_detection_rate: float

    # Intervals and transitions
    total_steady_state_intervals: int
    total_transition_intervals: int
    total_neutral_intervals: int
    has_inter_sign_transitions: bool
    transition_pairs: tuple[tuple[str, str], ...]

    # Distributions
    label_distribution: dict[str, int]
    signer_distribution: dict[str, int]

    # Feasibility verdict
    feasibility_verdict: str
    feasibility_notes: tuple[str, ...]


class InspectTemporalDatasetService:
    """Computes structural and feasibility diagnostics over a temporal dataset."""

    def inspect_sequences(
        self, sequences: Sequence[TemporalSequence]
    ) -> TemporalDatasetInspectionReport:
        """Inspect a collection of loaded sequences and generate a diagnostic report."""
        if not sequences:
            return TemporalDatasetInspectionReport(
                total_signers=0,
                signers=(),
                total_sessions=0,
                total_sequences=0,
                total_frames=0,
                frames_per_sequence_min=0,
                frames_per_sequence_max=0,
                frames_per_sequence_mean=0.0,
                observed_fps_mean=None,
                delta_time_ms_mean=None,
                delta_time_ms_min=None,
                delta_time_ms_max=None,
                detected_hand_frames=0,
                missing_hand_frames=0,
                hand_detection_rate=0.0,
                total_steady_state_intervals=0,
                total_transition_intervals=0,
                total_neutral_intervals=0,
                has_inter_sign_transitions=False,
                transition_pairs=(),
                label_distribution={},
                signer_distribution={},
                feasibility_verdict="EMPTY_DATASET",
                feasibility_notes=("Dataset contains zero sequences.",),
            )

        signers_set: set[str] = set()
        sessions_set: set[str] = set()
        frames_per_seq: list[int] = []
        all_deltas_ms: list[float] = []
        fps_values: list[float] = []

        total_frames = 0
        detected_hand_frames = 0
        missing_hand_frames = 0

        steady_count = 0
        transition_count = 0
        neutral_count = 0

        label_dist: dict[str, int] = {}
        signer_dist: dict[str, int] = {}
        transition_pairs: list[tuple[str, str]] = []

        for seq in sequences:
            meta = seq.metadata
            signers_set.add(meta.signer_id)
            sessions_set.add(meta.session_id)
            frames_per_seq.append(seq.frame_count)
            total_frames += seq.frame_count
            signer_dist[meta.signer_id] = signer_dist.get(meta.signer_id, 0) + seq.frame_count

            if meta.fps is not None and meta.fps > 0:
                fps_values.append(meta.fps)

            # Frame statistics
            for idx, frame in enumerate(seq.frames):
                if frame.is_hand_detected:
                    detected_hand_frames += 1
                else:
                    missing_hand_frames += 1

                if idx > 0 and frame.delta_time_ms > 0:
                    all_deltas_ms.append(frame.delta_time_ms)

            # Segment statistics
            sequence_distinct_labels: list[str] = []
            for seg in seq.segments:
                if seg.segment_type == TemporalSegmentType.STEADY_STATE:
                    steady_count += 1
                    if seg.label:
                        label_dist[seg.label] = label_dist.get(seg.label, 0) + 1
                        if (
                            not sequence_distinct_labels
                            or sequence_distinct_labels[-1] != seg.label
                        ):
                            sequence_distinct_labels.append(seg.label)
                elif seg.segment_type == TemporalSegmentType.TRANSITION:
                    transition_count += 1
                elif seg.segment_type == TemporalSegmentType.NEUTRAL:
                    neutral_count += 1

            # Detect inter-sign transition pairs in this sequence (e.g. A -> B)
            if len(sequence_distinct_labels) >= 2:
                for i in range(len(sequence_distinct_labels) - 1):
                    pair = (sequence_distinct_labels[i], sequence_distinct_labels[i + 1])
                    if pair not in transition_pairs:
                        transition_pairs.append(pair)

        # Averages
        min_frames = min(frames_per_seq) if frames_per_seq else 0
        max_frames = max(frames_per_seq) if frames_per_seq else 0
        mean_frames = total_frames / len(sequences) if sequences else 0.0

        mean_fps = sum(fps_values) / len(fps_values) if fps_values else None
        mean_delta = sum(all_deltas_ms) / len(all_deltas_ms) if all_deltas_ms else None
        min_delta = min(all_deltas_ms) if all_deltas_ms else None
        max_delta = max(all_deltas_ms) if all_deltas_ms else None

        detection_rate = (detected_hand_frames / total_frames) if total_frames > 0 else 0.0
        has_transitions = len(transition_pairs) > 0 or transition_count > 0

        # Determine feasibility verdict
        notes: list[str] = []
        if len(signers_set) < 3:
            notes.append(
                f"Low signer diversity ({len(signers_set)} signers). "
                f"At least 3 signers needed for train/val/test."
            )
        if not has_transitions:
            notes.append(
                "No letter-to-letter transitions observed; "
                "clips appear to contain only isolated static poses."
            )
        if detection_rate < 0.80:
            notes.append(
                f"Hand detection rate ({detection_rate:.1%}) is below recommended 80% threshold."
            )

        if not notes:
            verdict = "FEASIBLE_FOR_TEMPORAL_MODELING"
            notes.append(
                "Dataset satisfies continuous sequence, transition, "
                "and signer diversity requirements."
            )
        elif not has_transitions:
            verdict = "INSUFFICIENT_NO_TRANSITIONS"
        else:
            verdict = "MARGINAL_FEASIBILITY"

        return TemporalDatasetInspectionReport(
            total_signers=len(signers_set),
            signers=tuple(sorted(signers_set)),
            total_sessions=len(sessions_set),
            total_sequences=len(sequences),
            total_frames=total_frames,
            frames_per_sequence_min=min_frames,
            frames_per_sequence_max=max_frames,
            frames_per_sequence_mean=mean_frames,
            observed_fps_mean=mean_fps,
            delta_time_ms_mean=mean_delta,
            delta_time_ms_min=min_delta,
            delta_time_ms_max=max_delta,
            detected_hand_frames=detected_hand_frames,
            missing_hand_frames=missing_hand_frames,
            hand_detection_rate=detection_rate,
            total_steady_state_intervals=steady_count,
            total_transition_intervals=transition_count,
            total_neutral_intervals=neutral_count,
            has_inter_sign_transitions=has_transitions,
            transition_pairs=tuple(transition_pairs),
            label_distribution=label_dist,
            signer_distribution=signer_dist,
            feasibility_verdict=verdict,
            feasibility_notes=tuple(notes),
        )

    def inspect(self, reader: TemporalDatasetReaderPort) -> TemporalDatasetInspectionReport:
        """Read all sequences from reader and inspect."""
        sequences = list(reader.iter_sequences())
        return self.inspect_sequences(sequences)
