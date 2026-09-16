"""Deterministic temporal window builder and sequence segmentation.

Converts validated continuous TemporalSequence streams into structured, fixed-size
TemporalWindow instances of shape [W, feature_dim] following hexagonal architecture.
Pure Python standard library with zero third-party ML dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence

from asl_translator.domain.temporal.errors import (
    IncompleteWindowError,
    WindowMissingHandPolicyError,
)
from asl_translator.domain.temporal.models import (
    MissingHandPolicy,
    TemporalSegment,
    TemporalSegmentType,
    TemporalSequence,
    TemporalWindow,
    TemporalWindowConfig,
    TemporalWindowMetadata,
)
from asl_translator.domain.temporal.validation import (
    SCHEMA_FEATURE_DIMENSIONS,
    validate_temporal_sequence,
    validate_temporal_window,
    validate_window_config,
)


def _find_overlapping_segments(
    start_frame: int, end_frame: int, segments: Sequence[TemporalSegment]
) -> list[TemporalSegment]:
    """Find all annotated segments that overlap with [start_frame, end_frame]."""
    overlapping: list[TemporalSegment] = []
    for seg in segments:
        if not (seg.end_frame < start_frame or seg.start_frame > end_frame):
            overlapping.append(seg)
    return overlapping


def _resolve_window_annotation(
    start_frame: int,
    end_frame: int,
    segments: Sequence[TemporalSegment],
) -> tuple[str | None, TemporalSegmentType | None, bool]:
    """Determine the primary label, segment type, and transition status for a window.

    Returns:
        (primary_label, primary_segment_type, is_transition_window)
    """
    if not segments:
        return None, None, False

    overlapping = _find_overlapping_segments(start_frame, end_frame, segments)
    if not overlapping:
        return None, None, False

    # Check if window spans multiple segments
    if len(overlapping) > 1:
        # Crosses segments -> definitely an inter-segment / transition window
        return None, TemporalSegmentType.TRANSITION, True

    single_seg = overlapping[0]
    # Check if window is entirely contained within the single segment
    is_fully_contained = single_seg.start_frame <= start_frame and end_frame <= single_seg.end_frame

    if single_seg.segment_type == TemporalSegmentType.TRANSITION:
        return single_seg.label, TemporalSegmentType.TRANSITION, True

    if is_fully_contained:
        return single_seg.label, single_seg.segment_type, False

    # Partially spans outside this segment
    return single_seg.label, single_seg.segment_type, True


class TemporalWindowBuilder:
    """Builder for slicing validated continuous TemporalSequence into fixed-size windows."""

    def __init__(self, config: TemporalWindowConfig | None = None) -> None:
        self.config = config or TemporalWindowConfig()
        validate_window_config(self.config)

    def build_windows(
        self,
        sequence: TemporalSequence,
        config: TemporalWindowConfig | None = None,
    ) -> list[TemporalWindow]:
        """Build deterministic temporal windows from a validated continuous sequence.

        Args:
            sequence: Validated contiguous sequence.
            config: Optional override configuration.

        Returns:
            List of validated TemporalWindow instances.

        Raises:
            TemporalValidationError: If sequence or window invariants are violated.
            IncompleteWindowError: If sequence frames < W and drop_incomplete_windows=False.
            WindowMissingHandPolicyError: If missing-hand frames violate REJECT policy.
        """
        cfg = config or self.config
        validate_window_config(cfg)
        validate_temporal_sequence(sequence)

        frames = sequence.frames
        total_frames = len(frames)
        w = cfg.window_size
        s = cfg.stride

        if total_frames < w:
            if cfg.drop_incomplete_windows:
                return []
            raise IncompleteWindowError(
                f"Sequence '{sequence.metadata.sequence_id}' has {total_frames} frames, "
                f"which is fewer than required window_size W={w}"
            )

        windows: list[TemporalWindow] = []
        window_counter = 0
        start_idx = 0

        while start_idx + w <= total_frames:
            window_frames = frames[start_idx : start_idx + w]
            start_frame = window_frames[0].frame_index
            end_frame = window_frames[-1].frame_index

            # 1. Check for temporal discontinuities (gaps > max_gap_duration_ms)
            has_gap = False
            for i in range(1, len(window_frames)):
                dt_ms = (
                    window_frames[i].timestamp_ns - window_frames[i - 1].timestamp_ns
                ) / 1_000_000.0
                if dt_ms > cfg.max_gap_duration_ms:
                    has_gap = True
                    break

            if has_gap:
                start_idx += s
                continue

            # 2. Check segment boundary crossing if forbidden
            if not cfg.allow_cross_segment_boundaries and sequence.segments:
                overlapping = _find_overlapping_segments(start_frame, end_frame, sequence.segments)
                if len(overlapping) > 1:
                    start_idx += s
                    continue
                if overlapping:
                    seg = overlapping[0]
                    if not (seg.start_frame <= start_frame and end_frame <= seg.end_frame):
                        start_idx += s
                        continue

            # 3. Missing hand policy check
            missing_hands = sum(1 for f in window_frames if not f.is_hand_detected)
            if missing_hands > cfg.max_missing_hands:
                if cfg.missing_hand_policy == MissingHandPolicy.SKIP_WINDOW:
                    start_idx += s
                    continue
                if cfg.missing_hand_policy == MissingHandPolicy.REJECT:
                    raise WindowMissingHandPolicyError(
                        f"Window at frame index {start_frame} in sequence "
                        f"'{sequence.metadata.sequence_id}' contains {missing_hands} missing-hand "
                        f"frames, exceeding maximum of {cfg.max_missing_hands}"
                    )
                # If MissingHandPolicy.ALLOW: continue processing to construct a structurally valid
                # window with missing_hand_count tracked in metadata. Missing frames retain
                # feature_vector=None; no synthetic features are silently fabricated.

            # 4. Resolve schema and dimension
            schema_ver: str | None = None
            for f in window_frames:
                if f.feature_schema_version:
                    schema_ver = f.feature_schema_version
                    break
            if schema_ver is None:
                schema_ver = cfg.target_feature_schema

            feature_dim = cfg.expected_feature_dimension
            if feature_dim is None and schema_ver:
                feature_dim = SCHEMA_FEATURE_DIMENSIONS.get(schema_ver)

            # 5. Resolve annotation context
            label, seg_type, is_trans = _resolve_window_annotation(
                start_frame, end_frame, sequence.segments
            )

            # 6. Construct metadata
            seq_meta = sequence.metadata
            window_id = f"{seq_meta.sequence_id}_w{window_counter:04d}_{start_frame}_{end_frame}"
            window_meta = TemporalWindowMetadata(
                window_id=window_id,
                signer_id=seq_meta.signer_id,
                session_id=seq_meta.session_id,
                sequence_id=seq_meta.sequence_id,
                window_index=window_counter,
                start_frame=start_frame,
                end_frame=end_frame,
                start_timestamp_ns=window_frames[0].timestamp_ns,
                end_timestamp_ns=window_frames[-1].timestamp_ns,
                window_size=w,
                stride=s,
                feature_schema_version=schema_ver,
                feature_dimension=feature_dim,
                primary_label=label,
                primary_segment_type=seg_type,
                is_transition_window=is_trans,
                missing_hand_count=missing_hands,
            )

            window = TemporalWindow(metadata=window_meta, frames=window_frames)
            validate_temporal_window(window, cfg)
            windows.append(window)
            window_counter += 1
            start_idx += s

        # Check incomplete trailing window
        remaining_frames = total_frames - start_idx
        if remaining_frames > 0 and not cfg.drop_incomplete_windows:
            raise IncompleteWindowError(
                f"Trailing incomplete window of {remaining_frames} frames (< W={w}) "
                f"at end of sequence '{sequence.metadata.sequence_id}'"
            )

        return windows
