"""Local filesystem adapter for temporal ASL datasets.

Reads, parses, and validates sequence files (JSON manifests or sequence files)
into immutable domain value objects, implementing TemporalDatasetReaderPort.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from asl_translator.application.ports.temporal_dataset import TemporalDatasetReaderPort
from asl_translator.domain.temporal.errors import TemporalValidationError
from asl_translator.domain.temporal.models import (
    TemporalFrameInput,
    TemporalFrameState,
    TemporalSegment,
    TemporalSegmentType,
    TemporalSequence,
    TemporalSequenceMetadata,
)
from asl_translator.domain.temporal.validation import validate_temporal_sequence
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark


def _parse_handedness(val: str | None) -> Handedness:
    if not val:
        return Handedness.UNKNOWN
    val_lower = val.strip().lower()
    if val_lower == "left":
        return Handedness.LEFT
    if val_lower == "right":
        return Handedness.RIGHT
    return Handedness.UNKNOWN


def _parse_hand(data: dict[str, Any] | None) -> NormalizedHand | None:
    if data is None:
        return None
    handedness = _parse_handedness(data.get("handedness"))
    raw_landmarks = data.get("landmarks", [])
    landmarks = tuple(
        NormalizedLandmark(x=float(p["x"]), y=float(p["y"]), z=float(p["z"])) for p in raw_landmarks
    )
    return NormalizedHand(landmarks=landmarks, handedness=handedness)


def _parse_frame(data: dict[str, Any]) -> TemporalFrameInput:
    is_detected = bool(data.get("is_hand_detected", False))
    raw_fv = data.get("feature_vector")
    feature_vector = tuple(float(x) for x in raw_fv) if raw_fv is not None else None

    raw_state = data.get("frame_state", "VALID")
    try:
        frame_state = TemporalFrameState(raw_state)
    except ValueError as e:
        valid_states = [s.value for s in TemporalFrameState]
        raise TemporalValidationError(
            f"Invalid frame_state '{raw_state}'. Must be one of: {valid_states}"
        ) from e

    return TemporalFrameInput(
        frame_index=int(data["frame_index"]),
        timestamp_ns=int(data["timestamp_ns"]),
        delta_time_ms=float(data.get("delta_time_ms", 0.0)),
        is_hand_detected=is_detected,
        landmark_confidence=float(data.get("landmark_confidence", 0.0)),
        hand=_parse_hand(data.get("hand")) if is_detected else None,
        handedness=_parse_handedness(data.get("handedness")),
        feature_vector=feature_vector if is_detected else None,
        feature_schema_version=data.get("feature_schema_version"),
        static_prediction=None,
        frame_state=frame_state,
        annotation=None,
    )


def _parse_segment(data: dict[str, Any]) -> TemporalSegment:
    raw_type = data.get("segment_type", "STEADY_STATE")
    try:
        segment_type = TemporalSegmentType(raw_type)
    except ValueError as e:
        valid_types = [t.value for t in TemporalSegmentType]
        raise TemporalValidationError(
            f"Invalid segment_type '{raw_type}'. Must be one of: {valid_types}"
        ) from e

    raw_conf = data.get("confidence")
    confidence = float(raw_conf) if raw_conf is not None else None

    return TemporalSegment(
        segment_type=segment_type,
        label=data.get("label"),
        start_frame=int(data["start_frame"]),
        end_frame=int(data["end_frame"]),
        start_timestamp_ns=int(data["start_timestamp_ns"]),
        end_timestamp_ns=int(data["end_timestamp_ns"]),
        confidence=confidence,
        source=data.get("source"),
    )


def _parse_metadata(data: dict[str, Any]) -> TemporalSequenceMetadata:
    raw_extra = data.get("extra_metadata", [])
    if isinstance(raw_extra, dict):
        extra = tuple((str(k), str(v)) for k, v in raw_extra.items())
    elif isinstance(raw_extra, list | tuple):
        extra = tuple((str(k), str(v)) for k, v in raw_extra)
    else:
        extra = ()

    raw_fps = data.get("fps")
    fps = float(raw_fps) if raw_fps is not None else None

    return TemporalSequenceMetadata(
        signer_id=str(data["signer_id"]),
        session_id=str(data["session_id"]),
        sequence_id=str(data["sequence_id"]),
        total_frames=int(data["total_frames"]),
        fps=fps,
        start_timestamp_ns=int(data.get("start_timestamp_ns", 0)),
        end_timestamp_ns=int(data.get("end_timestamp_ns", 0)),
        extra_metadata=extra,
    )


def sequence_from_dict(data: dict[str, Any]) -> TemporalSequence:
    """Parse and validate a raw dictionary representation into a TemporalSequence."""
    meta = _parse_metadata(data["metadata"])
    frames = tuple(_parse_frame(f) for f in data.get("frames", []))
    segments = tuple(_parse_segment(s) for s in data.get("segments", []))

    sequence = TemporalSequence(
        metadata=meta,
        frames=frames,
        segments=segments,
    )
    # Enforce domain validation
    validate_temporal_sequence(sequence)
    return sequence


class LocalTemporalDatasetAdapter(TemporalDatasetReaderPort):
    """Adapter reading temporal sequence JSON files from a directory or manifest."""

    def __init__(self, root_path: str | Path) -> None:
        self._root_path = Path(root_path)
        self._sequence_cache: dict[str, Path] = {}
        self._metadata_cache: dict[str, TemporalSequenceMetadata] = {}
        self._index_dataset()

    def _index_dataset(self) -> None:
        """Discover and index available sequence files."""
        if not self._root_path.exists():
            return

        if self._root_path.is_file():
            # Single sequence file or manifest file
            self._index_file(self._root_path)
        elif self._root_path.is_dir():
            for json_path in sorted(self._root_path.glob("**/*.json")):
                self._index_file(json_path)

    def _index_file(self, path: Path) -> None:
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if "metadata" in data and "sequence_id" in data["metadata"]:
                meta = _parse_metadata(data["metadata"])
                seq_id = meta.sequence_id
                self._sequence_cache[seq_id] = path
                self._metadata_cache[seq_id] = meta
        except (json.JSONDecodeError, KeyError, TypeError):
            # Ignore non-sequence JSON files
            pass

    def list_sequences(self) -> Sequence[TemporalSequenceMetadata]:
        """List metadata for all indexed sequences."""
        return tuple(self._metadata_cache.values())

    def read_sequence(self, sequence_id: str) -> TemporalSequence:
        """Read and validate a complete sequence by ID."""
        if sequence_id not in self._sequence_cache:
            raise KeyError(f"Sequence '{sequence_id}' not found in dataset at {self._root_path}")

        path = self._sequence_cache[sequence_id]
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        return sequence_from_dict(data)

    def iter_sequences(self) -> Iterator[TemporalSequence]:
        """Iterate over all validated sequences."""
        for seq_id in self._sequence_cache:
            yield self.read_sequence(seq_id)
