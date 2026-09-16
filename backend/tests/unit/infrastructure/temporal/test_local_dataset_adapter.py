"""Unit tests for LocalTemporalDatasetAdapter and JSON sequence parsing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from asl_translator.domain.temporal.errors import MonotonicityError, TemporalValidationError
from asl_translator.domain.temporal.models import TemporalSegmentType
from asl_translator.domain.vision.models import Handedness
from asl_translator.infrastructure.temporal.local_dataset_adapter import (
    LocalTemporalDatasetAdapter,
    sequence_from_dict,
)


def _build_valid_sequence_dict(seq_id: str = "seq_test_01") -> dict:
    landmarks = [{"x": 0.01 * i, "y": 0.01 * i, "z": 0.0} for i in range(21)]
    return {
        "metadata": {
            "signer_id": "Signer01",
            "session_id": "SessionA",
            "sequence_id": seq_id,
            "total_frames": 3,
            "fps": 30.0,
            "start_timestamp_ns": 1000,
            "end_timestamp_ns": 3000,
            "extra_metadata": [["room", "lab1"]],
        },
        "segments": [
            {
                "segment_type": "STEADY_STATE",
                "label": "A",
                "start_frame": 0,
                "end_frame": 1,
                "start_timestamp_ns": 1000,
                "end_timestamp_ns": 2000,
                "confidence": 0.99,
                "source": "HUMAN",
            },
            {
                "segment_type": "TRANSITION",
                "label": None,
                "start_frame": 2,
                "end_frame": 2,
                "start_timestamp_ns": 2001,
                "end_timestamp_ns": 3000,
                "confidence": 0.85,
            },
        ],
        "frames": [
            {
                "frame_index": 0,
                "timestamp_ns": 1000,
                "delta_time_ms": 0.0,
                "is_hand_detected": True,
                "landmark_confidence": 0.95,
                "handedness": "Right",
                "hand": {"handedness": "Right", "landmarks": landmarks},
                "feature_vector": [0.1] * 111,
                "feature_schema_version": "4.0.0",
                "frame_state": "VALID",
            },
            {
                "frame_index": 1,
                "timestamp_ns": 2000,
                "delta_time_ms": 33.3,
                "is_hand_detected": True,
                "landmark_confidence": 0.92,
                "handedness": "Right",
                "hand": {"handedness": "Right", "landmarks": landmarks},
                "feature_vector": [0.1] * 111,
                "feature_schema_version": "4.0.0",
                "frame_state": "VALID",
            },
            {
                "frame_index": 2,
                "timestamp_ns": 3000,
                "delta_time_ms": 33.3,
                "is_hand_detected": False,
                "landmark_confidence": 0.0,
                "handedness": "Unknown",
                "hand": None,
                "feature_vector": None,
                "feature_schema_version": None,
                "frame_state": "NO_HAND_DETECTED",
            },
        ],
    }


def test_sequence_from_dict_success() -> None:
    """Valid dictionary structure must parse into an immutable TemporalSequence."""
    raw = _build_valid_sequence_dict()
    seq = sequence_from_dict(raw)

    assert seq.metadata.signer_id == "Signer01"
    assert seq.metadata.total_frames == 3
    assert seq.frame_count == 3
    assert len(seq.segments) == 2

    assert seq.segments[0].segment_type == TemporalSegmentType.STEADY_STATE
    assert seq.segments[0].label == "A"
    assert seq.segments[1].segment_type == TemporalSegmentType.TRANSITION

    # Frame 0: Hand detected
    f0 = seq.frames[0]
    assert f0.is_hand_detected is True
    assert f0.hand is not None
    assert len(f0.hand.landmarks) == 21
    assert f0.handedness == Handedness.RIGHT
    assert len(f0.feature_vector or ()) == 111

    # Frame 2: Hand missing
    f2 = seq.frames[2]
    assert f2.is_hand_detected is False
    assert f2.hand is None
    assert f2.feature_vector is None


def test_sequence_from_dict_monotonicity_failure() -> None:
    """Non-monotonic timestamps must fail validation during parsing."""
    raw = _build_valid_sequence_dict()
    # Invert timestamp of frame 1
    raw["frames"][1]["timestamp_ns"] = 500

    with pytest.raises(MonotonicityError):
        sequence_from_dict(raw)


def test_sequence_from_dict_malformed_frame_state() -> None:
    """Malformed frame_state string must raise TemporalValidationError."""
    raw = _build_valid_sequence_dict()
    raw["frames"][0]["frame_state"] = "CORRUPTED_OR_UNKNOWN_STATE"

    with pytest.raises(TemporalValidationError, match="Invalid frame_state"):
        sequence_from_dict(raw)


def test_local_temporal_dataset_adapter_io(tmp_path: Path) -> None:
    """Adapter must discover and read sequence JSON files from a directory."""
    seq1_dict = _build_valid_sequence_dict("seq_01")
    seq2_dict = _build_valid_sequence_dict("seq_02")
    seq2_dict["metadata"]["signer_id"] = "Signer02"

    file1 = tmp_path / "seq_01.json"
    file2 = tmp_path / "seq_02.json"

    with open(file1, "w", encoding="utf-8") as f:
        json.dump(seq1_dict, f)
    with open(file2, "w", encoding="utf-8") as f:
        json.dump(seq2_dict, f)

    adapter = LocalTemporalDatasetAdapter(tmp_path)
    metadata_list = adapter.list_sequences()
    assert len(metadata_list) == 2

    seq_ids = {m.sequence_id for m in metadata_list}
    assert seq_ids == {"seq_01", "seq_02"}

    seq1 = adapter.read_sequence("seq_01")
    assert seq1.metadata.sequence_id == "seq_01"
    assert seq1.metadata.signer_id == "Signer01"

    # Non-existent sequence raises KeyError
    with pytest.raises(KeyError):
        adapter.read_sequence("non_existent_seq")
