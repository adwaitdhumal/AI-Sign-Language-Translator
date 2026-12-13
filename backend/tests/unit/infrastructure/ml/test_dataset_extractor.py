"""Unit tests for offline dataset landmark extractor and Parquet storage."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image

from asl_translator.domain.vision.models import (
    DetectedHand,
    FrameMetadata,
    HandDetectionResult,
    Handedness,
    Landmark,
    NormalizedHand,
    NormalizedLandmark,
)
from asl_translator.infrastructure.ml.dataset import (
    ALL_SCHEMA_COLUMNS,
    load_dataset,
    load_dataset_from_parquet,
)
from asl_translator.infrastructure.ml.dataset_extractor import (
    DatasetLandmarkExtractor,
    ExtractedMetadata,
    ExtractionRecord,
    ExtractionSummary,
    export_records_to_parquet,
    load_records_from_parquet,
    pad_image_to_square,
    parse_archive_member_path,
    validate_normalized_invariants,
)
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    EXPECTED_LANDMARK_COUNT,
    GeometricFeatureExtractor,
)


def _make_dummy_image_bytes(
    width: int = 100, height: int = 120, color: tuple[int, int, int] = (200, 100, 50)
) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_dummy_normalized_hand(
    wrist: tuple[float, float, float] = (0.0, 0.0, 0.0),
    middle_mcp: tuple[float, float, float] = (0.0, 1.0, 0.0),
    handedness: Handedness = Handedness.RIGHT,
) -> NormalizedHand:
    landmarks: list[NormalizedLandmark] = []
    for i in range(EXPECTED_LANDMARK_COUNT):
        if i == 0:
            landmarks.append(NormalizedLandmark(x=wrist[0], y=wrist[1], z=wrist[2]))
        elif i == 9:
            landmarks.append(NormalizedLandmark(x=middle_mcp[0], y=middle_mcp[1], z=middle_mcp[2]))
        else:
            landmarks.append(NormalizedLandmark(x=float(i) * 0.05, y=float(i) * 0.04, z=0.01))
    return NormalizedHand(landmarks=tuple(landmarks), handedness=handedness)


def _make_dummy_detected_hand(
    wrist: tuple[float, float, float] = (0.5, 0.5, 0.0),
    middle_mcp: tuple[float, float, float] = (0.5, 0.3, 0.0),
    handedness: Handedness = Handedness.RIGHT,
) -> DetectedHand:
    landmarks: list[Landmark] = []
    for i in range(EXPECTED_LANDMARK_COUNT):
        if i == 0:
            landmarks.append(Landmark(x=wrist[0], y=wrist[1], z=wrist[2]))
        elif i == 9:
            landmarks.append(Landmark(x=middle_mcp[0], y=middle_mcp[1], z=middle_mcp[2]))
        else:
            landmarks.append(Landmark(x=0.5 + float(i) * 0.01, y=0.5 + float(i) * 0.01, z=0.0))
    return DetectedHand(
        landmarks=tuple(landmarks),
        handedness=handedness,
        handedness_confidence=0.99,
    )


# --- 1-3. Path Parsing & Metadata Extraction Tests ---


def test_parse_archive_member_path_valid() -> None:
    meta = parse_archive_member_path("dataset5/A/a/color_0_0001.png")
    assert meta is not None
    assert meta.signer_id == "A"
    assert meta.label == "A"
    assert meta.sample_id == "A_A_color_0_0001"

    meta2 = parse_archive_member_path("B/k/color_1_0234.png")
    assert meta2 is not None
    assert meta2.signer_id == "B"
    assert meta2.label == "K"
    assert meta2.sample_id == "B_K_color_1_0234"

    meta3 = parse_archive_member_path("dataset5\\E\\y\\color_2_0500.png")
    assert meta3 is not None
    assert meta3.signer_id == "E"
    assert meta3.label == "Y"
    assert meta3.sample_id == "E_Y_color_2_0500"


def test_parse_archive_member_path_rejects_non_color() -> None:
    assert parse_archive_member_path("dataset5/A/a/depth_0_0001.png") is None
    assert parse_archive_member_path("dataset5/A/a/ir_0_0001.png") is None


def test_parse_archive_member_path_rejects_dynamic_and_invalid_letters() -> None:
    # Dynamic letters J and Z must be excluded
    assert parse_archive_member_path("dataset5/A/j/color_0_0001.png") is None
    assert parse_archive_member_path("dataset5/A/z/color_0_0001.png") is None
    assert parse_archive_member_path("dataset5/A/1/color_0_0001.png") is None
    assert parse_archive_member_path("dataset5/A/special/color_0_0001.png") is None


def test_parse_archive_member_path_rejects_invalid_signer() -> None:
    assert parse_archive_member_path("dataset5/Z/a/color_0_0001.png") is None
    assert parse_archive_member_path("unknown/a/color_0_0001.png") is None


def test_parse_archive_member_path_rejects_malformed_paths() -> None:
    assert parse_archive_member_path("dataset5/A/color_0_0001.png") is None
    assert parse_archive_member_path("color_0_0001.png") is None
    assert parse_archive_member_path("dataset5/A/a/color_0_0001.txt") is None
    assert parse_archive_member_path("") is None


# --- 4. Image Padding Tests ---


def test_pad_image_to_square() -> None:
    raw = _make_dummy_image_bytes(width=88, height=124)
    padded = pad_image_to_square(raw, target_size=256)
    img = Image.open(io.BytesIO(padded))
    assert img.size == (256, 256)
    # Check that top-left corner is black padding
    assert img.getpixel((0, 0)) == (0, 0, 0)
    # Check that center is non-black (from dummy image)
    assert img.getpixel((128, 128)) == (200, 100, 50)


def test_pad_image_to_square_large_image() -> None:
    raw = _make_dummy_image_bytes(width=400, height=300)
    padded = pad_image_to_square(raw, target_size=256)
    img = Image.open(io.BytesIO(padded))
    assert img.size == (256, 256)


def test_pad_image_to_square_invalid_bytes() -> None:
    with pytest.raises(ValueError, match="Failed to decode image bytes"):
        pad_image_to_square(b"not an image")


# --- 6. Normalization Invariants Validation Tests ---


def test_validate_normalized_invariants_valid() -> None:
    hand = _make_dummy_normalized_hand(wrist=(0.0, 0.0, 0.0), middle_mcp=(0.0, 1.0, 0.0))
    validate_normalized_invariants(hand)  # Should not raise


def test_validate_normalized_invariants_fails_on_wrist_offset() -> None:
    hand = _make_dummy_normalized_hand(wrist=(0.05, 0.0, 0.0), middle_mcp=(0.05, 1.0, 0.0))
    with pytest.raises(ValueError, match="Wrist landmark is not at origin"):
        validate_normalized_invariants(hand)


def test_validate_normalized_invariants_fails_on_scale_offset() -> None:
    hand = _make_dummy_normalized_hand(wrist=(0.0, 0.0, 0.0), middle_mcp=(0.0, 1.25, 0.0))
    with pytest.raises(ValueError, match="Middle MCP scale distance is"):
        validate_normalized_invariants(hand)


def test_validate_normalized_invariants_fails_on_non_finite_or_count() -> None:
    # Non-finite coordinate
    lms = list(_make_dummy_normalized_hand().landmarks)
    lms[3] = NormalizedLandmark(x=float("nan"), y=0.0, z=0.0)
    with pytest.raises(ValueError, match="contains non-finite coordinate"):
        validate_normalized_invariants(
            NormalizedHand(landmarks=tuple(lms), handedness=Handedness.RIGHT)
        )

    # Incorrect count
    with pytest.raises(ValueError, match="Expected 21 landmarks"):
        validate_normalized_invariants(
            NormalizedHand(landmarks=tuple(lms[:20]), handedness=Handedness.RIGHT)
        )


# --- 7-8. Detection Failure & Duplicate Sample Handling Tests ---


def test_detection_failure_handling_and_summary() -> None:
    mock_adapter = MagicMock()
    # Return empty hands list
    mock_adapter.extract.return_value = HandDetectionResult(
        hands=(),
        frame_metadata=FrameMetadata(width=256, height=256, timestamp_ms=0),
    )

    extractor = DatasetLandmarkExtractor(mock_adapter, target_size=256)
    img_bytes = _make_dummy_image_bytes(80, 80)
    items = [
        (ExtractedMetadata("A_A_color_1", "A", "A", "path1"), img_bytes),
        (ExtractedMetadata("A_A_color_2", "A", "A", "path2"), img_bytes),
    ]

    records, summary = extractor.process_stream(items)
    assert len(records) == 0
    assert summary.images_processed == 2
    assert summary.successful_detections == 0
    assert summary.failed_detections == 2
    assert summary.detection_rate == 0.0
    assert summary.failure_reasons["NO_HAND_DETECTED"] == 2


def test_duplicate_sample_handling() -> None:
    mock_adapter = MagicMock()
    detected_hand = _make_dummy_detected_hand()
    mock_adapter.extract.return_value = HandDetectionResult(
        hands=(detected_hand,),
        frame_metadata=FrameMetadata(width=256, height=256, timestamp_ms=0),
    )

    extractor = DatasetLandmarkExtractor(mock_adapter, target_size=256)
    img_bytes = _make_dummy_image_bytes(80, 80)
    # Feed the same sample_id twice
    items = [
        (ExtractedMetadata("A_A_color_dup", "A", "A", "path1"), img_bytes),
        (ExtractedMetadata("A_A_color_dup", "A", "A", "path2"), img_bytes),
    ]

    records, summary = extractor.process_stream(items)
    assert len(records) == 1
    assert summary.successful_detections == 1
    assert summary.failure_reasons["DUPLICATE_SAMPLE_ID"] == 1


# --- 9-10. Output Schema & Parquet Integration Tests ---


def test_export_and_read_parquet_schema(tmp_path: Path) -> None:
    hand1 = _make_dummy_normalized_hand()
    hand2 = _make_dummy_normalized_hand()

    records = [
        ExtractionRecord(
            sample_id="A_A_001",
            signer_id="A",
            label="A",
            handedness="Right",
            landmarks=hand1.landmarks,
        ),
        ExtractionRecord(
            sample_id="B_B_002",
            signer_id="B",
            label="B",
            handedness="Left",
            landmarks=hand2.landmarks,
        ),
    ]

    out_file = tmp_path / "test_landmarks.parquet"
    export_records_to_parquet(records, out_file)
    assert out_file.is_file()

    # Read with pyarrow
    table = pq.read_table(str(out_file))
    assert table.num_rows == 2
    assert table.column_names == list(ALL_SCHEMA_COLUMNS)

    # Ingest using dataset.py
    feature_extractor = GeometricFeatureExtractor()
    X, y, signers, summary = load_dataset_from_parquet(out_file, feature_extractor)
    assert X.shape == (2, 107)
    assert list(y) == ["A", "B"]
    assert list(signers) == ["A", "B"]
    assert summary.total_samples == 2

    # Test load_dataset router
    X2, y2, signers2, summary2 = load_dataset(out_file, feature_extractor)
    assert X2.shape == (2, 107)
    assert np.allclose(X, X2)


def test_deterministic_summary_dict() -> None:
    summary = ExtractionSummary(
        total_color_images_discovered=10,
        images_processed=8,
        successful_detections=6,
        failed_detections=2,
        normalization_failures=0,
    )
    summary.samples_per_class["A"] = 3
    summary.samples_per_class["B"] = 3
    summary.samples_per_signer["A"] = 6
    summary.handedness_counts["Right"] = 6
    summary.compute_metrics()

    d = summary.to_dict()
    assert d["detection_rate"] == 0.75
    assert d["successful_detections"] == 6
    assert d["failed_detections"] == 2
    assert d["samples_per_class"] == {"A": 3, "B": 3}
    assert d["samples_per_signer"] == {"A": 6}


def test_load_records_from_parquet_roundtrip(tmp_path: Path) -> None:
    hand1 = _make_dummy_normalized_hand(wrist=(0.0, 0.0, 0.0), middle_mcp=(0.0, 1.0, 0.0))
    hand2 = _make_dummy_normalized_hand(wrist=(0.0, 0.0, 0.0), middle_mcp=(0.0, 1.0, 0.0))

    original_records = [
        ExtractionRecord("A_A_001", "A", "A", "Right", hand1.landmarks),
        ExtractionRecord("B_B_002", "B", "B", "Left", hand2.landmarks),
    ]

    parquet_file = tmp_path / "roundtrip.parquet"
    export_records_to_parquet(original_records, parquet_file)

    loaded_records = load_records_from_parquet(parquet_file)
    assert len(loaded_records) == 2
    assert loaded_records[0].sample_id == "A_A_001"
    assert loaded_records[0].signer_id == "A"
    assert loaded_records[0].label == "A"
    assert loaded_records[0].handedness == "Right"
    assert len(loaded_records[0].landmarks) == 21
    assert loaded_records[0].landmarks[0].x == pytest.approx(0.0)
    assert loaded_records[0].landmarks[9].y == pytest.approx(1.0)


def test_process_stream_checkpointing(tmp_path: Path) -> None:
    mock_adapter = MagicMock()
    mock_adapter.extract.return_value = HandDetectionResult(
        hands=(_make_dummy_detected_hand(),),
        frame_metadata=FrameMetadata(width=256, height=256, timestamp_ms=0),
    )

    extractor = DatasetLandmarkExtractor(mock_adapter, target_size=256)
    img_bytes = _make_dummy_image_bytes(80, 80)
    checkpoint_file = tmp_path / "checkpoint.parquet"

    items = [
        (ExtractedMetadata(f"A_A_color_{i}", "A", "A", f"path{i}"), img_bytes) for i in range(5)
    ]

    # Process with checkpoint_interval = 2
    records, summary = extractor.process_stream(
        items,
        checkpoint_path=checkpoint_file,
        checkpoint_interval=2,
    )
    assert len(records) == 5
    assert checkpoint_file.is_file()

    # Now resume with existing records in checkpoint
    initial = load_records_from_parquet(checkpoint_file)
    assert len(initial) == 5

    # Run again with a 6th item
    items2 = [
        (ExtractedMetadata(f"A_A_color_{i}", "A", "A", f"path{i}"), img_bytes) for i in range(6)
    ]
    records2, summary2 = extractor.process_stream(
        items2,
        checkpoint_path=checkpoint_file,
        checkpoint_interval=2,
        initial_records=initial,
    )
    assert len(records2) == 6
    # 5 skipped because already extracted in checkpoint (not duplicates)
    assert summary2.duplicate_sample_ids == 0
    assert summary2.images_processed == 6
    assert summary2.successful_detections == 6
