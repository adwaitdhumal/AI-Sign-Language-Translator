"""Unit tests for Stage 4 M8 Dataset C controlled physical intake tool."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

import cv2
import numpy as np

from asl_translator.domain.temporal.errors import SignerSequestrationError
import backend.scripts.intake_dataset_c as intake


def _create_dummy_video(
    path: Path, width: int = 1280, height: int = 720, fps: float = 30.0, num_frames: int = 15
) -> Path:
    """Helper to generate a real, decodable test MP4 video using OpenCV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    for _ in range(num_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        out.write(frame)
    out.release()
    return path


class TestDatasetCIntake:
    """Test suite for Dataset C intake logic, validation, and governance enforcement."""

    def test_signer_d_sequestration_rejection(self) -> None:
        """Signer D or any alias must raise SignerSequestrationError immediately."""
        with pytest.raises(
            SignerSequestrationError,
            match="deterministic domain-level Signer D sequestration invariant",
        ):
            intake.validate_signer_id("D")

        with pytest.raises(SignerSequestrationError):
            intake.validate_signer_id("SignerD")

        with pytest.raises(SignerSequestrationError):
            intake.validate_signer_id("Signer_D")

        with pytest.raises(SignerSequestrationError):
            intake.validate_signer_id("C-SD")

    def test_signer_id_anonymization_validation(self) -> None:
        """Signer ID must follow anonymized C-Sxxx schema."""
        assert intake.validate_signer_id("C-S001") == "C-S001"
        assert intake.validate_signer_id("C-S008") == "C-S008"

        with pytest.raises(ValueError, match="Invalid signer ID"):
            intake.validate_signer_id("Alice")

        with pytest.raises(ValueError, match="Invalid signer ID"):
            intake.validate_signer_id("S1")

    def test_session_id_validation(self) -> None:
        """Session ID must follow SESxx schema."""
        assert intake.validate_session_id("SES01") == "SES01"
        assert intake.validate_session_id("ses02") == "SES02"

        with pytest.raises(ValueError, match="Invalid session ID"):
            intake.validate_session_id("Session1")

    def test_inspect_video_valid_file(self, tmp_path: Path) -> None:
        """Decodable MP4 file must yield correct resolution, FPS, and decodability."""
        video_path = _create_dummy_video(
            tmp_path / "test.mp4", width=1280, height=720, fps=30.0, num_frames=30
        )
        meta = intake.inspect_video_file(video_path)

        assert meta["decodable"] is True
        assert meta["width"] == 1280
        assert meta["height"] == 720
        assert meta["fps"] == pytest.approx(30.0, rel=1e-2)
        assert meta["total_frames"] == 30
        assert meta["file_size_bytes"] > 0
        assert meta["fps_target_compliant"] is True
        assert meta["resolution_target_compliant"] is True

    def test_inspect_video_empty_file_rejected(self, tmp_path: Path) -> None:
        """Empty (0-byte) file must be rejected."""
        empty_file = tmp_path / "empty.mp4"
        empty_file.write_bytes(b"")

        with pytest.raises(ValueError, match="empty"):
            intake.inspect_video_file(empty_file)

    def test_ingest_raw_clip_workflow(self, tmp_path: Path) -> None:
        """Ingesting a clip must copy raw file, compute real SHA-256, and update manifest."""
        source_video = _create_dummy_video(tmp_path / "source.mp4")
        dataset_root = tmp_path / "dataset_c"

        record = intake.ingest_raw_clip(
            source_path=source_video,
            signer_id="C-S001",
            session_id="SES01",
            category="continuous_words",
            notes="Initial test batch",
            dataset_root=dataset_root,
        )

        assert record["clip_id"] == "C-S001-SES01-CLIP001"
        assert record["signer_id"] == "C-S001"
        assert record["session_id"] == "SES01"
        assert record["repertoire_category"] == "continuous_words"
        assert record["annotation_status"] == "pending"
        assert record["qc_status"] == "candidate"
        assert record["admission_status"] == "pending"
        assert len(record["raw_sha256"]) == 64

        # Verify raw file exists in target location
        target_file = dataset_root / record["video_relative_path"]
        assert target_file.exists()
        assert target_file.stat().st_size == source_video.stat().st_size

        # Verify manifest written
        manifest_file = dataset_root / "manifests" / "dataset_c_manifest.json"
        assert manifest_file.exists()
        manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        assert manifest_data["total_clips"] == 1
        assert manifest_data["signers"] == ["C-S001"]
        assert manifest_data["sessions"] == ["C-S001-SES01"]
        assert manifest_data["admission_status"] == "PENDING_ADMISSION"
        assert len(manifest_data["clips"]) == 1

    def test_duplicate_content_ingestion_rejected(self, tmp_path: Path) -> None:
        """Attempting to ingest a duplicate video with identical SHA-256 must be rejected."""
        source_video = _create_dummy_video(tmp_path / "source1.mp4")
        dataset_root = tmp_path / "dataset_c"

        # Ingest first clip
        record1 = intake.ingest_raw_clip(
            source_path=source_video,
            signer_id="C-S001",
            session_id="SES01",
            category="continuous_words",
            dataset_root=dataset_root,
        )
        assert record1["clip_id"] == "C-S001-SES01-CLIP001"

        # Attempt to ingest duplicate content (e.g. separate file with identical bytes)
        duplicate_video = tmp_path / "source2_duplicate.mp4"
        duplicate_video.write_bytes(source_video.read_bytes())

        with pytest.raises(ValueError, match="Duplicate content detected.*C-S001-SES01-CLIP001"):
            intake.ingest_raw_clip(
                source_path=duplicate_video,
                signer_id="C-S001",
                session_id="SES01",
                category="repeated_signs",
                dataset_root=dataset_root,
            )

        # Confirm manifest total_clips remains 1
        manifest_file = dataset_root / "manifests" / "dataset_c_manifest.json"
        manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        assert manifest_data["total_clips"] == 1
        assert len(manifest_data["clips"]) == 1
