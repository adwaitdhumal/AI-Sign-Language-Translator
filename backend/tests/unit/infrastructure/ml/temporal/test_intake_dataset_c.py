"""Unit tests for Stage 4 M8 Dataset C controlled physical intake tool."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import pytest

import cv2
import numpy as np

from asl_translator.domain.temporal.errors import SignerSequestrationError
from asl_translator.domain.vision.models import (
    DetectedHand,
    FrameMetadata,
    HandDetectionResult,
    Handedness,
)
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


class FakeVideoCapture:
    """Mock OpenCV VideoCapture for headless preflight unit testing."""

    def __init__(
        self,
        is_opened: bool = True,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        frames: list[np.ndarray] | None = None,
    ) -> None:
        self._opened = is_opened
        self._props: dict[int, float] = {
            cv2.CAP_PROP_FRAME_WIDTH: float(width),
            cv2.CAP_PROP_FRAME_HEIGHT: float(height),
            cv2.CAP_PROP_FPS: float(fps),
        }
        self._frames = (
            frames if frames is not None else [np.zeros((height, width, 3), dtype=np.uint8)] * 10
        )
        self._idx = 0
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop: int, val: float) -> bool:
        self._props[prop] = val
        return True

    def get(self, prop: int) -> float:
        return float(self._props.get(prop, 0.0))

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened or self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame

    def release(self) -> None:
        self._opened = False
        self.released = True


class FakeHandLandmarker:
    """Mock MediaPipe hand landmarker for deterministic detector unit testing."""

    def __init__(
        self,
        detected: bool = False,
        score: float = 0.95,
        scores: list[float] | None = None,
    ) -> None:
        self.detected = detected
        self.score = score
        self.scores = scores

    def extract(self, frame_bytes: bytes) -> Any:
        class _Handedness:
            def __init__(self, score: float) -> None:
                self.label = "Right"
                self.score = score

        class _Hand:
            def __init__(self, score: float) -> None:
                self.handedness = _Handedness(score)
                self.handedness_confidence = score

        class _Result:
            def __init__(self, hands: list[_Hand]) -> None:
                self.hands = hands

        if self.detected:
            if self.scores is not None:
                return _Result([_Hand(s) for s in self.scores])
            return _Result([_Hand(self.score)])
        return _Result([])


class TestFramingPreflight:
    """Unit tests for Stage 4 M8 capture framing and hand visibility preflight gate."""

    def test_camera_failure_preflight_fails(self) -> None:
        """When camera cannot open, preflight must fail and report camera failure."""
        cap = FakeVideoCapture(is_opened=False)
        result = intake.run_framing_preflight(cap_override=cap)

        assert result.camera_opened is False
        assert result.ready is False
        assert "Cannot open camera device" in result.status_message

    def test_frame_acquisition_failure_preflight_fails(self) -> None:
        """When camera is open but cannot return frames, preflight must fail."""
        cap = FakeVideoCapture(is_opened=True, frames=[])
        result = intake.run_framing_preflight(cap_override=cap)

        assert result.camera_opened is True
        assert result.frames_sampled == 0
        assert result.hand_detected is False
        assert result.ready is False

    def test_no_hand_detected_preflight_blocks_recording(self) -> None:
        """When no hands are detected in sampled frames, preflight must block ready state."""
        cap = FakeVideoCapture(is_opened=True)
        detector = FakeHandLandmarker(detected=False)
        result = intake.run_framing_preflight(
            cap_override=cap,
            landmarker_adapter=detector,
            confirmation_callback=lambda: True,
        )

        assert result.camera_opened is True
        assert result.hand_detected is False
        assert result.hands_detected_count == 0
        assert result.ready is False
        assert "No hand detected" in result.status_message

    def test_hand_detected_diagnostic_state_reported(self) -> None:
        """When hand is detected, diagnostic state must report hand presence and confidence."""
        cap = FakeVideoCapture(is_opened=True)
        detector = FakeHandLandmarker(detected=True, score=0.92)
        result = intake.run_framing_preflight(
            cap_override=cap,
            landmarker_adapter=detector,
            confirmation_callback=lambda: False,
        )

        assert result.camera_opened is True
        assert result.hand_detected is True
        assert result.hands_detected_count > 0
        assert result.mean_confidence == pytest.approx(0.92, rel=1e-2)

    def test_operator_confirmation_enables_recording(self) -> None:
        """When hand is detected and operator confirms, preflight must succeed."""
        cap = FakeVideoCapture(is_opened=True)
        detector = FakeHandLandmarker(detected=True, score=0.95)
        result = intake.run_framing_preflight(
            cap_override=cap,
            landmarker_adapter=detector,
            confirmation_callback=lambda: True,
        )

        assert result.ready is True
        assert result.operator_confirmed is True
        assert "SUCCESS" in result.status_message

    def test_operator_cancellation_blocks_recording(self) -> None:
        """When hand is detected but operator cancels, preflight must block recording."""
        cap = FakeVideoCapture(is_opened=True)
        detector = FakeHandLandmarker(detected=True, score=0.95)
        result = intake.run_framing_preflight(
            cap_override=cap,
            landmarker_adapter=detector,
            confirmation_callback=lambda: False,
        )

        assert result.ready is False
        assert result.operator_confirmed is False
        assert "CANCELLED" in result.status_message

    def test_actual_resolution_and_fps_reported(self) -> None:
        """Preflight must report actual camera resolution and FPS rather than hard-coded values."""
        cap = FakeVideoCapture(is_opened=True, width=1920, height=1080, fps=60.0)
        detector = FakeHandLandmarker(detected=True)
        result = intake.run_framing_preflight(
            cap_override=cap,
            landmarker_adapter=detector,
            confirmation_callback=lambda: True,
        )

        assert result.actual_width == 1920
        assert result.actual_height == 1080
        assert result.actual_fps == 60.0

    def test_recording_boundary_protected_on_failed_preflight(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When preflight fails (e.g. no hand), record_camera_clip must NOT be invoked."""
        record_called = False

        def mock_record_camera_clip(*args: Any, **kwargs: Any) -> Path:
            nonlocal record_called
            record_called = True
            return Path("dummy.mp4")

        def mock_preflight(*args: Any, **kwargs: Any) -> intake.FramingPreflightResult:
            return intake.FramingPreflightResult(
                camera_opened=True,
                actual_width=1280,
                actual_height=720,
                actual_fps=30.0,
                frames_sampled=5,
                hands_detected_count=0,
                hand_detected=False,
                mean_confidence=0.0,
                operator_confirmed=False,
                ready=False,
                status_message="Preflight BLOCKED: No hand detected.",
            )

        monkeypatch.setattr(intake, "record_camera_clip", mock_record_camera_clip)
        monkeypatch.setattr(intake, "run_framing_preflight", mock_preflight)
        monkeypatch.setattr(
            "sys.argv",
            [
                "intake",
                "--record",
                "--signer",
                "C-S001",
                "--session",
                "SES01",
                "--confirm-framing",
            ],
        )

        exit_code = intake.main()
        assert exit_code == 1
        assert record_called is False

    def test_recording_boundary_protected_on_cancelled_preflight(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When preflight is cancelled by operator, record_camera_clip must NOT be invoked."""
        record_called = False

        def mock_record_camera_clip(*args: Any, **kwargs: Any) -> Path:
            nonlocal record_called
            record_called = True
            return Path("dummy.mp4")

        def mock_preflight(*args: Any, **kwargs: Any) -> intake.FramingPreflightResult:
            return intake.FramingPreflightResult(
                camera_opened=True,
                actual_width=1280,
                actual_height=720,
                actual_fps=30.0,
                frames_sampled=5,
                hands_detected_count=5,
                hand_detected=True,
                mean_confidence=0.95,
                operator_confirmed=False,
                ready=False,
                status_message="Preflight CANCELLED.",
            )

        monkeypatch.setattr(intake, "record_camera_clip", mock_record_camera_clip)
        monkeypatch.setattr(intake, "run_framing_preflight", mock_preflight)
        monkeypatch.setattr(
            "sys.argv",
            [
                "intake",
                "--record",
                "--signer",
                "C-S001",
                "--session",
                "SES01",
                "--cancel-framing",
            ],
        )

        exit_code = intake.main()
        assert exit_code == 1
        assert record_called is False

    def test_preflight_valid_hand_confidence_calculation(self) -> None:
        """Case 1: A detected hand with handedness_confidence must contribute to confidence."""
        cap = FakeVideoCapture(is_opened=True)
        detector = FakeHandLandmarker(detected=True, score=0.87)
        frames_sampled, hands_count, mean_conf = intake.sample_framing_detector(
            cap=cap,
            num_samples=5,
            landmarker_adapter=detector,
        )
        assert frames_sampled == 5
        assert hands_count == 5
        assert mean_conf == pytest.approx(0.87, rel=1e-3)

    def test_preflight_multiple_hands_confidence_aggregation(self) -> None:
        """Case 2: Multiple valid hands must produce the expected confidence aggregation."""
        cap = FakeVideoCapture(is_opened=True)
        detector = FakeHandLandmarker(detected=True, scores=[0.90, 0.80])
        frames_sampled, hands_count, mean_conf = intake.sample_framing_detector(
            cap=cap,
            num_samples=5,
            landmarker_adapter=detector,
        )
        assert frames_sampled == 5
        assert hands_count == 5
        # 5 frames * 2 hands = 10 confidences total; mean is (5*0.90 + 5*0.80)/10 = 0.85
        assert mean_conf == pytest.approx(0.85, rel=1e-3)

    def test_preflight_no_hands_detected(self) -> None:
        """Case 3: No hands detected must yield hands_detected_count = 0."""
        cap = FakeVideoCapture(is_opened=True)
        detector = FakeHandLandmarker(detected=False)
        frames_sampled, hands_count, mean_conf = intake.sample_framing_detector(
            cap=cap,
            num_samples=5,
            landmarker_adapter=detector,
        )
        assert frames_sampled == 5
        assert hands_count == 0
        assert mean_conf == 0.0

        result = intake.run_framing_preflight(
            cap_override=cap,
            landmarker_adapter=detector,
            confirmation_callback=lambda: True,
        )
        assert result.hands_detected_count == 0
        assert result.hand_detected is False
        assert result.mean_confidence == 0.0
        assert result.ready is False

    def test_preflight_confidence_reporting_with_domain_detected_hand(self) -> None:
        """Case 4: Real domain DetectedHand objects must report real confidence and not 0.00."""

        class DomainHandLandmarker:
            def extract(self, frame_bytes: bytes) -> Any:
                hand = DetectedHand(
                    landmarks=(),
                    handedness=Handedness.RIGHT,
                    handedness_confidence=0.91,
                )
                metadata = FrameMetadata(width=1280, height=720, timestamp_ms=0)
                return HandDetectionResult(hands=(hand,), frame_metadata=metadata)

        cap = FakeVideoCapture(is_opened=True)
        detector = DomainHandLandmarker()
        result = intake.run_framing_preflight(
            cap_override=cap,
            landmarker_adapter=detector,
            confirmation_callback=lambda: True,
        )
        assert result.hand_detected is True
        assert result.hands_detected_count == 5
        assert result.mean_confidence == pytest.approx(0.91, rel=1e-3)
        assert result.mean_confidence > 0.0
        assert result.ready is True
