"""Integration tests for real MediaPipe Hand Landmarker adapter.

Tests end-to-end extraction using the downloaded hand_landmarker.task model.
If the model file is not found, these tests are skipped gracefully.
"""

from __future__ import annotations

from collections.abc import Generator

import cv2
import numpy as np
import pytest

from asl_translator.application.services.extract_hand_landmarks import ExtractHandLandmarksUseCase
from asl_translator.config import get_settings
from asl_translator.domain.vision.models import HandDetectionResult
from asl_translator.infrastructure.vision.mediapipe_hand_landmarker import (
    MediaPipeHandLandmarkerAdapter,
    MediaPipeHandLandmarkerConfig,
)


@pytest.fixture
def real_landmarker_adapter() -> Generator[MediaPipeHandLandmarkerAdapter, None, None]:
    settings = get_settings()
    if not settings.hand_landmarker_model_path.exists():
        pytest.skip(
            f"MediaPipe model file not found at {settings.hand_landmarker_model_path}; "
            "skipping real integration test"
        )

    config = MediaPipeHandLandmarkerConfig(
        model_path=settings.hand_landmarker_model_path,
        max_num_hands=settings.hand_landmarker_max_num_hands,
        min_hand_detection_confidence=settings.hand_landmarker_min_detection_confidence,
        min_hand_presence_confidence=settings.hand_landmarker_min_presence_confidence,
        min_tracking_confidence=settings.hand_landmarker_min_tracking_confidence,
    )
    adapter = MediaPipeHandLandmarkerAdapter(config)
    yield adapter
    adapter.close()


def test_real_mediapipe_adapter_loads_and_processes_blank_frame(
    real_landmarker_adapter: MediaPipeHandLandmarkerAdapter,
) -> None:
    blank_img = np.zeros((480, 640, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", blank_img)
    assert ok
    frame_bytes = encoded.tobytes()

    result = real_landmarker_adapter.extract(frame_bytes)

    assert isinstance(result, HandDetectionResult)
    assert result.frame_metadata.width == 640
    assert result.frame_metadata.height == 480
    assert result.hands == ()


def test_real_mediapipe_use_case_execution(
    real_landmarker_adapter: MediaPipeHandLandmarkerAdapter,
) -> None:
    blank_img = np.zeros((480, 640, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", blank_img)
    assert ok
    frame_bytes = encoded.tobytes()

    use_case = ExtractHandLandmarksUseCase(real_landmarker_adapter)
    extraction_result = use_case.execute(frame_bytes)

    assert extraction_result.detection.frame_metadata.width == 640
    assert extraction_result.detection.frame_metadata.height == 480
    assert extraction_result.detection.hands == ()
    assert extraction_result.normalized_hands == ()
