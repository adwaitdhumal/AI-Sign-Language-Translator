"""Tests for the MediaPipe Hand Landmarker adapter's error handling.

These exercise the REAL mediapipe package (not mocked) for the parts
that don't require a real .task model bundle - model loading failure
modes. A genuine end-to-end detection test (real model file, real
image, asserting on real landmarks) requires a model bundle that must
be downloaded separately (see MediaPipeHandLandmarkerConfig.model_path
and docs/PROJECT_MASTER.md's Known Limitations) - it is intentionally
not included here since this repository does not bundle model weights.
"""

import os
import tempfile
from pathlib import Path

import pytest

from asl_translator.application.errors import ModelLoadError
from asl_translator.infrastructure.vision.mediapipe_hand_landmarker import (
    MediaPipeHandLandmarkerAdapter,
    MediaPipeHandLandmarkerConfig,
)


def test_missing_model_file_raises_model_load_error() -> None:
    config = MediaPipeHandLandmarkerConfig(model_path=Path("/nonexistent/hand_landmarker.task"))

    with pytest.raises(ModelLoadError):
        MediaPipeHandLandmarkerAdapter(config)


def test_corrupt_model_file_raises_model_load_error() -> None:
    with tempfile.NamedTemporaryFile(suffix=".task", delete=False) as handle:
        handle.write(b"not a real tflite/task model bundle")
        corrupt_path = Path(handle.name)

    try:
        config = MediaPipeHandLandmarkerConfig(model_path=corrupt_path)
        with pytest.raises(ModelLoadError):
            MediaPipeHandLandmarkerAdapter(config)
    finally:
        os.unlink(corrupt_path)


def test_model_load_error_does_not_leak_mediapipe_exception_type() -> None:
    config = MediaPipeHandLandmarkerConfig(model_path=Path("/nonexistent/model.task"))

    try:
        MediaPipeHandLandmarkerAdapter(config)
        pytest.fail("expected ModelLoadError")
    except ModelLoadError:
        pass
    except Exception as exc:  # noqa: BLE001 - intentional: prove no other type leaks
        pytest.fail(f"a non-ModelLoadError exception leaked past the adapter: {type(exc).__name__}")
