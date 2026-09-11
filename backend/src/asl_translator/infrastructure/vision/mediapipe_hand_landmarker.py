"""MediaPipe Tasks Vision adapter for hand landmark detection.

Implements HandLandmarkExtractorPort. This is the only module in the
project allowed to import `mediapipe` directly - production code
outside this module must depend only on the port interface, per the
project's architecture rules (docs/PROJECT_MASTER.md Section 4).

Verified against the current MediaPipe Tasks Vision Python API
(mp.tasks.vision.HandLandmarker / HandLandmarkerOptions on mediapipe
0.10.33) - not the legacy, deprecated `mp.solutions.hands` Solutions
API. Import paths and the exact exception types below were confirmed
by introspecting and exercising the real installed package, not
assumed from documentation alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.components.containers.category import Category
from mediapipe.tasks.python.components.containers.landmark import Landmark as MpLandmark
from mediapipe.tasks.python.components.containers.landmark import (
    NormalizedLandmark as MpNormalizedLandmark,
)
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarkerResult,
)
from mediapipe.tasks.python.vision import RunningMode as VisionRunningMode

from asl_translator.application.errors import HandDetectionFailedError, ModelLoadError
from asl_translator.domain.vision.errors import InvalidLandmarkDataError
from asl_translator.domain.vision.models import (
    DetectedHand,
    FrameMetadata,
    HandDetectionResult,
    Handedness,
    Landmark,
)
from asl_translator.domain.vision.validation import validate_handedness_label
from asl_translator.infrastructure.vision.frame_codec import decode_frame_to_rgb

# MediaPipe raises different exception types depending on *how* a model
# fails to load (confirmed empirically against the real package, not
# assumed): FileNotFoundError for a missing file, RuntimeError for a
# corrupt/unreadable archive, ValueError for invalid option values.
# All are translated to our own ModelLoadError so nothing MediaPipe-
# specific leaks past this adapter.
_MODEL_LOAD_EXCEPTIONS = (FileNotFoundError, RuntimeError, ValueError)


@dataclass(frozen=True, slots=True)
class MediaPipeHandLandmarkerConfig:
    """Configuration for the MediaPipe Hand Landmarker adapter.

    `model_path` is always caller-supplied (via application Settings) -
    never hard-coded here, per the project's Stage 2 requirements.
    """

    model_path: Path
    max_num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


class MediaPipeHandLandmarkerAdapter:
    """Detects hand landmarks in single encoded image frames.

    Uses MediaPipe's IMAGE running mode: each `extract()` call is
    treated as an independent image. This matches how frames arrive
    one at a time over the Stage 2 benchmark WebSocket (Part 8).
    VIDEO/LIVE_STREAM running modes (which track state *across*
    frames) are a later-stage decision - not assumed here, since
    Stage 2's transport benchmark (Part 7) hasn't concluded whether
    the backend will even be the one running MediaPipe in the final
    architecture.
    """

    def __init__(self, config: MediaPipeHandLandmarkerConfig) -> None:
        self._config = config
        self._landmarker = self._create_landmarker(config)

    @staticmethod
    def _create_landmarker(config: MediaPipeHandLandmarkerConfig) -> HandLandmarker:
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(config.model_path)),
            running_mode=VisionRunningMode.IMAGE,
            num_hands=config.max_num_hands,
            min_hand_detection_confidence=config.min_hand_detection_confidence,
            min_hand_presence_confidence=config.min_hand_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        try:
            return HandLandmarker.create_from_options(options)
        except _MODEL_LOAD_EXCEPTIONS as exc:
            raise ModelLoadError(
                f"failed to load hand landmarker model from {config.model_path}: {exc}"
            ) from exc

    def extract(self, frame_bytes: bytes) -> HandDetectionResult:
        # decode_frame_to_rgb raises FrameDecodingError itself (an
        # application error already), so no translation needed here.
        image = decode_frame_to_rgb(frame_bytes)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)

        try:
            result = self._landmarker.detect(mp_image)
        except RuntimeError as exc:
            raise HandDetectionFailedError(f"hand detection failed: {exc}") from exc

        return self._to_domain_result(result, image.shape[1], image.shape[0])

    @staticmethod
    def _to_domain_result(
        result: HandLandmarkerResult, width: int, height: int
    ) -> HandDetectionResult:
        world_landmarks_list = result.hand_world_landmarks or [None] * len(result.hand_landmarks)
        hands = tuple(
            MediaPipeHandLandmarkerAdapter._to_domain_hand(landmarks, handedness, world)
            for landmarks, handedness, world in zip(
                result.hand_landmarks, result.handedness, world_landmarks_list, strict=True
            )
        )
        metadata = FrameMetadata(width=width, height=height, timestamp_ms=0)
        return HandDetectionResult(hands=hands, frame_metadata=metadata)

    @staticmethod
    def _to_domain_hand(
        landmarks: list[MpNormalizedLandmark],
        handedness_categories: list[Category],
        world_landmarks: list[MpLandmark] | None,
    ) -> DetectedHand:
        top_category = handedness_categories[0]
        try:
            validate_handedness_label(top_category.category_name)
        except InvalidLandmarkDataError:
            handedness = Handedness.UNKNOWN
        else:
            handedness = Handedness(top_category.category_name)

        domain_landmarks = tuple(Landmark(lm.x, lm.y, lm.z) for lm in landmarks)
        domain_world = (
            tuple(Landmark(lm.x, lm.y, lm.z) for lm in world_landmarks)
            if world_landmarks is not None
            else None
        )
        return DetectedHand(
            landmarks=domain_landmarks,
            handedness=handedness,
            handedness_confidence=top_category.score,
            world_landmarks=domain_world,
        )

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> MediaPipeHandLandmarkerAdapter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
