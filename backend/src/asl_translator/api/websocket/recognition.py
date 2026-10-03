"""Stage 3 static sign and fingerspelling recognition WebSocket endpoint.

Streams hand landmark frames, runs geometric feature extraction and classification,
and returns structured sign predictions.

Adheres strictly to the Stage 3 error handling contract:
- Model load / compatibility failures close socket with code 1011 & ErrorMessage.
- Per-frame landmark/feature/inference errors return ErrorMessage and keep socket open.
- Low confidence or ambiguous predictions return RecognitionResultMessage with
  is_confident=False and explicit unconfident_reason.
"""

from __future__ import annotations

import contextlib
import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from asl_translator.api.schemas.recognition_ws import (
    ErrorMessage,
    RecognitionLandmarksMessage,
    RecognitionResultMessage,
    SignPredictionSchema,
)
from asl_translator.application.errors import (
    ApplicationError,
    IncompatibleModelError,
    InferenceError,
    ModelLoadError,
)
from asl_translator.application.services.recognize_sign import RecognizeSignUseCase
from asl_translator.config import Settings, get_settings
from asl_translator.domain.recognition.errors import InvalidFeatureVectorError
from asl_translator.domain.vision.errors import InvalidLandmarkDataError
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.ml.geometric_feature_extractor import GeometricFeatureExtractor
from asl_translator.infrastructure.ml.sklearn_sign_classifier import SklearnSignClassifierAdapter

router = APIRouter(tags=["recognition"])


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def _parse_handedness(raw: str) -> Handedness:
    r = raw.strip().lower()
    if r == "left":
        return Handedness.LEFT
    if r == "right":
        return Handedness.RIGHT
    return Handedness.UNKNOWN


@router.websocket("/ws/recognition")
async def recognition_websocket(
    websocket: WebSocket,
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """Real-time sign recognition WebSocket streaming endpoint."""
    await websocket.accept()

    try:
        classifier = SklearnSignClassifierAdapter(
            model_path=settings.recognition_model_path,
            min_confidence=settings.recognition_min_confidence,
            min_margin=settings.recognition_min_margin,
        )
    except (ModelLoadError, IncompatibleModelError) as exc:
        await websocket.send_json(ErrorMessage(message=str(exc)).model_dump())
        await websocket.close(code=1011, reason="model unavailable")
        return

    feature_extractor = GeometricFeatureExtractor()
    use_case = RecognizeSignUseCase(feature_extractor, classifier)

    with contextlib.suppress(WebSocketDisconnect):
        await _handle_messages(websocket, use_case)


async def _handle_messages(websocket: WebSocket, use_case: RecognizeSignUseCase) -> None:
    while True:
        envelope = await websocket.receive_json()
        message_type = envelope.get("type")

        if message_type == "recognition_landmarks":
            await _handle_landmarks_message(websocket, use_case, envelope)
        else:
            await websocket.send_json(
                ErrorMessage(
                    seq=envelope.get("seq"),
                    message=f"unrecognized message type: {message_type!r}",
                ).model_dump()
            )


async def _handle_landmarks_message(
    websocket: WebSocket,
    use_case: RecognizeSignUseCase,
    envelope: dict[str, Any],
) -> None:
    try:
        message = RecognitionLandmarksMessage.model_validate(envelope)
    except ValidationError as exc:
        await websocket.send_json(
            ErrorMessage(
                seq=envelope.get("seq"),
                message=f"invalid recognition landmarks message: {exc}",
            ).model_dump()
        )
        return

    received_at = _now_ms()
    t0 = time.perf_counter_ns()

    normalized_hands: list[NormalizedHand] = []
    for hand_payload in message.hands:
        handedness = _parse_handedness(hand_payload.handedness)
        landmarks = tuple(NormalizedLandmark(x=p.x, y=p.y, z=p.z) for p in hand_payload.landmarks)
        normalized_hands.append(NormalizedHand(landmarks=landmarks, handedness=handedness))

    try:
        domain_result = use_case.execute(normalized_hands, timestamp_ms=message.client_sent_at_ms)
    except (
        InvalidLandmarkDataError,
        InvalidFeatureVectorError,
        InferenceError,
        ApplicationError,
    ) as exc:
        await websocket.send_json(
            ErrorMessage(
                seq=message.seq,
                message=f"recognition processing failed: {exc}",
            ).model_dump()
        )
        return

    t1 = time.perf_counter_ns()
    processed_at = _now_ms()
    processing_ms = (t1 - t0) / 1_000_000.0

    predictions_schema = [
        SignPredictionSchema(
            label=p.label,
            confidence=p.confidence,
            is_confident=p.is_confident,
            top_probabilities=p.top_probabilities,
            unconfident_reason=p.unconfident_reason,
        )
        for p in domain_result.predictions
    ]

    primary_schema = predictions_schema[0] if predictions_schema else None

    response = RecognitionResultMessage(
        seq=message.seq,
        client_sent_at_ms=message.client_sent_at_ms,
        server_received_at_ms=received_at,
        server_processed_at_ms=processed_at,
        processing_ms=processing_ms,
        predictions=predictions_schema,
        primary_prediction=primary_schema,
        is_confident=domain_result.is_confident,
    )

    await websocket.send_json(response.model_dump())
