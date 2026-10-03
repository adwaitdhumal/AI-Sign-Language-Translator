"""Stage 5.1 real-time translation session WebSocket endpoint (/ws/live).

Provides an isolated translation session for each connected client, coordinating
feature extraction, classification, Stage 4 temporal decoding, segmentation,
and natural language translation with per-client state encapsulation.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from asl_translator.api.schemas.live_ws import (
    DecodedSignSchema,
    LiveErrorMessage,
    LivePingMessage,
    LivePongResponse,
    LiveSessionControlAck,
    LiveSessionControlMessage,
    LiveStateResponse,
    LiveStreamInputMessage,
    SignPredictionSchema,
)
from asl_translator.application.errors import (
    ApplicationError,
    IncompatibleModelError,
    InferenceError,
    ModelLoadError,
)
from asl_translator.application.services.live_session import (
    LiveTranslationSession,
    SessionFrameResult,
)
from asl_translator.config import Settings, get_settings
from asl_translator.domain.recognition.errors import InvalidFeatureVectorError
from asl_translator.domain.vision.errors import InvalidLandmarkDataError
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.ml.geometric_feature_extractor import GeometricFeatureExtractor
from asl_translator.infrastructure.ml.sklearn_sign_classifier import SklearnSignClassifierAdapter
from asl_translator.infrastructure.translation.rule_based_adapter import (
    RuleBasedTranslationAdapter,
)

router = APIRouter(tags=["live"])


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def _parse_handedness(raw: str) -> Handedness:
    r = raw.strip().lower()
    if r == "left":
        return Handedness.LEFT
    if r == "right":
        return Handedness.RIGHT
    return Handedness.UNKNOWN


def get_session_factory(
    settings: Annotated[Settings, Depends(get_settings)],
) -> Callable[[], LiveTranslationSession]:
    """Default factory building an isolated LiveTranslationSession per connection."""

    def _factory() -> LiveTranslationSession:
        classifier = SklearnSignClassifierAdapter(
            model_path=settings.recognition_model_path,
            min_confidence=settings.recognition_min_confidence,
            min_margin=settings.recognition_min_margin,
        )
        return LiveTranslationSession(
            classifier=classifier,
            feature_extractor=GeometricFeatureExtractor(),
            translation_adapter=RuleBasedTranslationAdapter(),
        )

    return _factory


@router.websocket("/ws/live")
async def live_websocket(
    websocket: WebSocket,
    session_factory: Annotated[
        Callable[[], LiveTranslationSession], Depends(get_session_factory)
    ],
) -> None:
    """Real-time sign translation WebSocket endpoint."""
    await websocket.accept()

    try:
        session = session_factory()
    except (ModelLoadError, IncompatibleModelError) as exc:
        await websocket.send_json(
            LiveErrorMessage(
                error_code="MODEL_UNAVAILABLE",
                message=str(exc),
                recoverable=False,
            ).model_dump()
        )
        await websocket.close(code=1011, reason="model unavailable")
        return

    try:
        with contextlib.suppress(WebSocketDisconnect):
            await _handle_messages(websocket, session)
    finally:
        session.close()


async def _handle_messages(
    websocket: WebSocket,
    session: LiveTranslationSession,
) -> None:
    while True:
        envelope = await websocket.receive_json()
        message_type = envelope.get("type")

        if message_type == "stream_input":
            await _handle_stream_input(websocket, session, envelope)
        elif message_type == "session_control":
            await _handle_session_control(websocket, session, envelope)
        elif message_type == "ping":
            await _handle_ping(websocket, session, envelope)
        else:
            await websocket.send_json(
                LiveErrorMessage(
                    seq=envelope.get("seq"),
                    error_code="UNSUPPORTED_MESSAGE_TYPE",
                    message=f"unsupported message type: {message_type!r}",
                    recoverable=True,
                ).model_dump()
            )


async def _handle_stream_input(
    websocket: WebSocket,
    session: LiveTranslationSession,
    envelope: dict[str, Any],
) -> None:
    try:
        message = LiveStreamInputMessage.model_validate(envelope)
    except ValidationError as exc:
        await websocket.send_json(
            LiveErrorMessage(
                seq=envelope.get("seq"),
                error_code="INVALID_PAYLOAD",
                message=f"invalid stream input message: {exc}",
                recoverable=True,
            ).model_dump()
        )
        return

    t0 = time.perf_counter_ns()

    normalized_hands: list[NormalizedHand] = []
    for hand_payload in message.hands:
        handedness = _parse_handedness(hand_payload.handedness)
        landmarks = tuple(
            NormalizedLandmark(x=p.x, y=p.y, z=p.z) for p in hand_payload.landmarks
        )
        normalized_hands.append(NormalizedHand(landmarks=landmarks, handedness=handedness))

    try:
        frame_result: SessionFrameResult = session.process_landmarks(
            hands=normalized_hands,
            client_timestamp_ms=message.client_sent_at_ms,
        )
    except (
        InvalidLandmarkDataError,
        InvalidFeatureVectorError,
        InferenceError,
        ApplicationError,
    ) as exc:
        await websocket.send_json(
            LiveErrorMessage(
                seq=message.seq,
                error_code="PROCESSING_ERROR",
                message=f"live translation processing failed: {exc}",
                recoverable=True,
            ).model_dump()
        )
        return

    t1 = time.perf_counter_ns()
    processing_ms = (t1 - t0) / 1_000_000.0

    active_prediction_schema: SignPredictionSchema | None = None
    if frame_result.prediction is not None:
        active_prediction_schema = SignPredictionSchema(
            label=frame_result.prediction.label,
            confidence=frame_result.prediction.confidence,
            is_confident=frame_result.prediction.is_confident,
            top_probabilities=frame_result.prediction.top_probabilities,
            unconfident_reason=frame_result.prediction.unconfident_reason,
        )

    decoded_sign_schema: DecodedSignSchema | None = None
    if frame_result.decoded_sign is not None:
        decoded_sign_schema = DecodedSignSchema(
            sign_id=frame_result.decoded_sign.sign_id,
            label=frame_result.decoded_sign.label,
            duration_ms=frame_result.decoded_sign.duration_ms,
            mean_probability=frame_result.decoded_sign.mean_probability,
            min_probability=frame_result.decoded_sign.min_probability,
            frame_count=frame_result.decoded_sign.frame_count,
        )

    response = LiveStateResponse(
        seq=message.seq,
        session_id=frame_result.session_id,
        session_state=frame_result.state,
        frame_index=frame_result.frame_index,
        active_prediction=active_prediction_schema,
        decoded_sign=decoded_sign_schema,
        translation_text=frame_result.translated_text,
        is_partial=frame_result.is_partial,
        validation_state=frame_result.validation_state,
        recent_signs=list(frame_result.recent_signs),
        server_processing_ms=processing_ms,
    )

    await websocket.send_json(response.model_dump())


async def _handle_session_control(
    websocket: WebSocket,
    session: LiveTranslationSession,
    envelope: dict[str, Any],
) -> None:
    try:
        message = LiveSessionControlMessage.model_validate(envelope)
    except ValidationError as exc:
        await websocket.send_json(
            LiveErrorMessage(
                seq=envelope.get("seq"),
                error_code="INVALID_PAYLOAD",
                message=f"invalid session control message: {exc}",
                recoverable=True,
            ).model_dump()
        )
        return

    if message.action == "reset":
        session.reset()
        await websocket.send_json(
            LiveSessionControlAck(
                action="reset",
                session_id=session.session_id,
                status="ok",
            ).model_dump()
        )


async def _handle_ping(
    websocket: WebSocket,
    session: LiveTranslationSession,
    envelope: dict[str, Any],
) -> None:
    try:
        message = LivePingMessage.model_validate(envelope)
    except ValidationError as exc:
        await websocket.send_json(
            LiveErrorMessage(
                seq=envelope.get("seq"),
                error_code="INVALID_PAYLOAD",
                message=f"invalid ping message: {exc}",
                recoverable=True,
            ).model_dump()
        )
        return

    await websocket.send_json(
        LivePongResponse(
            seq=message.seq,
            client_sent_at_ms=message.client_sent_at_ms,
            server_received_at_ms=_now_ms(),
        ).model_dump()
    )
