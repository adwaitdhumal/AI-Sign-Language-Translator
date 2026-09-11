"""Stage 2 transport-benchmark WebSocket endpoint (Part 7 / Part 8).

Deliberately minimal, per Part 8: only enough to measure round-trip
and processing latency for the two candidate transport architectures.
No recognition/translation/speech messages, no auth, no session
persistence beyond the connection's own lifetime - those are later-
stage concerns.

This endpoint is the *only* place besides the adapter itself that
constructs a MediaPipeHandLandmarkerAdapter, and it does so once at
connection time (not per-frame), matching how a real streaming
deployment would amortize model-load cost.
"""

from __future__ import annotations

import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from asl_translator.api.schemas.vision_ws import (
    ErrorMessage,
    FrameMessage,
    FrameResultMessage,
    HandSummary,
    LandmarksAckMessage,
    LandmarksMessage,
    LandmarksPingMessage,
)
from asl_translator.application.errors import (
    ApplicationError,
    FrameDecodingError,
    HandDetectionFailedError,
    ModelLoadError,
)
from asl_translator.application.services.extract_hand_landmarks import ExtractHandLandmarksUseCase
from asl_translator.config import Settings, get_settings
from asl_translator.domain.vision.errors import InvalidFrameError
from asl_translator.infrastructure.vision.mediapipe_hand_landmarker import (
    MediaPipeHandLandmarkerAdapter,
    MediaPipeHandLandmarkerConfig,
)

router = APIRouter(tags=["vision-benchmark"])


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


@router.websocket("/ws/vision-benchmark")
async def vision_benchmark(
    websocket: WebSocket,
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """Accepts a connection, then handles "frame" and "landmarks_ping" messages.

    Protocol per message:
      - Text JSON matching FrameMessage or LandmarksPingMessage.
      - If FrameMessage: a binary WebSocket frame with the encoded
        image bytes follows immediately as the next message.

    A malformed message or a processing failure sends an ErrorMessage
    and keeps the connection open (Part 9) - only an actual transport-
    level disconnect ends the loop.
    """
    await websocket.accept()
    try:
        landmarker = MediaPipeHandLandmarkerAdapter(
            MediaPipeHandLandmarkerConfig(
                model_path=settings.hand_landmarker_model_path,
                max_num_hands=settings.hand_landmarker_max_num_hands,
                min_hand_detection_confidence=settings.hand_landmarker_min_detection_confidence,
                min_hand_presence_confidence=settings.hand_landmarker_min_presence_confidence,
                min_tracking_confidence=settings.hand_landmarker_min_tracking_confidence,
            )
        )
    except ModelLoadError as exc:
        # Model failed to load at connection time - tell the client
        # explicitly, then close rather than accepting a connection
        # that can never do anything useful (Part 9: missing/corrupt
        # model must be an explicit, observable error).
        await websocket.send_json(ErrorMessage(message=str(exc)).model_dump())
        await websocket.close(code=1011, reason="model unavailable")
        return

    use_case = ExtractHandLandmarksUseCase(landmarker)

    try:
        await _handle_messages(websocket, use_case)
    except WebSocketDisconnect:
        # Normal client-initiated disconnect - not an error condition.
        pass
    finally:
        landmarker.close()


async def _handle_messages(websocket: WebSocket, use_case: ExtractHandLandmarksUseCase) -> None:
    while True:
        envelope = await websocket.receive_json()
        message_type = envelope.get("type")

        if message_type == "frame":
            await _handle_frame_message(websocket, use_case, envelope)
        elif message_type == "landmarks":
            await _handle_landmarks_message(websocket, envelope)
        elif message_type == "landmarks_ping":
            await _handle_landmarks_ping(websocket, envelope)
        else:
            await websocket.send_json(
                ErrorMessage(
                    seq=envelope.get("seq"),
                    message=f"unrecognized message type: {message_type!r}",
                ).model_dump()
            )


async def _handle_frame_message(
    websocket: WebSocket,
    use_case: ExtractHandLandmarksUseCase,
    envelope: dict[str, Any],
) -> None:
    try:
        message = FrameMessage.model_validate(envelope)
    except ValidationError as exc:
        await websocket.send_json(
            ErrorMessage(
                seq=envelope.get("seq"),
                message=f"invalid frame message: {exc}",
            ).model_dump()
        )
        return

    frame_bytes = await websocket.receive_bytes()
    received_at = _now_ms()

    try:
        result = use_case.execute(frame_bytes)
    except (
        InvalidFrameError,
        FrameDecodingError,
        HandDetectionFailedError,
        ApplicationError,
    ) as exc:
        await websocket.send_json(ErrorMessage(seq=message.seq, message=str(exc)).model_dump())
        return

    processed_at = _now_ms()
    response = FrameResultMessage(
        seq=message.seq,
        server_received_at_ms=received_at,
        server_processed_at_ms=processed_at,
        processing_ms=float(processed_at - received_at),
        hands=[
            HandSummary(
                handedness=hand.handedness.value,
                handedness_confidence=hand.handedness_confidence,
            )
            for hand in result.detection.hands
        ],
    )
    await websocket.send_json(response.model_dump())


async def _handle_landmarks_ping(websocket: WebSocket, envelope: dict[str, Any]) -> None:
    try:
        message = LandmarksPingMessage.model_validate(envelope)
    except ValidationError as exc:
        await websocket.send_json(
            ErrorMessage(
                seq=envelope.get("seq"),
                message=f"invalid landmarks_ping: {exc}",
            ).model_dump()
        )
        return

    response = LandmarksAckMessage(seq=message.seq, server_received_at_ms=_now_ms())
    await websocket.send_json(response.model_dump())


async def _handle_landmarks_message(websocket: WebSocket, envelope: dict[str, Any]) -> None:
    received_at = _now_ms()
    try:
        message = LandmarksMessage.model_validate(envelope)
    except ValidationError as exc:
        await websocket.send_json(
            ErrorMessage(
                seq=envelope.get("seq"),
                message=f"invalid landmarks message: {exc}",
            ).model_dump()
        )
        return

    processed_at = _now_ms()
    response = LandmarksAckMessage(
        seq=message.seq,
        server_received_at_ms=received_at,
        server_processed_at_ms=processed_at,
        processing_ms=float(processed_at - received_at),
    )
    await websocket.send_json(response.model_dump())
