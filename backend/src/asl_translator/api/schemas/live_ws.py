"""Pydantic schemas for the Stage 5.1 real-time translation WebSocket API (/ws/live).

Defines strongly-typed messages exchanged between the client and backend during
real-time stream input, temporal decoding, session control, and translation updates.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from asl_translator.api.schemas.recognition_ws import SignPredictionSchema
from asl_translator.api.schemas.vision_ws import HandLandmarksPayload, LandmarkPoint


# ---------------------------------------------------------------------------
# Client -> Server Message Schemas
# ---------------------------------------------------------------------------


class LiveStreamInputMessage(BaseModel):
    """Client message streaming normalized hand landmarks for translation."""

    type: Literal["stream_input"] = "stream_input"
    seq: int = Field(ge=0, description="Monotonically increasing sequence number")
    client_sent_at_ms: int = Field(ge=0, description="Client monotonic timestamp in milliseconds")
    hands: list[HandLandmarksPayload] = Field(
        default_factory=list,
        description="Detected normalized hands in the current frame",
    )


class LiveSessionControlMessage(BaseModel):
    """Client message to control session lifecycle (e.g. reset)."""

    type: Literal["session_control"] = "session_control"
    action: Literal["reset"] = Field(..., description="Action to perform on session state")


class LivePingMessage(BaseModel):
    """Minimal health and keepalive ping message."""

    type: Literal["ping"] = "ping"
    seq: int = Field(ge=0, description="Client ping sequence identifier")
    client_sent_at_ms: int | None = Field(
        default=None,
        description="Optional client timestamp for RTT measurement",
    )


# ---------------------------------------------------------------------------
# Server -> Client Response Schemas
# ---------------------------------------------------------------------------


class DecodedSignSchema(BaseModel):
    """Payload representing an immutable finalized sign emitted on boundary completion."""

    sign_id: str
    label: str
    duration_ms: float
    mean_probability: float
    min_probability: float
    frame_count: int


class LiveStateResponse(BaseModel):
    """Primary server response communicating real-time state for each processed frame."""

    type: Literal["live_state"] = "live_state"
    seq: int = Field(..., description="Correlated sequence number from client stream input")
    session_id: str = Field(..., description="Unique identifier of the client session")
    session_state: str = Field(
        ...,
        description="Segmenter state: 'IDLE', 'ACTIVATING', 'SIGN_ACTIVE', 'TRANSITIONING'",
    )
    frame_index: int = Field(..., description="Cumulative frame counter for this session")
    active_prediction: SignPredictionSchema | None = Field(
        default=None,
        description="Current frame sign classification, or None if no hand detected",
    )
    decoded_sign: DecodedSignSchema | None = Field(
        default=None,
        description="Newly finalized sign emitted in this frame, or None",
    )
    translation_text: str = Field(
        ...,
        description="Cumulative translated English string for current utterance",
    )
    is_partial: bool = Field(
        ...,
        description="True if utterance is in-progress and subject to further extension",
    )
    validation_state: str = Field(
        ...,
        description="Translation validation state: 'VALIDATED', 'FALLBACK', 'UNVALIDATED'",
    )
    recent_signs: list[str] = Field(
        default_factory=list,
        description="Chronological token list of signs in current utterance",
    )
    server_processing_ms: float = Field(
        ...,
        description="Server-side processing turnaround in milliseconds",
    )


class LiveSessionControlAck(BaseModel):
    """Server acknowledgment for session control actions."""

    type: Literal["session_control_ack"] = "session_control_ack"
    action: str = Field(..., description="Acknowledged session control action")
    session_id: str = Field(..., description="Affected session identifier")
    status: Literal["ok"] = "ok"


class LivePongResponse(BaseModel):
    """Server heartbeat response echoing client ping."""

    type: Literal["pong"] = "pong"
    seq: int
    client_sent_at_ms: int | None = None
    server_received_at_ms: int


class LiveErrorMessage(BaseModel):
    """Structured error message returned when an unrecoverable or malformed input occurs."""

    type: Literal["error"] = "error"
    seq: int | None = Field(
        default=None, description="Sequence number of originating message if known"
    )
    error_code: str = Field(..., description="Machine-readable error classification code")
    message: str = Field(..., description="Human-readable error details")
    recoverable: bool = Field(
        default=True,
        description="True if session remains open and can accept further input",
    )


__all__ = [
    "DecodedSignSchema",
    "HandLandmarksPayload",
    "LandmarkPoint",
    "LiveErrorMessage",
    "LivePingMessage",
    "LivePongResponse",
    "LiveSessionControlAck",
    "LiveSessionControlMessage",
    "LiveStateResponse",
    "LiveStreamInputMessage",
    "SignPredictionSchema",
]
