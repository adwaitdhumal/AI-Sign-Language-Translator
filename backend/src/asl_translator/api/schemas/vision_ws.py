"""WebSocket message schemas for the Stage 2 transport benchmark (Part 8).

This is intentionally minimal - only what the benchmark (Part 7) needs
to measure round-trip and processing latency for both transport
options. Recognition/translation/speech message shapes, auth, and
session management are explicitly out of scope for Stage 2 (Part 8)
and belong to later stages.

Two client message types, matching the two transport options under
investigation:
  - "frame": raw encoded image bytes are sent as a separate binary
    WebSocket frame immediately after this text message (Option B:
    backend runs MediaPipe).
  - "landmarks_ping": the client already ran MediaPipe itself and is
    just measuring round-trip time for the alternative transport
    (Option A: browser runs MediaPipe) - the backend does no vision
    processing for this message type, only acknowledges receipt.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class FrameMessage(BaseModel):
    """Announces that a binary frame follows (Option B: server-side MediaPipe)."""

    type: Literal["frame"] = "frame"
    seq: int = Field(ge=0)
    client_sent_at_ms: int = Field(ge=0)


class LandmarkPoint(BaseModel):
    x: float
    y: float
    z: float


class HandLandmarksPayload(BaseModel):
    handedness: str
    handedness_confidence: float = 1.0
    landmarks: list[LandmarkPoint] = Field(..., min_length=21, max_length=21)


class LandmarksMessage(BaseModel):
    """Option A: client-side MediaPipe sending real normalized 21-landmark data."""

    type: Literal["landmarks"] = "landmarks"
    seq: int = Field(ge=0)
    client_sent_at_ms: int = Field(ge=0)
    hands: list[HandLandmarksPayload] = Field(default_factory=list)


class LandmarksPingMessage(BaseModel):
    """Round-trip timing ping with no frame payload (minimal ping baseline)."""

    type: Literal["landmarks_ping"] = "landmarks_ping"
    seq: int = Field(ge=0)
    client_sent_at_ms: int = Field(ge=0)
    hand_count: int = Field(ge=0, description="Hand count the client already computed.")


class HandSummary(BaseModel):
    """Minimal per-hand info for the benchmark response - not a full landmark dump."""

    handedness: str
    handedness_confidence: float


class FrameResultMessage(BaseModel):
    """Server response to a "frame" message."""

    type: Literal["frame_result"] = "frame_result"
    seq: int
    server_received_at_ms: int
    server_processed_at_ms: int
    processing_ms: float
    hands: list[HandSummary]


class LandmarksAckMessage(BaseModel):
    """Server response to a "landmarks" or "landmarks_ping" message."""

    type: Literal["landmarks_ack"] = "landmarks_ack"
    seq: int
    server_received_at_ms: int
    server_processed_at_ms: int = 0
    processing_ms: float = 0.0


class ErrorMessage(BaseModel):
    """Sent instead of a result when a message could not be processed.

    The connection stays open after an error - a single bad frame must
    not kill the benchmark session (Part 9: errors must be explicit
    and observable, not silently swallowed, but also not fatal here).
    """

    type: Literal["error"] = "error"
    seq: int | None = None
    message: str
