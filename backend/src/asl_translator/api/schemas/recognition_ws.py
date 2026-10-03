"""Pydantic schemas for the Stage 3 recognition WebSocket API (/ws/recognition).

Defines strongly-typed messages exchanged between the client and backend during
real-time static sign and fingerspelling recognition.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from asl_translator.api.schemas.vision_ws import ErrorMessage, HandLandmarksPayload, LandmarkPoint


class RecognitionLandmarksMessage(BaseModel):
    """Client message streaming detected hand landmarks for recognition."""

    type: Literal["recognition_landmarks"] = "recognition_landmarks"
    seq: int = Field(ge=0)
    client_sent_at_ms: int = Field(ge=0)
    hands: list[HandLandmarksPayload] = Field(default_factory=list)


class SignPredictionSchema(BaseModel):
    """Prediction result for a single recognized hand."""

    label: str
    confidence: float
    is_confident: bool
    top_probabilities: dict[str, float]
    unconfident_reason: str | None = None


class RecognitionResultMessage(BaseModel):
    """Server response providing sign predictions for the submitted frame."""

    type: Literal["recognition_result"] = "recognition_result"
    seq: int
    client_sent_at_ms: int
    server_received_at_ms: int
    server_processed_at_ms: int
    processing_ms: float
    predictions: list[SignPredictionSchema]
    primary_prediction: SignPredictionSchema | None = None
    is_confident: bool


__all__ = [
    "ErrorMessage",
    "HandLandmarksPayload",
    "LandmarkPoint",
    "RecognitionLandmarksMessage",
    "RecognitionResultMessage",
    "SignPredictionSchema",
]
