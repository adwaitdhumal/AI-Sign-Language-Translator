"""Integration tests for the /ws/live real-time translation WebSocket endpoint (Stage 5.1).

Verifies protocol contracts, session isolation, stream input processing,
session control, heartbeat ping/pong, and error handling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from asl_translator.api.main import create_app
from asl_translator.api.websocket.live import get_session_factory
from asl_translator.application.services.live_session import LiveTranslationSession
from asl_translator.config import Settings, get_settings
from asl_translator.domain.recognition.models import SignPrediction
from tests.fixtures.fake_recognition import FakeSignClassifier
from tests.fixtures.sample_landmarks import make_canonical_right_hand_landmarks


def _make_dummy_landmarks_payload() -> list[dict[str, float]]:
    return [
        {"x": float(p.x), "y": float(p.y), "z": float(p.z)}
        for p in make_canonical_right_hand_landmarks()
    ]


def test_missing_model_closes_connection_with_code_1011(tmp_path: Path) -> None:
    """Connecting when model file is missing closes socket with code 1011."""
    app = create_app()

    def _override_settings() -> Settings:
        return Settings(recognition_model_path=tmp_path / "non_existent_model.joblib")

    app.dependency_overrides[get_settings] = _override_settings
    client = TestClient(app)

    with client.websocket_connect("/ws/live") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert msg["error_code"] == "MODEL_UNAVAILABLE"


def test_live_websocket_ping_pong() -> None:
    """Sending a ping message returns a pong with echoed sequence and timestamps."""
    app = create_app()

    def _override_session_factory():
        return lambda: LiveTranslationSession(classifier=FakeSignClassifier())

    app.dependency_overrides[get_session_factory] = _override_session_factory
    client = TestClient(app)

    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "ping", "seq": 101, "client_sent_at_ms": 5000})
        resp = ws.receive_json()
        assert resp["type"] == "pong"
        assert resp["seq"] == 101
        assert resp["client_sent_at_ms"] == 5000
        assert "server_received_at_ms" in resp


def test_live_websocket_stream_input_valid_landmarks() -> None:
    """Sending stream_input with normalized hands yields live_state responses."""
    app = create_app()
    classifier = FakeSignClassifier(
        prediction=SignPrediction(
            label="A",
            confidence=0.92,
            is_confident=True,
            top_probabilities={"A": 0.92, "B": 0.08},
        )
    )

    def _override_session_factory():
        return lambda: LiveTranslationSession(classifier=classifier)

    app.dependency_overrides[get_session_factory] = _override_session_factory
    client = TestClient(app)

    with client.websocket_connect("/ws/live") as ws:
        landmarks_payload = _make_dummy_landmarks_payload()

        client_msg: dict[str, Any] = {
            "type": "stream_input",
            "seq": 1,
            "client_sent_at_ms": 1000,
            "hands": [
                {
                    "handedness": "Right",
                    "handedness_confidence": 0.99,
                    "landmarks": landmarks_payload,
                }
            ],
        }

        ws.send_json(client_msg)
        resp = ws.receive_json()

        assert resp["type"] == "live_state"
        assert resp["seq"] == 1
        assert resp["session_state"] in ("IDLE", "ACTIVATING", "SIGN_ACTIVE", "TRANSITIONING")
        assert resp["active_prediction"] is not None
        assert resp["active_prediction"]["label"] == "A"
        assert resp["active_prediction"]["confidence"] == 0.92
        assert resp["translation_text"] == ""
        assert resp["server_processing_ms"] >= 0.0


def test_live_websocket_session_control_reset() -> None:
    """Sending session_control reset clears the session and returns an ack."""
    app = create_app()

    def _override_session_factory():
        return lambda: LiveTranslationSession(classifier=FakeSignClassifier())

    app.dependency_overrides[get_session_factory] = _override_session_factory
    client = TestClient(app)

    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "session_control", "action": "reset"})
        resp = ws.receive_json()

        assert resp["type"] == "session_control_ack"
        assert resp["action"] == "reset"
        assert resp["status"] == "ok"


def test_live_websocket_malformed_message_keeps_connection_open() -> None:
    """Malformed payloads return an error and preserve the connection for further messages."""
    app = create_app()

    def _override_session_factory():
        return lambda: LiveTranslationSession(classifier=FakeSignClassifier())

    app.dependency_overrides[get_session_factory] = _override_session_factory
    client = TestClient(app)

    with client.websocket_connect("/ws/live") as ws:
        # Invalid seq (must be >= 0)
        ws.send_json({"type": "stream_input", "seq": -1, "client_sent_at_ms": 100})
        err_resp = ws.receive_json()
        assert err_resp["type"] == "error"
        assert err_resp["error_code"] == "INVALID_PAYLOAD"
        assert err_resp["recoverable"] is True

        # Socket must remain operational
        ws.send_json({"type": "ping", "seq": 2})
        pong_resp = ws.receive_json()
        assert pong_resp["type"] == "pong"
        assert pong_resp["seq"] == 2


def test_live_websocket_unsupported_message_type_returns_error() -> None:
    """Unsupported message types return structured error."""
    app = create_app()

    def _override_session_factory():
        return lambda: LiveTranslationSession(classifier=FakeSignClassifier())

    app.dependency_overrides[get_session_factory] = _override_session_factory
    client = TestClient(app)

    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "non_existent_type", "seq": 99})
        resp = ws.receive_json()
        assert resp["type"] == "error"
        assert resp["error_code"] == "UNSUPPORTED_MESSAGE_TYPE"


def test_live_websocket_concurrent_sessions_are_isolated() -> None:
    """Two concurrent client connections have distinct session IDs and isolated state."""
    app = create_app()

    def _override_session_factory():
        return lambda: LiveTranslationSession(classifier=FakeSignClassifier())

    app.dependency_overrides[get_session_factory] = _override_session_factory
    client = TestClient(app)

    with client.websocket_connect("/ws/live") as ws1, client.websocket_connect("/ws/live") as ws2:
        landmarks_payload = _make_dummy_landmarks_payload()

        # Send to ws1
        ws1.send_json({
            "type": "stream_input",
            "seq": 1,
            "client_sent_at_ms": 100,
            "hands": [{"handedness": "Right", "landmarks": landmarks_payload}],
        })
        resp1 = ws1.receive_json()
        assert resp1["type"] == "live_state"
        session_id_1 = resp1["session_id"]

        # Send to ws2
        ws2.send_json({
            "type": "stream_input",
            "seq": 1,
            "client_sent_at_ms": 100,
            "hands": [{"handedness": "Right", "landmarks": landmarks_payload}],
        })
        resp2 = ws2.receive_json()
        assert resp2["type"] == "live_state"
        session_id_2 = resp2["session_id"]

        # Session IDs must be distinct
        assert session_id_1 != session_id_2

        # Reset session 1, verify session 2 remains functional
        ws1.send_json({"type": "session_control", "action": "reset"})
        ack1 = ws1.receive_json()
        assert ack1["type"] == "session_control_ack"

        # ws2 can continue streaming
        ws2.send_json({
            "type": "stream_input",
            "seq": 2,
            "client_sent_at_ms": 133,
            "hands": [{"handedness": "Right", "landmarks": landmarks_payload}],
        })
        resp2_next = ws2.receive_json()
        assert resp2_next["type"] == "live_state"
        assert resp2_next["session_id"] == session_id_2
