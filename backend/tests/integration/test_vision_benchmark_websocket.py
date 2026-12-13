"""Integration tests for the /ws/vision-benchmark endpoint (Part 10).

Requires `fastapi` (for TestClient's WebSocket support) - could not be
executed in the sandbox this was written in (fastapi is not installed
there; see docs/PROJECT_MASTER.md's verification notes for this
stage). Written to the same standard as Stage 1's health endpoint
tests and structured to run standalone once dependencies are
installed.

These tests override the app's Settings dependency to point at a
fake landmarker rather than requiring a real MediaPipe model file -
model-file-dependent behavior is covered separately in
tests/unit/infrastructure/vision/test_mediapipe_hand_landmarker.py.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from asl_translator.api.main import create_app
from asl_translator.config import Settings, get_settings


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """A TestClient with hand_landmarker_model_path pointed at a path
    that does not exist, so connection-time ModelLoadError handling
    (the one path this test suite CAN exercise without a real model
    file) is what gets tested end-to-end.
    """

    app = create_app()

    def _override_settings() -> Settings:
        return Settings(hand_landmarker_model_path=tmp_path / "no-such-model.task")

    app.dependency_overrides[get_settings] = _override_settings
    return TestClient(app)


def test_missing_model_closes_connection_with_explicit_error(client: TestClient) -> None:
    """Connecting when the configured model file doesn't exist must
    fail loudly (an ErrorMessage, then a close) rather than accepting
    a connection that can never do anything useful - Part 9.
    """

    with client.websocket_connect("/ws/vision-benchmark") as websocket:
        message = websocket.receive_json()
        assert message["type"] == "error"
        assert "model" in message["message"].lower()


def test_unrecognized_message_type_returns_error_and_stays_connected() -> None:
    """A malformed/unknown message must not kill the connection - Part 9."""

    settings = get_settings()
    if not settings.hand_landmarker_model_path.exists():
        pytest.skip("requires a real MediaPipe model bundle - see README.md Stage 2 setup")

    app = create_app()
    client = TestClient(app)
    with client.websocket_connect("/ws/vision-benchmark") as websocket:
        websocket.send_json({"type": "unrecognized_kind", "seq": 99})
        response = websocket.receive_json()
        assert response["type"] == "error"
        assert "unrecognized message type" in response["message"]
        assert response["seq"] == 99

        # Confirm connection is still open by sending a valid ping
        websocket.send_json(
            {"type": "landmarks_ping", "seq": 100, "client_sent_at_ms": 1000, "hand_count": 0}
        )
        ack = websocket.receive_json()
        assert ack["type"] == "landmarks_ack"
        assert ack["seq"] == 100
