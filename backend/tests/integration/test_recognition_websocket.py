"""Integration tests for the /ws/recognition WebSocket endpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asl_translator.api.main import create_app
from asl_translator.config import Settings, get_settings
from asl_translator.infrastructure.ml.geometric_feature_extractor import TOTAL_FEATURE_DIM
from asl_translator.infrastructure.ml.model_bundle import save_model_bundle
from tests.fixtures.sample_landmarks import make_canonical_right_hand_landmarks


@pytest.fixture
def synthetic_bundle_file(tmp_path: Path) -> Path:
    """Create a minimal synthetic pipeline bundle for testing the WebSocket."""
    rng = np.random.RandomState(42)
    classes = ["A", "B", "C"]
    n_samples = 60

    X = rng.randn(n_samples, TOTAL_FEATURE_DIM)
    y = np.array([classes[i % len(classes)] for i in range(n_samples)])

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=42)),
        ]
    )
    pipe.fit(X, y)

    bundle_path = tmp_path / "ws_test_model.joblib"
    feature_names = [f"f_{i}" for i in range(TOTAL_FEATURE_DIM)]
    save_model_bundle(
        pipeline=pipe,
        feature_names=feature_names,
        classes=classes,
        file_path=bundle_path,
    )
    return bundle_path


def test_missing_model_closes_connection_with_code_1011(tmp_path: Path) -> None:
    """Connecting when model file doesn't exist closes connection with code 1011."""
    app = create_app()

    def _override_settings() -> Settings:
        return Settings(recognition_model_path=tmp_path / "non_existent_model.joblib")

    app.dependency_overrides[get_settings] = _override_settings
    client = TestClient(app)

    with client.websocket_connect("/ws/recognition") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "not found" in msg["message"].lower()


def test_valid_recognition_landmarks_stream(synthetic_bundle_file: Path) -> None:
    """Streaming valid hand landmarks returns recognition results."""
    app = create_app()

    def _override_settings() -> Settings:
        return Settings(
            recognition_model_path=synthetic_bundle_file,
            recognition_min_confidence=0.10,
            recognition_min_margin=0.01,
        )

    app.dependency_overrides[get_settings] = _override_settings
    client = TestClient(app)

    with client.websocket_connect("/ws/recognition") as ws:
        # Prepare 21 landmark points
        landmarks_payload = [
            {"x": float(p.x), "y": float(p.y), "z": float(p.z)}
            for p in make_canonical_right_hand_landmarks()
        ]

        client_msg = {
            "type": "recognition_landmarks",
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
        response = ws.receive_json()

        assert response["type"] == "recognition_result"
        assert response["seq"] == 1
        assert response["client_sent_at_ms"] == 1000
        assert len(response["predictions"]) == 1
        assert response["primary_prediction"] is not None
        assert response["primary_prediction"]["label"] in ("A", "B", "C")
        assert "processing_ms" in response


def test_empty_hands_list_returns_empty_predictions(synthetic_bundle_file: Path) -> None:
    """Streaming a frame with no hands returns empty predictions."""
    app = create_app()

    def _override_settings() -> Settings:
        return Settings(recognition_model_path=synthetic_bundle_file)

    app.dependency_overrides[get_settings] = _override_settings
    client = TestClient(app)

    with client.websocket_connect("/ws/recognition") as ws:
        client_msg = {
            "type": "recognition_landmarks",
            "seq": 2,
            "client_sent_at_ms": 1050,
            "hands": [],
        }

        ws.send_json(client_msg)
        response = ws.receive_json()

        assert response["type"] == "recognition_result"
        assert response["seq"] == 2
        assert response["predictions"] == []
        assert response["primary_prediction"] is None
        assert response["is_confident"] is False


def test_unrecognized_message_returns_error_and_keeps_socket_open(
    synthetic_bundle_file: Path,
) -> None:
    """An unknown message type returns an ErrorMessage but keeps socket alive
    for subsequent frames.
    """
    app = create_app()

    def _override_settings() -> Settings:
        return Settings(recognition_model_path=synthetic_bundle_file)

    app.dependency_overrides[get_settings] = _override_settings
    client = TestClient(app)

    with client.websocket_connect("/ws/recognition") as ws:
        # Send unknown message
        ws.send_json({"type": "invalid_message_type", "seq": 99})
        err_response = ws.receive_json()

        assert err_response["type"] == "error"
        assert err_response["seq"] == 99
        assert "unrecognized message type" in err_response["message"]

        # Follow up with valid empty frame message - connection must still be open
        ws.send_json(
            {
                "type": "recognition_landmarks",
                "seq": 100,
                "client_sent_at_ms": 2000,
                "hands": [],
            }
        )
        valid_response = ws.receive_json()
        assert valid_response["type"] == "recognition_result"
        assert valid_response["seq"] == 100
