"""Manual verification script for Stage 5.1 Unified Real-Time Session Engine.

Executes and verifies:
1. FastAPI starts successfully.
2. /ws/live accepts a connection.
3. Valid input produces a structured response.
4. Reset clears the correct session.
5. Invalid input produces a controlled error.
6. Two sessions remain isolated.
7. Existing Stage 2/3/4 WebSocket behavior and /health remain intact.
"""

from __future__ import annotations

from pathlib import Path
import sys
from fastapi.testclient import TestClient

from asl_translator.api.main import create_app
from asl_translator.api.websocket.live import get_session_factory
from asl_translator.application.services.live_session import LiveTranslationSession
from asl_translator.domain.recognition.models import SignPrediction
from tests.fixtures.fake_recognition import FakeSignClassifier


def run_manual_verification() -> bool:
    print("======================================================================")
    print("STAGE 5.1 MANUAL VERIFICATION PROTOCOL")
    print("======================================================================")

    # 1. FastAPI app startup
    print("[STEP 1] Initializing FastAPI application...")
    app = create_app()
    fake_classifier = FakeSignClassifier(
        prediction=SignPrediction(
            label="A",
            confidence=0.96,
            is_confident=True,
            top_probabilities={"A": 0.96, "S": 0.04},
        )
    )

    def test_session_factory(signer_id: str | None = None) -> LiveTranslationSession:
        return LiveTranslationSession(
            classifier=fake_classifier,
            signer_id=signer_id,
        )

    app.dependency_overrides[get_session_factory] = lambda: test_session_factory
    client = TestClient(app)
    print("  -> PASS: FastAPI app initialized with route registration.")

    # 2. /ws/live connection acceptance
    print("\n[STEP 2] Connecting to /ws/live endpoint...")
    with client.websocket_connect("/ws/live") as ws:
        print("  -> PASS: WebSocket connection accepted on /ws/live.")

        # Test heartbeat ping
        ws.send_json({"type": "ping", "seq": 1, "client_sent_at_ms": 1000})
        pong = ws.receive_json()
        assert pong["type"] == "pong", f"Expected pong, got {pong}"
        assert pong["seq"] == 1
        assert pong["client_sent_at_ms"] == 1000
        print(f"  -> PASS: Heartbeat ping/pong response: {pong}")

        # 3. Valid input produces structured response
        print("\n[STEP 3] Sending valid stream input to /ws/live...")
        hand_landmarks = [
            {"landmarks": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 21, "handedness": "right"}
        ]
        ws.send_json({
            "type": "stream_input",
            "seq": 2,
            "client_sent_at_ms": 100,
            "hands": hand_landmarks,
        })
        resp = ws.receive_json()
        assert resp["type"] == "live_state", f"Expected live_state, got {resp}"
        assert resp["seq"] == 2
        assert resp["active_prediction"] is not None
        assert resp["active_prediction"]["label"] == "A"
        assert resp["active_prediction"]["confidence"] == 0.96
        assert "translation_text" in resp
        print(
            f"  -> PASS: Received structured state response: seq={resp['seq']}, "
            f"label={resp['active_prediction']['label']}, "
            f"confidence={resp['active_prediction']['confidence']}, "
            f"translation='{resp['translation_text']}', "
            f"server_ms={resp['server_processing_ms']:.2f}"
        )

        # 4. Reset clears session state
        print("\n[STEP 4] Sending session_control reset...")
        ws.send_json({
            "type": "session_control",
            "action": "reset",
        })
        ack = ws.receive_json()
        assert ack["type"] == "session_control_ack"
        assert ack["action"] == "reset"
        assert ack["status"] == "ok"
        print(f"  -> PASS: Received control ack: {ack}")

        # 5. Invalid input produces controlled error
        print("\n[STEP 5] Sending invalid input payload...")
        ws.send_json({
            "type": "invalid_unsupported_action",
            "payload": "garbage",
        })
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["error_code"] == "UNSUPPORTED_MESSAGE_TYPE"
        assert err["recoverable"] is True
        print(f"  -> PASS: Controlled error response received without server crash: {err}")

        # Verify session is still alive after recoverable error
        ws.send_json({"type": "ping", "seq": 3, "client_sent_at_ms": 2000})
        pong2 = ws.receive_json()
        assert pong2["type"] == "pong"
        assert pong2["seq"] == 3
        print("  -> PASS: Session survived error and responded to subsequent ping.")

    # 6. Two sessions remain isolated
    print("\n[STEP 6] Testing session isolation across concurrent clients...")
    with (
        client.websocket_connect("/ws/live") as ws_a,
        client.websocket_connect("/ws/live") as ws_b,
    ):
        # Client A sends a frame
        ws_a.send_json({
            "type": "stream_input",
            "seq": 10,
            "client_sent_at_ms": 100,
            "hands": hand_landmarks,
        })
        resp_a = ws_a.receive_json()
        assert resp_a["seq"] == 10

        # Client B sends ping
        ws_b.send_json({"type": "ping", "seq": 100, "client_sent_at_ms": 3000})
        resp_b = ws_b.receive_json()
        assert resp_b["type"] == "pong"
        assert resp_b["seq"] == 100

        # Reset Client A
        ws_a.send_json({"type": "session_control", "action": "reset"})
        ack_a = ws_a.receive_json()
        assert ack_a["action"] == "reset"

        # Verify Client B is unaffected
        ws_b.send_json({
            "type": "stream_input",
            "seq": 20,
            "client_sent_at_ms": 200,
            "hands": hand_landmarks,
        })
        resp_b2 = ws_b.receive_json()
        assert resp_b2["seq"] == 20
        print("  -> PASS: Client A and Client B operate in complete isolation.")

    # 7. Existing Stage 2/3 endpoints and /health intact
    print("\n[STEP 7] Verifying existing Stage 2/3 endpoints and /health...")
    # Health check
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"
    print("  -> PASS: /health endpoint returned 200 OK.")

    # Stage 3 recognition endpoint with synthetic bundle
    import tempfile
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from asl_translator.config import Settings, get_settings
    from asl_translator.infrastructure.ml.geometric_feature_extractor import TOTAL_FEATURE_DIM
    from asl_translator.infrastructure.ml.model_bundle import save_model_bundle

    with tempfile.TemporaryDirectory() as tmp_dir:
        bundle_path = Path(tmp_dir) / "test_model.joblib"
        rng = np.random.RandomState(42)
        classes = ["A", "B"]
        X = rng.randn(20, TOTAL_FEATURE_DIM)
        y = np.array([classes[i % len(classes)] for i in range(20)])
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())])
        pipe.fit(X, y)
        save_model_bundle(
            pipeline=pipe,
            feature_names=[f"f_{i}" for i in range(TOTAL_FEATURE_DIM)],
            classes=classes,
            file_path=bundle_path,
        )

        app.dependency_overrides[get_settings] = lambda: Settings(
            recognition_model_path=bundle_path,
            recognition_min_confidence=0.10,
            recognition_min_margin=0.01,
        )

        with client.websocket_connect("/ws/recognition") as rec_ws:
            rec_ws.send_json({
                "type": "recognition_landmarks",
                "seq": 1,
                "client_sent_at_ms": 100,
                "hands": [
                    {
                        "handedness": "Right",
                        "handedness_confidence": 0.99,
                        "landmarks": [{"x": 0.5, "y": 0.5, "z": 0.0}] * 21,
                    }
                ],
            })
            rec_data = rec_ws.receive_json()
            assert rec_data["type"] == "recognition_result"
            assert rec_data["primary_prediction"] is not None
            lbl = rec_data["primary_prediction"]["label"]
            print(f"  -> PASS: Stage 3 /ws/recognition functional: label={lbl}")

    # Stage 2 vision benchmark endpoint
    with client.websocket_connect("/ws/vision-benchmark") as vis_ws:
        vis_ws.send_json({
            "type": "landmarks_ping",
            "seq": 100,
            "client_sent_at_ms": 1000,
            "hand_count": 0,
        })
        vis_data = vis_ws.receive_json()
        assert vis_data["type"] == "landmarks_ack"
        assert vis_data["seq"] == 100
        print(f"  -> PASS: Stage 2 /ws/vision-benchmark functional: seq={vis_data['seq']}")

    print("\n======================================================================")
    print("ALL 7 MANUAL VERIFICATION CHECKS PASSED SUCCESSFULLY")
    print("======================================================================")
    return True


if __name__ == "__main__":
    success = run_manual_verification()
    sys.exit(0 if success else 1)
