"""Unit tests for LiveTranslationSession application service (Stage 5.1).

Verifies clean initialization, frame processing, sign segmentation,
translation updates, session reset, teardown, and strict session isolation.
"""

from __future__ import annotations

import pytest

from asl_translator.application.errors import InvalidSessionStateError
from asl_translator.application.services.live_session import LiveTranslationSession
from asl_translator.domain.recognition.models import SignPrediction
from asl_translator.domain.translation.decoder import TemporalDecoderConfig
from asl_translator.domain.translation.errors import SignerSequestrationError
from asl_translator.domain.translation.segmenter import SignSegmenterConfig
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from tests.fixtures.fake_recognition import FakeSignClassifier


def _make_dummy_hand() -> NormalizedHand:
    """Create a minimal valid NormalizedHand with 21 coordinates."""
    landmarks = tuple(NormalizedLandmark(x=0.5, y=0.5, z=0.0) for _ in range(21))
    return NormalizedHand(landmarks=landmarks, handedness=Handedness.RIGHT)


def test_session_clean_initialization() -> None:
    """Session initializes with empty translation, clean segmenter, and active flag."""
    classifier = FakeSignClassifier()
    session = LiveTranslationSession(classifier=classifier)

    assert session.is_closed is False
    assert session.current_translation.text == ""
    assert session.accumulated_signs == ()
    assert session.signer_id == "LIVE_SIGNER"


def test_session_process_valid_landmarks() -> None:
    """Processing valid hand landmarks updates frame index and returns prediction."""
    classifier = FakeSignClassifier(
        prediction=SignPrediction(
            label="A",
            confidence=0.95,
            is_confident=True,
            top_probabilities={"A": 0.95, "B": 0.05},
        )
    )
    session = LiveTranslationSession(classifier=classifier)
    hand = _make_dummy_hand()

    result = session.process_landmarks([hand], client_timestamp_ms=100)

    assert result.session_id == session.session_id
    assert result.frame_index == 1
    assert result.prediction is not None
    assert result.prediction.label == "A"
    assert result.prediction.confidence == 0.95
    assert result.state in ("IDLE", "ACTIVATING", "SIGN_ACTIVE", "TRANSITIONING")


def test_session_no_hands_produces_no_hand_state() -> None:
    """Frames without hands produce None prediction and preserve session state."""
    classifier = FakeSignClassifier()
    session = LiveTranslationSession(classifier=classifier)

    result = session.process_landmarks([], client_timestamp_ms=100)

    assert result.frame_index == 1
    assert result.prediction is None
    assert result.decoded_sign is None


def test_session_decodes_sign_and_updates_translation() -> None:
    """Sustained sign dwell confirms a sign, emitting DecodedSign and updating translation."""
    classifier = FakeSignClassifier(
        prediction=SignPrediction(
            label="H",
            confidence=0.98,
            is_confident=True,
            top_probabilities={"H": 0.98, "E": 0.02},
        )
    )
    # Configure low dwell requirement (d_min=2, n_loss=2) for fast test execution
    decoder_cfg = TemporalDecoderConfig(
        alpha=0.90,
        theta_enter=0.60,
        theta_sustain=0.40,
        delta_margin=0.10,
        d_min=2,
        n_loss=2,
    )
    segmenter_cfg = SignSegmenterConfig(d_min=2, n_loss=2)

    session = LiveTranslationSession(
        classifier=classifier,
        decoder_config=decoder_cfg,
        segmenter_config=segmenter_cfg,
    )
    hand = _make_dummy_hand()

    # Feed frames to activate sign 'H'
    res1 = session.process_landmarks([hand], client_timestamp_ms=100)
    assert res1.state in ("ACTIVATING", "SIGN_ACTIVE")

    res2 = session.process_landmarks([hand], client_timestamp_ms=133)
    assert res2.state == "SIGN_ACTIVE"

    # Now simulate hand loss exceeding n_loss=2 to finalize and emit sign 'H'
    session.process_landmarks([], client_timestamp_ms=166)
    session.process_landmarks([], client_timestamp_ms=200)

    # After tracking loss, sign should be decoded and translation updated
    assert len(session.accumulated_signs) >= 1
    assert session.accumulated_signs[0].label == "H"
    assert "H" in session.current_translation.text


def test_session_reset_clears_accumulated_state() -> None:
    """Reset flushes all decoder, segmenter, accumulated signs, and translation state."""
    classifier = FakeSignClassifier(
        prediction=SignPrediction(
            label="A",
            confidence=0.95,
            is_confident=True,
            top_probabilities={"A": 0.95},
        )
    )
    session = LiveTranslationSession(classifier=classifier)
    hand = _make_dummy_hand()

    session.process_landmarks([hand], client_timestamp_ms=100)
    session.process_landmarks([hand], client_timestamp_ms=133)

    session.reset()

    assert session.accumulated_signs == ()
    assert session.current_translation.text == ""
    assert session.is_closed is False


def test_session_close_marks_inactive_and_rejects_processing() -> None:
    """Closed session raises InvalidSessionStateError on subsequent processing."""
    classifier = FakeSignClassifier()
    session = LiveTranslationSession(classifier=classifier)

    session.close()

    assert session.is_closed is True

    hand = _make_dummy_hand()
    with pytest.raises(InvalidSessionStateError):
        session.process_landmarks([hand], client_timestamp_ms=100)


def test_session_isolation_independent_temporal_and_translation_state() -> None:
    """Two concurrent sessions maintain completely independent state buffers."""
    classifier_a = FakeSignClassifier(
        prediction=SignPrediction(
            label="A",
            confidence=0.95,
            is_confident=True,
            top_probabilities={"A": 0.95},
        )
    )
    classifier_b = FakeSignClassifier(
        prediction=SignPrediction(
            label="B",
            confidence=0.95,
            is_confident=True,
            top_probabilities={"B": 0.95},
        )
    )

    decoder_cfg = TemporalDecoderConfig(
        alpha=0.90,
        theta_enter=0.60,
        theta_sustain=0.40,
        delta_margin=0.10,
        d_min=2,
        n_loss=2,
    )
    segmenter_cfg = SignSegmenterConfig(d_min=2, n_loss=2)

    session_a = LiveTranslationSession(
        classifier=classifier_a,
        decoder_config=decoder_cfg,
        segmenter_config=segmenter_cfg,
    )
    session_b = LiveTranslationSession(
        classifier=classifier_b,
        decoder_config=decoder_cfg,
        segmenter_config=segmenter_cfg,
    )

    hand = _make_dummy_hand()

    # Feed Session A only
    session_a.process_landmarks([hand], client_timestamp_ms=100)
    session_a.process_landmarks([hand], client_timestamp_ms=133)
    session_a.process_landmarks([], client_timestamp_ms=166)
    session_a.process_landmarks([], client_timestamp_ms=200)

    # Session A finalized 'A', Session B untouched
    assert len(session_a.accumulated_signs) >= 1
    assert session_a.accumulated_signs[0].label == "A"
    assert len(session_b.accumulated_signs) == 0
    assert session_b.current_translation.text == ""

    # Reset Session A, verify Session B is unaffected
    session_a.reset()
    assert len(session_a.accumulated_signs) == 0
    assert len(session_b.accumulated_signs) == 0

    # Feed Session B only
    session_b.process_landmarks([hand], client_timestamp_ms=100)
    session_b.process_landmarks([hand], client_timestamp_ms=133)
    session_b.process_landmarks([], client_timestamp_ms=166)
    session_b.process_landmarks([], client_timestamp_ms=200)

    assert len(session_b.accumulated_signs) >= 1
    assert session_b.accumulated_signs[0].label == "B"
    assert len(session_a.accumulated_signs) == 0


def test_session_isolation_close_independence() -> None:
    """Closing one session does not affect the operation of another session."""
    session_a = LiveTranslationSession(classifier=FakeSignClassifier())
    session_b = LiveTranslationSession(classifier=FakeSignClassifier())

    session_a.close()
    assert session_a.is_closed is True
    assert session_b.is_closed is False

    hand = _make_dummy_hand()
    # Session B still works normally
    result_b = session_b.process_landmarks([hand], client_timestamp_ms=100)
    assert result_b.frame_index == 1


def test_sequestered_signer_fails_closed() -> None:
    """Initializing session with a sequestered signer ID raises SignerSequestrationError."""
    with pytest.raises(SignerSequestrationError):
        LiveTranslationSession(
            classifier=FakeSignClassifier(),
            signer_id="D",
        )
