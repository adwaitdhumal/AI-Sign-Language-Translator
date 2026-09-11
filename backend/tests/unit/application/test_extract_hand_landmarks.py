"""Unit tests for ExtractHandLandmarksUseCase (application/services)."""

import pytest

from asl_translator.application.services.extract_hand_landmarks import ExtractHandLandmarksUseCase
from asl_translator.domain.vision.errors import InvalidFrameError
from asl_translator.domain.vision.models import (
    DetectedHand,
    FrameMetadata,
    HandDetectionResult,
    Handedness,
    Landmark,
)
from tests.fixtures.fake_hand_landmark_extractor import FakeHandLandmarkExtractor
from tests.fixtures.sample_landmarks import make_detection_result


def test_execute_rejects_empty_frame_before_calling_the_port() -> None:
    extractor = FakeHandLandmarkExtractor(result=make_detection_result(hand_count=0))
    use_case = ExtractHandLandmarksUseCase(extractor)

    with pytest.raises(InvalidFrameError):
        use_case.execute(b"")

    assert extractor.received_frames == []


def test_execute_passes_frame_bytes_through_to_the_port() -> None:
    extractor = FakeHandLandmarkExtractor(result=make_detection_result(hand_count=0))
    use_case = ExtractHandLandmarksUseCase(extractor)

    use_case.execute(b"fake-jpeg-bytes")

    assert extractor.received_frames == [b"fake-jpeg-bytes"]


def test_no_hand_detected_is_a_valid_empty_result_not_an_error() -> None:
    extractor = FakeHandLandmarkExtractor(result=make_detection_result(hand_count=0))
    use_case = ExtractHandLandmarksUseCase(extractor)

    result = use_case.execute(b"frame")

    assert result.detection.hands == ()
    assert result.normalized_hands == ()
    assert result.skipped_degenerate_hand_count == 0


def test_one_hand_detected_is_normalized() -> None:
    extractor = FakeHandLandmarkExtractor(result=make_detection_result(hand_count=1))
    use_case = ExtractHandLandmarksUseCase(extractor)

    result = use_case.execute(b"frame")

    assert len(result.detection.hands) == 1
    assert len(result.normalized_hands) == 1


def test_two_hands_detected_are_both_normalized() -> None:
    extractor = FakeHandLandmarkExtractor(result=make_detection_result(hand_count=2))
    use_case = ExtractHandLandmarksUseCase(extractor)

    result = use_case.execute(b"frame")

    assert len(result.detection.hands) == 2
    assert len(result.normalized_hands) == 2
    handednesses = {hand.handedness for hand in result.normalized_hands}
    assert handednesses == {Handedness.RIGHT, Handedness.LEFT}


def test_degenerate_hand_is_skipped_not_propagated() -> None:
    degenerate_landmarks = tuple(Landmark(1.0, 1.0, 1.0) for _ in range(21))
    degenerate_hand = DetectedHand(
        landmarks=degenerate_landmarks, handedness=Handedness.RIGHT, handedness_confidence=0.9
    )
    detection = HandDetectionResult(
        hands=(degenerate_hand,),
        frame_metadata=FrameMetadata(width=640, height=480, timestamp_ms=0),
    )
    extractor = FakeHandLandmarkExtractor(result=detection)
    use_case = ExtractHandLandmarksUseCase(extractor)

    result = use_case.execute(b"frame")

    assert len(result.detection.hands) == 1  # raw detection preserved
    assert result.normalized_hands == ()  # but not normalized
    assert result.skipped_degenerate_hand_count == 1


def test_port_error_propagates_unwrapped() -> None:
    extractor = FakeHandLandmarkExtractor(error=RuntimeError("port-level failure"))
    use_case = ExtractHandLandmarksUseCase(extractor)

    with pytest.raises(RuntimeError, match="port-level failure"):
        use_case.execute(b"frame")
