"""Unit tests for GeometricFeatureExtractor.

Verifies the 107-dimensional geometric feature extraction contract,
handedness canonicalization, degenerate geometry fallbacks, and boundary conditions.
All test landmarks used here are synthetic test fixtures.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from asl_translator.domain.recognition.errors import EmptyLandmarksError, InvalidFeatureVectorError
from asl_translator.domain.vision.models import (
    DetectedHand,
    Handedness,
    Landmark,
    NormalizedHand,
    NormalizedLandmark,
)
from asl_translator.domain.vision.normalization import normalize_hand
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    TOTAL_FEATURE_DIM,
    GeometricFeatureExtractor,
)
from tests.fixtures.sample_landmarks import make_detected_hand, make_normalized_hand


@pytest.fixture
def extractor() -> GeometricFeatureExtractor:
    return GeometricFeatureExtractor()


def test_feature_vector_dimensionality(extractor: GeometricFeatureExtractor) -> None:
    """The feature vector must contain exactly 107 continuous float features."""
    hand = make_normalized_hand()
    features = extractor.extract_features(hand)

    assert len(features) == TOTAL_FEATURE_DIM
    assert all(isinstance(f, float) and math.isfinite(f) for f in features)


def test_feature_names_match_dimensions() -> None:
    """Feature names list must match the total feature dimensionality."""
    names = GeometricFeatureExtractor.get_feature_names()
    assert len(names) == TOTAL_FEATURE_DIM
    assert len(set(names)) == TOTAL_FEATURE_DIM  # All unique


def test_feature_extraction_determinism(extractor: GeometricFeatureExtractor) -> None:
    """Repeated calls with identical landmarks must yield bitwise-identical features."""
    hand = make_normalized_hand()
    feats1 = extractor.extract_features(hand)
    feats2 = extractor.extract_features(hand)

    assert feats1 == feats2


def test_handedness_canonicalization(extractor: GeometricFeatureExtractor) -> None:
    """A left hand with mirrored x-coordinates must produce the identical feature vector
    as the corresponding right hand posture after canonicalization.
    """
    # Create base synthetic points for a right hand
    right_hand = make_normalized_hand(handedness=Handedness.RIGHT)

    # Mirror x-coordinates across the sagittal plane for the left hand
    left_landmarks = tuple(
        NormalizedLandmark(x=-lm.x, y=lm.y, z=lm.z) for lm in right_hand.landmarks
    )
    left_hand = NormalizedHand(landmarks=left_landmarks, handedness=Handedness.LEFT)

    right_features = extractor.extract_features(right_hand)
    left_features = extractor.extract_features(left_hand)

    # All 107 features must match closely within floating point tolerance
    np.testing.assert_allclose(left_features, right_features, atol=1e-12)


def test_unknown_handedness_treated_as_canonical(extractor: GeometricFeatureExtractor) -> None:
    """Handedness.UNKNOWN must be treated deterministically as canonical right orientation."""
    hand_right = make_normalized_hand(handedness=Handedness.RIGHT)
    hand_unknown = NormalizedHand(landmarks=hand_right.landmarks, handedness=Handedness.UNKNOWN)

    feats_right = extractor.extract_features(hand_right)
    feats_unknown = extractor.extract_features(hand_unknown)

    assert feats_right == feats_unknown


def test_degenerate_palm_plane_fallback(extractor: GeometricFeatureExtractor) -> None:
    """When landmarks 0, 5, and 17 are collinear or coincident, palm normal falls back
    deterministically to [0.0, 0.0, 1.0] without NaN, Inf, or error.
    """
    # Create synthetic collinear points where wrist (0), index MCP (5), and pinky MCP (17)
    # lie strictly on the y-axis
    points = [(0.0, float(i), 0.0) for i in range(21)]
    degenerate_hand = make_normalized_hand(points=points)

    features = extractor.extract_features(degenerate_hand)

    assert len(features) == TOTAL_FEATURE_DIM
    assert all(math.isfinite(f) for f in features)

    # The last 3 features are the palm normal coordinates: must equal [0.0, 0.0, 1.0]
    palm_normal = features[-3:]
    assert palm_normal == [0.0, 0.0, 1.0]


def test_zero_length_segments_joint_angles(extractor: GeometricFeatureExtractor) -> None:
    """Coincident joints in skeletal segments must yield cosine fallback 1.0 (0-deg deflection)
    without division-by-zero or non-finite values.
    """
    # Create hand where index MCP (5) and PIP (6) are coincident
    base_hand = make_normalized_hand()
    modified_lms = list(base_hand.landmarks)
    # Set index PIP (6) identical to index MCP (5)
    modified_lms[6] = NormalizedLandmark(
        x=modified_lms[5].x, y=modified_lms[5].y, z=modified_lms[5].z
    )

    hand = NormalizedHand(landmarks=tuple(modified_lms), handedness=Handedness.RIGHT)
    features = extractor.extract_features(hand)

    assert len(features) == TOTAL_FEATURE_DIM
    assert all(math.isfinite(f) for f in features)


def test_inter_finger_mcp_spread_angle(extractor: GeometricFeatureExtractor) -> None:
    """MCP spread angle must be computed from wrist-origin vectors v(0->5) and v(0->17)."""
    # Construct orthogonal vectors: v(0->5) along +X, v(0->17) along +Y
    points = [(0.0, 0.0, 0.0)] * 21
    points[5] = (1.0, 0.0, 0.0)  # Index MCP
    points[17] = (0.0, 1.0, 0.0)  # Pinky MCP
    points[9] = (0.0, 0.0, 1.0)  # Middle MCP
    hand = make_normalized_hand(points=points)

    features = extractor.extract_features(hand)

    # Dot product of orthogonal vectors is 0.0 (angle = 90 deg, cos = 0.0)
    # MCP spread feature is feature index 63 + 26 + 14 = 103
    mcp_spread_cos = features[63 + 26 + 14]
    assert abs(mcp_spread_cos - 0.0) < 1e-6


def test_empty_landmarks_raises_error(extractor: GeometricFeatureExtractor) -> None:
    """Empty landmarks tuple must raise EmptyLandmarksError."""
    empty_hand = NormalizedHand(landmarks=(), handedness=Handedness.RIGHT)
    with pytest.raises(EmptyLandmarksError, match="empty hand landmarks"):
        extractor.extract_features(empty_hand)


def test_invalid_landmark_count_raises_error(extractor: GeometricFeatureExtractor) -> None:
    """Landmark count other than 21 must raise InvalidFeatureVectorError."""
    # 20 landmarks instead of 21
    short_landmarks = tuple(NormalizedLandmark(0.0, 0.0, 0.0) for _ in range(20))
    short_hand = NormalizedHand(landmarks=short_landmarks, handedness=Handedness.RIGHT)

    with pytest.raises(InvalidFeatureVectorError, match="Expected exactly 21 landmarks"):
        extractor.extract_features(short_hand)


def test_non_finite_coordinates_raises_error(extractor: GeometricFeatureExtractor) -> None:
    """Non-finite coordinates (NaN/Inf) must raise InvalidFeatureVectorError."""
    base_hand = make_normalized_hand()
    bad_lms = list(base_hand.landmarks)
    bad_lms[4] = NormalizedLandmark(x=float("nan"), y=0.0, z=0.0)

    hand = NormalizedHand(landmarks=tuple(bad_lms), handedness=Handedness.RIGHT)
    with pytest.raises(InvalidFeatureVectorError, match="non-finite coordinates"):
        extractor.extract_features(hand)


def test_end_to_end_normalization_boundary_pipeline(extractor: GeometricFeatureExtractor) -> None:
    """Raw detected hands translated and scaled in image space must produce consistent
    normalized features across the Stage 2 normalization -> Stage 3 feature extraction pipeline.
    """
    # Hand at origin with scale 1.0
    hand_close = make_detected_hand()
    # Same hand translated and scaled (e.g. signer moved further and to the side)
    landmarks_far = tuple(
        Landmark(x=lm.x * 0.5 + 0.3, y=lm.y * 0.5 + 0.2, z=lm.z * 0.5 - 0.1)
        for lm in hand_close.landmarks
    )
    hand_far = DetectedHand(
        landmarks=landmarks_far,
        handedness=Handedness.RIGHT,
        handedness_confidence=0.95,
    )

    # Pass both through Stage 2 normalization
    norm_close = normalize_hand(hand_close)
    norm_far = normalize_hand(hand_far)

    # Extract Stage 3 features
    feats_close = extractor.extract_features(norm_close)
    feats_far = extractor.extract_features(norm_far)

    # Pairwise distances (indices 63 to 89) and joint angle cosines (indices 89 to 104)
    # must be invariant to translation and scale
    distances_close = feats_close[63:89]
    distances_far = feats_far[63:89]
    np.testing.assert_allclose(distances_far, distances_close, rtol=1e-5, atol=1e-5)

    angles_close = feats_close[89:104]
    angles_far = feats_far[89:104]
    np.testing.assert_allclose(angles_far, angles_close, rtol=1e-5, atol=1e-5)
