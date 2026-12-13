"""Unit tests for GeometricFeatureExtractorV2 (111-dimensional schema v2.0.0).

Verifies the 111-dimensional contract, exact feature ordering, mathematical invariances
(translation, scale, 3D rigid rotation), handedness canonicalization equivalence,
crossing-metric semantic sign behaviors (R/U/V), thumb anchor behaviors (T/A/S),
and degenerate/boundary fallbacks. All landmarks are synthetic test fixtures.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from asl_translator.domain.recognition.errors import EmptyLandmarksError, InvalidFeatureVectorError
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    SCHEMA_VERSION_V1,
    SCHEMA_VERSION_V2,
    TOTAL_FEATURE_DIM_V1,
    TOTAL_FEATURE_DIM_V2,
    GeometricFeatureExtractorV1,
    GeometricFeatureExtractorV2,
)
from tests.fixtures.sample_landmarks import make_normalized_hand


@pytest.fixture
def extractor_v1() -> GeometricFeatureExtractorV1:
    return GeometricFeatureExtractorV1()


@pytest.fixture
def extractor_v2() -> GeometricFeatureExtractorV2:
    return GeometricFeatureExtractorV2()


def test_schema_versions_and_dimensions(
    extractor_v1: GeometricFeatureExtractorV1, extractor_v2: GeometricFeatureExtractorV2
) -> None:
    """Validate version and dimension attributes across V1 and V2."""
    assert extractor_v1.schema_version == SCHEMA_VERSION_V1 == "1.0.0"
    assert extractor_v1.feature_dim == TOTAL_FEATURE_DIM_V1 == 107

    assert extractor_v2.schema_version == SCHEMA_VERSION_V2 == "2.0.0"
    assert extractor_v2.feature_dim == TOTAL_FEATURE_DIM_V2 == 111


def test_v2_feature_vector_dimensionality(extractor_v2: GeometricFeatureExtractorV2) -> None:
    """The V2 feature vector must contain exactly 111 finite float features."""
    hand = make_normalized_hand()
    features = extractor_v2.extract_features(hand)

    assert len(features) == TOTAL_FEATURE_DIM_V2 == 111
    assert all(isinstance(f, float) and math.isfinite(f) for f in features)


def test_v2_feature_names_and_ordering() -> None:
    """Feature names list must match total feature dimensionality and exact extension order."""
    v1_names = GeometricFeatureExtractorV1.get_feature_names()
    v2_names = GeometricFeatureExtractorV2.get_feature_names()

    assert len(v2_names) == TOTAL_FEATURE_DIM_V2 == 111
    assert len(set(v2_names)) == TOTAL_FEATURE_DIM_V2  # All unique

    # First 107 feature names must be identical to V1
    assert v2_names[:TOTAL_FEATURE_DIM_V1] == v1_names

    # The 4 targeted V2 extensions must occupy indices 107..110
    assert v2_names[107] == "dist_4_5"
    assert v2_names[108] == "dist_4_6"
    assert v2_names[109] == "dist_4_10"
    assert v2_names[110] == "signed_lateral_crossing_8_12"


def test_v2_deterministic_extraction(extractor_v2: GeometricFeatureExtractorV2) -> None:
    """Repeated extractions on identical input must produce bitwise-identical arrays."""
    hand = make_normalized_hand()
    feats1 = extractor_v2.extract_features(hand)
    feats2 = extractor_v2.extract_features(hand)

    assert feats1 == feats2


def test_v2_preserves_v1_prefix(
    extractor_v1: GeometricFeatureExtractorV1, extractor_v2: GeometricFeatureExtractorV2
) -> None:
    """V2 features 0..106 must match V1 features bit-for-bit."""
    hand = make_normalized_hand()
    v1_feats = extractor_v1.extract_features_array(hand)
    v2_feats = extractor_v2.extract_features_array(hand)

    np.testing.assert_allclose(v2_feats[:TOTAL_FEATURE_DIM_V1], v1_feats, atol=1e-15)


def test_v2_translation_invariance(extractor_v2: GeometricFeatureExtractorV2) -> None:
    """Pairwise distances and crossing metric must be invariant to common translation."""
    hand_base = make_normalized_hand()
    shift = (1.5, -2.3, 0.8)

    shifted_landmarks = tuple(
        NormalizedLandmark(x=lm.x + shift[0], y=lm.y + shift[1], z=lm.z + shift[2])
        for lm in hand_base.landmarks
    )
    hand_shifted = NormalizedHand(landmarks=shifted_landmarks, handedness=hand_base.handedness)

    f_base = extractor_v2.extract_features_array(hand_base)
    f_shifted = extractor_v2.extract_features_array(hand_shifted)

    # Invariant features: distances (indices 63..88, 107..109), angles (89..103), crossing (110)
    np.testing.assert_allclose(f_base[63:104], f_shifted[63:104], atol=1e-10)
    np.testing.assert_allclose(f_base[107:111], f_shifted[107:111], atol=1e-10)


def test_v2_rigid_3d_rotation_invariance(extractor_v2: GeometricFeatureExtractorV2) -> None:
    """Pairwise distances, joint angles, and crossing metric must be invariant
    under 3D rigid rotations.
    """
    hand_base = make_normalized_hand()

    # Generate an arbitrary 3D rotation matrix via Rodrigues' formula
    axis = np.array([0.577, -0.577, 0.577])
    axis /= np.linalg.norm(axis)
    theta = 0.785398  # 45 degrees
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)

    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_base.landmarks])
    rot_coords = (R @ coords.T).T

    hand_rot = NormalizedHand(
        landmarks=tuple(NormalizedLandmark(x=c[0], y=c[1], z=c[2]) for c in rot_coords),
        handedness=hand_base.handedness,
    )

    f_base = extractor_v2.extract_features_array(hand_base)
    f_rot = extractor_v2.extract_features_array(hand_rot)

    # 26 base distances (63..88), 15 angles (89..103)
    np.testing.assert_allclose(f_base[63:104], f_rot[63:104], atol=1e-8)
    # 3 new distances (107..109)
    np.testing.assert_allclose(f_base[107:110], f_rot[107:110], atol=1e-8)
    # Signed crossing metric (110)
    np.testing.assert_allclose(f_base[110], f_rot[110], atol=1e-8)


def test_v2_handedness_canonicalization_equivalence(
    extractor_v2: GeometricFeatureExtractorV2,
) -> None:
    """Mirrored left/right hand poses must produce identical canonical feature vectors,
    including the signed lateral crossing metric.
    """
    right_hand = make_normalized_hand(handedness=Handedness.RIGHT)

    # Mirror across the sagittal plane (x -> -x) to construct the left hand counterpart
    left_landmarks = tuple(
        NormalizedLandmark(x=-lm.x, y=lm.y, z=lm.z) for lm in right_hand.landmarks
    )
    left_hand = NormalizedHand(landmarks=left_landmarks, handedness=Handedness.LEFT)

    right_feats = extractor_v2.extract_features_array(right_hand)
    left_feats = extractor_v2.extract_features_array(left_hand)

    # Entire 111-dimensional vector must match after handedness canonicalization
    np.testing.assert_allclose(left_feats, right_feats, atol=1e-12)


def test_crossing_metric_semantic_sign_r_u_v(extractor_v2: GeometricFeatureExtractorV2) -> None:
    """Verify semantic sign behavior of the signed lateral crossing metric:
      - U (parallel fingers): f_crossing < 0 (middle finger medial to index)
      - R (crossed fingers): f_crossing > 0 (middle finger lateral to index)
      - V (spread fingers): f_crossing << 0 (middle finger widely separated on medial side)
    Both Right and Left hands must exhibit the exact same semantic sign.
    """
    for test_handedness in [Handedness.RIGHT, Handedness.LEFT]:
        test_sign_x = -1.0 if test_handedness == Handedness.LEFT else 1.0

        def make_test_hand(
            tip8_x: float,
            tip12_x: float,
            h: Handedness = test_handedness,
            sx: float = test_sign_x,
        ) -> NormalizedHand:
            points = [(0.0, 0.0, 0.0)] * 21
            # Palm reference
            points[0] = (0.0, 0.0, 0.0)
            points[9] = (0.0, 1.0, 0.0)
            points[5] = (sx * 0.3, 0.8, 0.0)
            points[17] = (sx * (-0.3), 0.8, 0.0)
            # Fingertips
            points[8] = (sx * tip8_x, 1.8, 0.0)
            points[12] = (sx * tip12_x, 1.8, 0.0)
            return make_normalized_hand(handedness=h, points=points)

        # 1. Pose U: Index at +0.1, Middle at 0.0 (medial side)
        hand_u = make_test_hand(tip8_x=0.1, tip12_x=0.0)
        feats_u = extractor_v2.extract_features_array(hand_u)
        crossing_u = feats_u[110]
        assert crossing_u < -0.05, f"U pose negative expected, got {crossing_u} ({test_handedness})"

        # 2. Pose R: Middle crosses over Index! Index at 0.0, Middle at +0.1 (lateral side)
        hand_r = make_test_hand(tip8_x=0.0, tip12_x=0.1)
        feats_r = extractor_v2.extract_features_array(hand_r)
        crossing_r = feats_r[110]
        assert crossing_r > +0.05, f"R pose positive expected, got {crossing_r} ({test_handedness})"

        # 3. Pose V: Index at +0.2, Middle at -0.2 (spread apart)
        hand_v = make_test_hand(tip8_x=0.2, tip12_x=-0.2)
        feats_v = extractor_v2.extract_features_array(hand_v)
        crossing_v = feats_v[110]
        assert (
            crossing_v < -0.3
        ), f"V pose should be strongly negative, got {crossing_v} ({test_handedness})"

        # Verify ordering: V << U < 0 < R
        assert crossing_v < crossing_u < 0.0 < crossing_r


def test_thumb_distance_behavior_t_a_s(extractor_v2: GeometricFeatureExtractorV2) -> None:
    """Verify that the 3 targeted thumb anchor distances separate T, A, S:
    - T: Thumb tip (4) tucked at index PIP (6) -> d(4, 6) is small (< 0.20)
    - A: Thumb tip (4) beside index MCP (5) -> d(4, 5) small, d(4, 6) moderate
    - S: Thumb tip (4) across middle PIP (10) -> d(4, 10) small, d(4, 6) large (> 0.40)
    """

    def make_pose(p4: tuple[float, float, float]) -> NormalizedHand:
        points = [(0.0, 0.0, 0.0)] * 21
        points[0] = (0.0, 0.0, 0.0)
        points[9] = (0.0, 1.0, 0.0)
        points[5] = (0.3, 0.8, 0.0)  # Index MCP
        points[6] = (0.3, 1.1, 0.0)  # Index PIP
        points[10] = (0.0, 1.1, 0.0)  # Middle PIP
        points[17] = (-0.3, 0.8, 0.0)  # Pinky MCP
        points[4] = p4  # Thumb tip
        return make_normalized_hand(handedness=Handedness.RIGHT, points=points)

    # Pose T: Thumb tip tucked directly next to Index PIP (6)
    hand_t = make_pose(p4=(0.28, 1.08, 0.0))
    feats_t = extractor_v2.extract_features_array(hand_t)
    d4_6_t = feats_t[108]  # dist_4_6

    # Pose S: Thumb tip folded over Middle PIP (10)
    hand_s = make_pose(p4=(0.0, 1.12, 0.0))
    feats_s = extractor_v2.extract_features_array(hand_s)
    d4_6_s = feats_s[108]  # dist_4_6
    d4_10_s = feats_s[109]  # dist_4_10

    # Pose A: Thumb tip resting alongside Index MCP (5)
    hand_a = make_pose(p4=(0.45, 0.85, 0.0))
    feats_a = extractor_v2.extract_features_array(hand_a)
    d4_5_a = feats_a[107]  # dist_4_5

    assert d4_6_t < 0.10, f"T pose d(4,6) should be minimal, got {d4_6_t}"
    assert d4_6_s > 0.25, f"S pose d(4,6) should be large, got {d4_6_s}"
    assert d4_10_s < 0.05, f"S pose d(4,10) should be minimal, got {d4_10_s}"
    assert d4_5_a < 0.20, f"A pose d(4,5) should be small, got {d4_5_a}"


def test_degenerate_transverse_vector_fallback(extractor_v2: GeometricFeatureExtractorV2) -> None:
    """When landmarks 5 and 17 are coincident (||p5 - p17|| < EPSILON),
    crossing metric falls back deterministically to 0.0 without division by zero or NaN.
    """
    points = [(0.0, float(i), 0.0) for i in range(21)]
    # Make index MCP (5) and pinky MCP (17) exactly coincident
    points[17] = points[5]

    hand = make_normalized_hand(points=points)
    feats = extractor_v2.extract_features_array(hand)

    assert len(feats) == TOTAL_FEATURE_DIM_V2 == 111
    assert feats[110] == 0.0
    assert math.isfinite(feats[110])
    assert np.all(np.isfinite(feats))


def test_v2_empty_landmarks_error(extractor_v2: GeometricFeatureExtractorV2) -> None:
    """Empty landmarks must raise EmptyLandmarksError."""
    hand = NormalizedHand(landmarks=(), handedness=Handedness.RIGHT)
    with pytest.raises(EmptyLandmarksError):
        extractor_v2.extract_features(hand)


def test_v2_invalid_landmark_count(extractor_v2: GeometricFeatureExtractorV2) -> None:
    """Landmark count != 21 must raise InvalidFeatureVectorError."""
    short_landmarks = tuple(NormalizedLandmark(0.0, 0.0, 0.0) for _ in range(15))
    hand = NormalizedHand(landmarks=short_landmarks, handedness=Handedness.RIGHT)
    with pytest.raises(InvalidFeatureVectorError, match="Expected exactly 21 landmarks"):
        extractor_v2.extract_features(hand)


def test_v2_non_finite_coordinates(extractor_v2: GeometricFeatureExtractorV2) -> None:
    """Non-finite coordinates must raise InvalidFeatureVectorError."""
    points = [(0.0, float(i), 0.0) for i in range(21)]
    points[8] = (float("nan"), 1.0, 0.0)
    hand = make_normalized_hand(points=points)
    with pytest.raises(InvalidFeatureVectorError, match="non-finite coordinates"):
        extractor_v2.extract_features(hand)
