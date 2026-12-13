"""Unit tests for GeometricFeatureExtractorV4 (111-dimensional schema v4.0.0).

Verifies the 111-dimensional intrinsic coordinate contract, exact feature ordering,
preservation of V3 features 0–106, and mathematical properties:
  - exactly 111 dimensions
  - schema 4.0.0
  - translation invariance (tolerance < 1e-6)
  - positive uniform-scale invariance (tolerance < 1e-6)
  - 3D rotation invariance (tolerance < 1e-5)
  - handedness canonicalization (mathematically equivalent within numerical tolerance)
  - deterministic output
  - numerical stability
  - degenerate/collinear inputs
  - zero knuckle separation
  - feature-specific denominator fallbacks (Features 107, 108, 109, 110)
  - clamping behavior for angular features
  - model bundle compatibility
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

from asl_translator.domain.recognition.errors import EmptyLandmarksError, InvalidFeatureVectorError
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    SCHEMA_VERSION_V1,
    SCHEMA_VERSION_V2,
    SCHEMA_VERSION_V3,
    SCHEMA_VERSION_V4,
    TOTAL_FEATURE_DIM_V1,
    TOTAL_FEATURE_DIM_V2,
    TOTAL_FEATURE_DIM_V3,
    TOTAL_FEATURE_DIM_V4,
    GeometricFeatureExtractorV1,
    GeometricFeatureExtractorV2,
    GeometricFeatureExtractorV3,
    GeometricFeatureExtractorV4,
)
from asl_translator.infrastructure.ml.model_bundle import load_model_bundle, save_model_bundle
from tests.fixtures.sample_landmarks import make_normalized_hand


@pytest.fixture
def extractor_v4() -> GeometricFeatureExtractorV4:
    return GeometricFeatureExtractorV4()


def test_schema_versions_and_dimensions(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """Validate schema versions/dimensions for V4 while verifying V1-V3 remain intact."""
    assert GeometricFeatureExtractorV1().schema_version == SCHEMA_VERSION_V1 == "1.0.0"
    assert GeometricFeatureExtractorV1().feature_dim == TOTAL_FEATURE_DIM_V1 == 107

    assert GeometricFeatureExtractorV2().schema_version == SCHEMA_VERSION_V2 == "2.0.0"
    assert GeometricFeatureExtractorV2().feature_dim == TOTAL_FEATURE_DIM_V2 == 111

    assert GeometricFeatureExtractorV3().schema_version == SCHEMA_VERSION_V3 == "3.0.0"
    assert GeometricFeatureExtractorV3().feature_dim == TOTAL_FEATURE_DIM_V3 == 111

    assert extractor_v4.schema_version == SCHEMA_VERSION_V4 == "4.0.0"
    assert extractor_v4.feature_dim == TOTAL_FEATURE_DIM_V4 == 111


def test_v4_feature_vector_dimensionality(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """The V4 feature vector must contain exactly 111 finite float features."""
    hand = make_normalized_hand()
    features = extractor_v4.extract_features(hand)

    assert len(features) == TOTAL_FEATURE_DIM_V4 == 111
    assert all(isinstance(f, float) and math.isfinite(f) for f in features)


def test_v4_feature_names_and_ordering() -> None:
    """Feature names list must match total feature dimensionality and exact V4 ordering."""
    v4_names = GeometricFeatureExtractorV4.get_feature_names()

    assert len(v4_names) == TOTAL_FEATURE_DIM_V4 == 111
    assert len(set(v4_names)) == TOTAL_FEATURE_DIM_V4  # All unique

    # First 63 feature names are local coordinates (Group 1)
    assert v4_names[0] == "local_coord_0_x"
    assert v4_names[1] == "local_coord_0_y"
    assert v4_names[2] == "local_coord_0_z"
    assert v4_names[60] == "local_coord_20_x"
    assert v4_names[61] == "local_coord_20_y"
    assert v4_names[62] == "local_coord_20_z"

    # Distances occupy indices 63..88 (Group 2)
    assert v4_names[63] == "dist_0_4"
    assert v4_names[88] == "dist_1_17"

    # Angles occupy indices 89..103 (Group 3)
    assert v4_names[89] == "angle_1_2_to_2_3"
    assert v4_names[102] == "angle_0_17_to_17_18"
    assert v4_names[103] == "angle_mcp_spread_5_0_17"

    # Palm normal components occupy indices 104..106 (Group 4)
    assert v4_names[104] == "palm_normal_x"
    assert v4_names[105] == "palm_normal_y"
    assert v4_names[106] == "palm_normal_z"

    # V4 targeted replacement features occupy indices 107..110 (Group 5)
    assert v4_names[107] == "thumb_distal_index_prox_cos"
    assert v4_names[108] == "thumb_tip_knuckle_clearance"
    assert v4_names[109] == "thumb_abd_cos"
    assert v4_names[110] == "index_middle_crossing_sin"


def test_v4_preserves_v3_features_0_to_106(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """Features 0 through 106 must be preserved identically between V3 and V4."""
    hand = make_normalized_hand()
    extractor_v3 = GeometricFeatureExtractorV3()

    v3_feats = extractor_v3.extract_features_array(hand)
    v4_feats = extractor_v4.extract_features_array(hand)

    # Features 0..106 must be bit-level identical up to floating point precision
    np.testing.assert_allclose(v4_feats[:107], v3_feats[:107], atol=1e-12)

    # In particular, palm normal component 104 is 0.0
    assert abs(float(v4_feats[104])) < 1e-12
    # Components 105 and 106 match V3 exactly
    assert abs(float(v4_feats[105]) - float(v3_feats[105])) < 1e-12
    assert abs(float(v4_feats[106]) - float(v3_feats[106])) < 1e-12


def test_v4_deterministic_extraction(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """Repeated extractions on identical input must produce identical feature arrays."""
    hand = make_normalized_hand()
    feats1 = extractor_v4.extract_features(hand)
    feats2 = extractor_v4.extract_features(hand)

    assert feats1 == feats2


def test_v4_translation_invariance(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """All 111 features in V4 must be strictly invariant to 3D translation."""
    hand_base = make_normalized_hand()
    shift = (10.0, -5.0, 2.5)

    hand_shifted = NormalizedHand(
        landmarks=tuple(
            NormalizedLandmark(x=lm.x + shift[0], y=lm.y + shift[1], z=lm.z + shift[2])
            for lm in hand_base.landmarks
        ),
        handedness=hand_base.handedness,
    )

    feats_base = extractor_v4.extract_features_array(hand_base)
    feats_shifted = extractor_v4.extract_features_array(hand_shifted)

    np.testing.assert_allclose(feats_shifted, feats_base, atol=1e-6)


def test_v4_positive_uniform_scale_invariance(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """All 111 features in V4 must be strictly invariant to positive uniform scaling."""
    hand_base = make_normalized_hand()
    alpha = 2.5

    hand_scaled = NormalizedHand(
        landmarks=tuple(
            NormalizedLandmark(x=lm.x * alpha, y=lm.y * alpha, z=lm.z * alpha)
            for lm in hand_base.landmarks
        ),
        handedness=hand_base.handedness,
    )

    feats_base = extractor_v4.extract_features_array(hand_base)
    feats_scaled = extractor_v4.extract_features_array(hand_scaled)

    np.testing.assert_allclose(feats_scaled, feats_base, atol=1e-6)


def test_v4_3d_rotation_invariance(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """All 111 features in V4 must be invariant to 3D rigid rotations."""
    hand_base = make_normalized_hand()
    raw_coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_base.landmarks])

    test_rotations = [
        Rotation.from_euler("z", 45, degrees=True),
        Rotation.from_euler("xyz", [30, -45, 60], degrees=True),
        Rotation.from_euler("y", 90, degrees=True),
        Rotation.from_rotvec([0.1, -0.2, 0.5]),
    ]

    feats_base = extractor_v4.extract_features_array(hand_base)

    for rot in test_rotations:
        rot_coords = rot.apply(raw_coords)
        hand_rotated = NormalizedHand(
            landmarks=tuple(
                NormalizedLandmark(x=float(c[0]), y=float(c[1]), z=float(c[2])) for c in rot_coords
            ),
            handedness=hand_base.handedness,
        )
        feats_rot = extractor_v4.extract_features_array(hand_rotated)
        np.testing.assert_allclose(feats_rot, feats_base, atol=1e-5)


def test_v4_handedness_canonicalization(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """Mirrored left/right hands must yield mathematically equivalent features."""
    hand_right = make_normalized_hand(handedness=Handedness.RIGHT)

    # Create a mirrored left hand by negating the x coordinates
    hand_left = NormalizedHand(
        landmarks=tuple(NormalizedLandmark(x=-lm.x, y=lm.y, z=lm.z) for lm in hand_right.landmarks),
        handedness=Handedness.LEFT,
    )

    feats_right = extractor_v4.extract_features_array(hand_right)
    feats_left = extractor_v4.extract_features_array(hand_left)

    # After handedness canonicalization, features should be mathematically equivalent
    np.testing.assert_allclose(feats_left, feats_right, atol=1e-6)

    # Explicitly check the 4 replacement features
    assert abs(feats_left[107] - feats_right[107]) < 1e-6
    assert abs(feats_left[108] - feats_right[108]) < 1e-6
    assert abs(feats_left[109] - feats_right[109]) < 1e-6
    assert abs(feats_left[110] - feats_right[110]) < 1e-6


def test_v4_zero_knuckle_separation(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """Feature 108 should fall back to 0.0 when knuckle separation w_knuckle < 1e-6."""
    hand = make_normalized_hand()
    landmarks = list(hand.landmarks)
    # Set Landmark 9 (middle MCP) to equal Landmark 5 (index MCP)
    landmarks[9] = NormalizedLandmark(x=landmarks[5].x, y=landmarks[5].y, z=landmarks[5].z)
    hand_zero_knuckle = NormalizedHand(landmarks=tuple(landmarks), handedness=hand.handedness)

    feats = extractor_v4.extract_features_array(hand_zero_knuckle)
    assert len(feats) == 111
    assert math.isfinite(feats[108])
    assert feats[108] == 0.0


def test_v4_feature_specific_denominator_fallbacks(
    extractor_v4: GeometricFeatureExtractorV4,
) -> None:
    """Features 107, 108, 109, and 110 must fall back to 0.0 when denominators vanish."""
    hand = make_normalized_hand()

    # 1. Feature 107 fallback: p4 == p3 (thumb tip == thumb IP)
    lms_107 = list(hand.landmarks)
    lms_107[4] = NormalizedLandmark(x=lms_107[3].x, y=lms_107[3].y, z=lms_107[3].z)
    feats_107 = extractor_v4.extract_features_array(
        NormalizedHand(landmarks=tuple(lms_107), handedness=hand.handedness)
    )
    assert feats_107[107] == 0.0

    # 1b. Feature 107 fallback: p6 == p5 (index PIP == index MCP)
    lms_107b = list(hand.landmarks)
    lms_107b[6] = NormalizedLandmark(x=lms_107b[5].x, y=lms_107b[5].y, z=lms_107b[5].z)
    feats_107b = extractor_v4.extract_features_array(
        NormalizedHand(landmarks=tuple(lms_107b), handedness=hand.handedness)
    )
    assert feats_107b[107] == 0.0

    # 2. Feature 108 fallback: p9 == p5 (w_knuckle == 0)
    lms_108 = list(hand.landmarks)
    lms_108[9] = NormalizedLandmark(x=lms_108[5].x, y=lms_108[5].y, z=lms_108[5].z)
    feats_108 = extractor_v4.extract_features_array(
        NormalizedHand(landmarks=tuple(lms_108), handedness=hand.handedness)
    )
    assert feats_108[108] == 0.0

    # 3. Feature 109 fallback: p4 == p2 (v_thumb == 0)
    lms_109 = list(hand.landmarks)
    lms_109[4] = NormalizedLandmark(x=lms_109[2].x, y=lms_109[2].y, z=lms_109[2].z)
    feats_109 = extractor_v4.extract_features_array(
        NormalizedHand(landmarks=tuple(lms_109), handedness=hand.handedness)
    )
    assert feats_109[109] == 0.0

    # 4. Feature 110 fallback: p8 == p5 (index tip == index MCP)
    lms_110 = list(hand.landmarks)
    lms_110[8] = NormalizedLandmark(x=lms_110[5].x, y=lms_110[5].y, z=lms_110[5].z)
    feats_110 = extractor_v4.extract_features_array(
        NormalizedHand(landmarks=tuple(lms_110), handedness=hand.handedness)
    )
    assert feats_110[110] == 0.0

    # 4b. Feature 110 fallback: p12 == p9 (middle tip == middle MCP)
    lms_110b = list(hand.landmarks)
    lms_110b[12] = NormalizedLandmark(x=lms_110b[9].x, y=lms_110b[9].y, z=lms_110b[9].z)
    feats_110b = extractor_v4.extract_features_array(
        NormalizedHand(landmarks=tuple(lms_110b), handedness=hand.handedness)
    )
    assert feats_110b[110] == 0.0


def test_v4_clamping_behavior(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """Angular features 107, 109, and 110 must be strictly clamped to [-1.0, 1.0]."""
    hand = make_normalized_hand()
    feats = extractor_v4.extract_features_array(hand)

    assert -1.0 <= feats[107] <= 1.0
    assert -1.0 <= feats[109] <= 1.0
    assert -1.0 <= feats[110] <= 1.0


def test_v4_collinear_and_degenerate_inputs(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """Collinear palm geometry should not raise or return NaNs/Infs."""
    # Collinear hand: all landmarks along x-axis
    collinear_lms = tuple(NormalizedLandmark(x=float(i) * 0.05, y=0.0, z=0.0) for i in range(21))
    hand_collinear = NormalizedHand(landmarks=collinear_lms, handedness=Handedness.RIGHT)

    feats = extractor_v4.extract_features_array(hand_collinear)
    assert len(feats) == 111
    assert all(math.isfinite(f) for f in feats)


def test_v4_numerical_stability_on_noisy_landmarks(
    extractor_v4: GeometricFeatureExtractorV4,
) -> None:
    """Tiny coordinates and small perturbations should yield finite results."""
    rng = np.random.default_rng(42)
    base_coords = np.array([[lm.x, lm.y, lm.z] for lm in make_normalized_hand().landmarks])

    for _ in range(10):
        noise = rng.normal(0, 1e-4, base_coords.shape)
        noisy_coords = base_coords + noise
        noisy_hand = NormalizedHand(
            landmarks=tuple(
                NormalizedLandmark(x=float(c[0]), y=float(c[1]), z=float(c[2]))
                for c in noisy_coords
            ),
            handedness=Handedness.RIGHT,
        )
        feats = extractor_v4.extract_features_array(noisy_hand)
        assert len(feats) == 111
        assert np.all(np.isfinite(feats))


def test_v4_empty_landmarks_raises(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """Empty landmarks tuple must raise EmptyLandmarksError."""
    with pytest.raises(EmptyLandmarksError):
        extractor_v4.extract_features(NormalizedHand(landmarks=(), handedness=Handedness.RIGHT))


def test_v4_invalid_landmark_count_raises(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """Landmark count other than 21 must raise InvalidFeatureVectorError."""
    lms = tuple(NormalizedLandmark(x=0.1, y=0.1, z=0.1) for _ in range(10))
    with pytest.raises(InvalidFeatureVectorError, match="Expected exactly 21 landmarks"):
        extractor_v4.extract_features(NormalizedHand(landmarks=lms, handedness=Handedness.RIGHT))


def test_v4_non_finite_coordinates_raises(extractor_v4: GeometricFeatureExtractorV4) -> None:
    """Non-finite coordinates must raise InvalidFeatureVectorError."""
    hand = make_normalized_hand()
    lms = list(hand.landmarks)
    lms[4] = NormalizedLandmark(x=float("nan"), y=0.5, z=0.5)
    with pytest.raises(InvalidFeatureVectorError, match="non-finite coordinates"):
        extractor_v4.extract_features(
            NormalizedHand(landmarks=tuple(lms), handedness=hand.handedness)
        )


class _DummyPipeline:
    def predict_proba(self, X: list[list[float]]) -> np.ndarray:
        return np.array([[1.0]])


def test_v4_model_bundle_compatibility(tmp_path: Path) -> None:
    """Model bundle with schema version 4.0.0 must save and load without error."""
    bundle_path = tmp_path / "model_bundle_v4.joblib"
    saved_path = save_model_bundle(
        pipeline=_DummyPipeline(),
        feature_names=GeometricFeatureExtractorV4.get_feature_names(),
        classes=["A"],
        file_path=bundle_path,
        feature_schema_version=SCHEMA_VERSION_V4,
    )

    loaded_bundle = load_model_bundle(saved_path)
    assert loaded_bundle["feature_schema_version"] == "4.0.0"
    assert len(loaded_bundle["feature_names"]) == 111
