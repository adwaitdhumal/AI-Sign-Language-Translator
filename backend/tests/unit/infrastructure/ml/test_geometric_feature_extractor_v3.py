"""Unit tests for GeometricFeatureExtractorV3 (111-dimensional schema v3.0.0).

Verifies the 111-dimensional intrinsic coordinate contract, exact feature ordering,
mathematical invariances:
  - translation invariance
  - uniform scale invariance
  - arbitrary rigid 3D rotation invariance (across arbitrary Euler angles)
  - left/right mirror equivalence
  - handedness consistency
  - deterministic axis orientation
  - near-collinear palm geometry fallbacks
  - degenerate palm normal fallbacks
  - noisy landmarks
  - non-finite input validation
  - invalid landmark count validation
  - exact V3 dimensionality and schema version
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation  # type: ignore[import-untyped]

from asl_translator.domain.recognition.errors import EmptyLandmarksError, InvalidFeatureVectorError
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    SCHEMA_VERSION_V1,
    SCHEMA_VERSION_V2,
    SCHEMA_VERSION_V3,
    TOTAL_FEATURE_DIM_V1,
    TOTAL_FEATURE_DIM_V2,
    TOTAL_FEATURE_DIM_V3,
    GeometricFeatureExtractorV1,
    GeometricFeatureExtractorV2,
    GeometricFeatureExtractorV3,
)
from tests.fixtures.sample_landmarks import make_normalized_hand


@pytest.fixture
def extractor_v3() -> GeometricFeatureExtractorV3:
    return GeometricFeatureExtractorV3()


def test_schema_versions_and_dimensions(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """Validate version and dimension attributes for V3 while verifying V1 and V2 remain intact."""
    assert GeometricFeatureExtractorV1().schema_version == SCHEMA_VERSION_V1 == "1.0.0"
    assert GeometricFeatureExtractorV1().feature_dim == TOTAL_FEATURE_DIM_V1 == 107

    assert GeometricFeatureExtractorV2().schema_version == SCHEMA_VERSION_V2 == "2.0.0"
    assert GeometricFeatureExtractorV2().feature_dim == TOTAL_FEATURE_DIM_V2 == 111

    assert extractor_v3.schema_version == SCHEMA_VERSION_V3 == "3.0.0"
    assert extractor_v3.feature_dim == TOTAL_FEATURE_DIM_V3 == 111


def test_v3_feature_vector_dimensionality(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """The V3 feature vector must contain exactly 111 finite float features."""
    hand = make_normalized_hand()
    features = extractor_v3.extract_features(hand)

    assert len(features) == TOTAL_FEATURE_DIM_V3 == 111
    assert all(isinstance(f, float) and math.isfinite(f) for f in features)


def test_v3_feature_names_and_ordering() -> None:
    """Feature names list must match total feature dimensionality and exact ordering."""
    v3_names = GeometricFeatureExtractorV3.get_feature_names()

    assert len(v3_names) == TOTAL_FEATURE_DIM_V3 == 111
    assert len(set(v3_names)) == TOTAL_FEATURE_DIM_V3  # All unique

    # First 63 feature names are local coordinates
    assert v3_names[0] == "local_coord_0_x"
    assert v3_names[1] == "local_coord_0_y"
    assert v3_names[2] == "local_coord_0_z"
    assert v3_names[60] == "local_coord_20_x"
    assert v3_names[61] == "local_coord_20_y"
    assert v3_names[62] == "local_coord_20_z"

    # Distances occupy indices 63..88
    assert v3_names[63] == "dist_0_4"

    # V2/V3 geometric additions occupy indices 107..110
    assert v3_names[107] == "dist_4_5"
    assert v3_names[108] == "dist_4_6"
    assert v3_names[109] == "dist_4_10"
    assert v3_names[110] == "signed_lateral_crossing_8_12"


def test_v3_deterministic_extraction(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """Repeated extractions on identical input must produce bitwise-identical arrays."""
    hand = make_normalized_hand()
    feats1 = extractor_v3.extract_features(hand)
    feats2 = extractor_v3.extract_features(hand)

    assert feats1 == feats2


def test_v3_translation_invariance(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """All 111 features in V3 must be strictly invariant to rigid translation."""
    hand_base = make_normalized_hand()
    shift = (2.5, -4.1, 7.3)

    hand_shifted = NormalizedHand(
        landmarks=tuple(
            NormalizedLandmark(x=lm.x + shift[0], y=lm.y + shift[1], z=lm.z + shift[2])
            for lm in hand_base.landmarks
        ),
        handedness=hand_base.handedness,
    )

    feats_base = extractor_v3.extract_features_array(hand_base)
    feats_shifted = extractor_v3.extract_features_array(hand_shifted)

    # In V3, local coordinates, distances, angles, and palm normal are invariant to translation
    np.testing.assert_allclose(feats_shifted, feats_base, atol=1e-12)


def test_v3_uniform_scale_invariance(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """All 111 features in V3 must be strictly invariant to uniform 3D scaling."""
    hand_base = make_normalized_hand()
    scale_factor = 3.5

    hand_scaled = NormalizedHand(
        landmarks=tuple(
            NormalizedLandmark(x=lm.x * scale_factor, y=lm.y * scale_factor, z=lm.z * scale_factor)
            for lm in hand_base.landmarks
        ),
        handedness=hand_base.handedness,
    )

    feats_base = extractor_v3.extract_features_array(hand_base)
    feats_scaled = extractor_v3.extract_features_array(hand_scaled)

    np.testing.assert_allclose(feats_scaled, feats_base, atol=1e-12)


def test_v3_arbitrary_rigid_3d_rotation_invariance(
    extractor_v3: GeometricFeatureExtractorV3,
) -> None:
    """All 111 features in V3 must be strictly invariant to arbitrary rigid 3D rotations."""
    hand_base = make_normalized_hand()
    feats_base = extractor_v3.extract_features_array(hand_base)

    test_angles = [
        (30, 45, 60),
        (-45, 90, 15),
        (120, -60, 180),
        (0, 0, 90),
        (75, -30, -45),
    ]

    for yaw, pitch, roll in test_angles:
        R_mat = Rotation.from_euler("zyx", [yaw, pitch, roll], degrees=True).as_matrix()

        raw_pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_base.landmarks], dtype=np.float64)
        rot_pts = raw_pts @ R_mat.T

        rot_landmarks = tuple(
            NormalizedLandmark(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in rot_pts
        )
        hand_rotated = NormalizedHand(
            landmarks=rot_landmarks,
            handedness=hand_base.handedness,
        )

        feats_rotated = extractor_v3.extract_features_array(hand_rotated)
        np.testing.assert_allclose(
            feats_rotated,
            feats_base,
            atol=1e-12,
            err_msg=f"Failed 3D rotation invariance at angles ({yaw}, {pitch}, {roll})",
        )


def test_v3_left_right_mirror_equivalence(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """A left hand mirrored across the sagittal plane must produce identical V3 features."""
    hand_right = make_normalized_hand(handedness=Handedness.RIGHT)

    # Mirror landmarks across x-axis (x -> -x) to simulate a natural left hand
    hand_left = NormalizedHand(
        landmarks=tuple(NormalizedLandmark(x=-lm.x, y=lm.y, z=lm.z) for lm in hand_right.landmarks),
        handedness=Handedness.LEFT,
    )

    feats_right = extractor_v3.extract_features_array(hand_right)
    feats_left = extractor_v3.extract_features_array(hand_left)

    np.testing.assert_allclose(feats_left, feats_right, atol=1e-12)


def test_v3_deterministic_axis_orientation(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """The transverse axis ux must always point towards Index MCP (landmark 5)."""
    hand = make_normalized_hand()
    feats = extractor_v3.extract_features_array(hand)

    # Landmark 5 local coordinates are indices 15, 16, 17 (5 * 3)
    # Landmark 17 local coordinates are indices 51, 52, 53 (17 * 3)
    p5_x = feats[5 * 3]
    p17_x = feats[17 * 3]

    # ux points from pinky MCP to index MCP, so p5_x > p17_x always
    assert p5_x > p17_x, f"Expected p5_x ({p5_x}) > p17_x ({p17_x}) along transverse axis"


def test_v3_near_collinear_palm_geometry(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """Near-collinear wrist and MCP landmarks must execute safely without NaN or div-by-zero."""
    landmarks = [NormalizedLandmark(x=0.0, y=float(i) * 0.05, z=0.0) for i in range(21)]
    landmarks[9] = NormalizedLandmark(x=0.0, y=0.5, z=0.0)

    hand_collinear = NormalizedHand(
        landmarks=tuple(landmarks),
        handedness=Handedness.RIGHT,
    )

    feats = extractor_v3.extract_features_array(hand_collinear)
    assert len(feats) == 111
    assert np.all(np.isfinite(feats))


def test_v3_degenerate_zero_norm_fallbacks(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """Identical points at wrist and MCP 9 must gracefully fall back without error."""
    landmarks = [NormalizedLandmark(x=0.0, y=0.0, z=0.0) for _ in range(21)]

    hand_degenerate = NormalizedHand(
        landmarks=tuple(landmarks),
        handedness=Handedness.RIGHT,
    )

    feats = extractor_v3.extract_features_array(hand_degenerate)
    assert len(feats) == 111
    assert np.all(np.isfinite(feats))


def test_v3_noisy_landmarks_stability(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """Adding small Gaussian noise should produce small bounded feature perturbations."""
    hand_base = make_normalized_hand()
    feats_base = extractor_v3.extract_features_array(hand_base)

    np.random.seed(42)
    noise = np.random.normal(0, 1e-4, (21, 3))

    hand_noisy = NormalizedHand(
        landmarks=tuple(
            NormalizedLandmark(x=lm.x + noise[i, 0], y=lm.y + noise[i, 1], z=lm.z + noise[i, 2])
            for i, lm in enumerate(hand_base.landmarks)
        ),
        handedness=hand_base.handedness,
    )

    feats_noisy = extractor_v3.extract_features_array(hand_noisy)
    max_delta = np.max(np.abs(feats_noisy - feats_base))

    assert max_delta < 5e-3


def test_v3_non_finite_coordinate_raises(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """NaN or Inf coordinates must raise InvalidFeatureVectorError."""
    hand = make_normalized_hand()
    nan_landmarks = list(hand.landmarks)
    nan_landmarks[4] = NormalizedLandmark(x=float("nan"), y=0.0, z=0.0)

    hand_nan = NormalizedHand(landmarks=tuple(nan_landmarks), handedness=Handedness.RIGHT)
    with pytest.raises(InvalidFeatureVectorError, match="non-finite"):
        extractor_v3.extract_features(hand_nan)


def test_v3_invalid_landmark_count_raises(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """Hand with fewer or greater than 21 landmarks must raise InvalidFeatureVectorError."""
    hand = make_normalized_hand()
    hand_short = NormalizedHand(landmarks=tuple(hand.landmarks[:20]), handedness=Handedness.RIGHT)
    with pytest.raises(InvalidFeatureVectorError, match="Expected exactly 21"):
        extractor_v3.extract_features(hand_short)


def test_v3_empty_landmarks_raises(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """Empty landmarks list must raise EmptyLandmarksError."""
    hand_empty = NormalizedHand(landmarks=(), handedness=Handedness.RIGHT)
    with pytest.raises(EmptyLandmarksError):
        extractor_v3.extract_features(hand_empty)


def test_v3_orthonormal_basis_properties(extractor_v3: GeometricFeatureExtractorV3) -> None:
    """Intrinsic rotation matrix R must satisfy R @ R.T ≈ I and det(R) ≈ +1.0
    across all standard and degenerate hand conditions.
    """
    eye3 = np.eye(3, dtype=np.float64)

    # 1. Standard hand
    hand = make_normalized_hand()
    coords = extractor_v3._canonicalize_and_validate(hand)
    R, scale = GeometricFeatureExtractorV3.compute_intrinsic_frame(coords)
    np.testing.assert_allclose(R @ R.T, eye3, atol=1e-12)
    assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-12)
    assert scale > 0.0

    # 2. Arbitrary 3D rotations
    test_angles = [
        (15, 30, 45),
        (-60, 120, -45),
        (90, 0, -90),
        (180, 45, 0),
        (-30, -60, -90),
    ]
    for yaw, pitch, roll in test_angles:
        R_rot = Rotation.from_euler("zyx", [yaw, pitch, roll], degrees=True).as_matrix()
        rot_coords = coords @ R_rot.T
        R_res, _ = GeometricFeatureExtractorV3.compute_intrinsic_frame(rot_coords)
        np.testing.assert_allclose(R_res @ R_res.T, eye3, atol=1e-12)
        assert math.isclose(float(np.linalg.det(R_res)), 1.0, abs_tol=1e-12)

    # 3. Collinear / degenerate palm geometry
    collinear_coords = np.zeros((21, 3), dtype=np.float64)
    for i in range(21):
        collinear_coords[i, 1] = float(i) * 0.05
    collinear_coords[9, 1] = 0.5

    R_coll, _ = GeometricFeatureExtractorV3.compute_intrinsic_frame(collinear_coords)
    np.testing.assert_allclose(R_coll @ R_coll.T, eye3, atol=1e-12)
    assert math.isclose(float(np.linalg.det(R_coll)), 1.0, abs_tol=1e-12)

    # 4. Completely degenerate zero landmarks
    zero_coords = np.zeros((21, 3), dtype=np.float64)
    R_zero, scale_zero = GeometricFeatureExtractorV3.compute_intrinsic_frame(zero_coords)
    np.testing.assert_allclose(R_zero @ R_zero.T, eye3, atol=1e-12)
    assert math.isclose(float(np.linalg.det(R_zero)), 1.0, abs_tol=1e-12)
    assert scale_zero == 1.0
