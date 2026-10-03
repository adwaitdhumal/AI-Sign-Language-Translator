"""Deterministic geometric feature extractor for hand landmarks.

Transforms a domain NormalizedHand (21 3D landmarks) into a canonical,
107-dimensional continuous feature vector suitable for classical ML inference.
"""

from __future__ import annotations

import math
from typing import ClassVar, Final

import numpy as np

from asl_translator.domain.recognition.errors import EmptyLandmarksError, InvalidFeatureVectorError
from asl_translator.domain.vision.models import Handedness, NormalizedHand

EXPECTED_LANDMARK_COUNT: Final[int] = 21
EPSILON: Final[float] = 1e-6

SCHEMA_VERSION_V1: Final[str] = "1.0.0"
TOTAL_FEATURE_DIM_V1: Final[int] = 107
TOTAL_FEATURE_DIM: Final[int] = TOTAL_FEATURE_DIM_V1

SCHEMA_VERSION_V2: Final[str] = "2.0.0"
TOTAL_FEATURE_DIM_V2: Final[int] = 111

SCHEMA_VERSION_V3: Final[str] = "3.0.0"
TOTAL_FEATURE_DIM_V3: Final[int] = 111

SCHEMA_VERSION_V4: Final[str] = "4.0.0"
TOTAL_FEATURE_DIM_V4: Final[int] = 111


# 26 pairwise distance landmark index pairs (spec Section 6):
# 5 fingertip-to-wrist, 4 adjacent tips, 6 non-adjacent tips,
# 4 fingertip-to-palm-center (MCP 9), 5 fingertip-to-own-base-MCP, 2 palm spans.
KEY_DISTANCE_PAIRS: Final[tuple[tuple[int, int], ...]] = (
    # Fingertip to wrist (0)
    (0, 4),
    (0, 8),
    (0, 12),
    (0, 16),
    (0, 20),
    # Adjacent fingertips
    (4, 8),
    (8, 12),
    (12, 16),
    (16, 20),
    # Non-adjacent fingertips
    (4, 12),
    (4, 16),
    (4, 20),
    (8, 16),
    (8, 20),
    (12, 20),
    # Fingertip to palm center (MCP 9)
    (9, 4),
    (9, 8),
    (9, 16),
    (9, 20),
    # Fingertip to own base MCP
    (2, 4),  # Thumb: MCP 2 to TIP 4
    (5, 8),  # Index: MCP 5 to TIP 8
    (9, 12),  # Middle: MCP 9 to TIP 12
    (13, 16),  # Ring: MCP 13 to TIP 16
    (17, 20),  # Pinky: MCP 17 to TIP 20
    # Palm structural spans
    (5, 17),  # Outer base MCP width
    (1, 17),  # Diagonal palm span (Thumb CMC 1 to Pinky MCP 17)
)

# 14 consecutive skeletal segment pairs: (u_start, u_end, v_start, v_end)
# u = p[u_end] - p[u_start], v = p[v_end] - p[v_start]
SKELETAL_ANGLE_SEGMENTS: Final[tuple[tuple[int, int, int, int], ...]] = (
    # Thumb (2)
    (1, 2, 2, 3),
    (2, 3, 3, 4),
    # Index (3)
    (5, 6, 6, 7),
    (6, 7, 7, 8),
    (0, 5, 5, 6),
    # Middle (3)
    (9, 10, 10, 11),
    (10, 11, 11, 12),
    (0, 9, 9, 10),
    # Ring (3)
    (13, 14, 14, 15),
    (14, 15, 15, 16),
    (0, 13, 13, 14),
    # Pinky (3)
    (17, 18, 18, 19),
    (18, 19, 19, 20),
    (0, 17, 17, 18),
)


class GeometricFeatureExtractor:
    """Extracts a 107-dimensional deterministic feature representation from a NormalizedHand.

    This corresponds to schema version 1.0.0 (V1).
    """

    schema_version: ClassVar[str] = SCHEMA_VERSION_V1
    feature_dim: ClassVar[int] = TOTAL_FEATURE_DIM_V1

    def extract_features(self, hand: NormalizedHand) -> list[float]:
        """Transform NormalizedHand into a 107-dimensional feature vector.

        Args:
            hand: Verified NormalizedHand from Stage 2.

        Returns:
            A list of 107 float values.

        Raises:
            EmptyLandmarksError: If hand has no landmarks.
            InvalidFeatureVectorError: If landmark count != 21 or contains non-finite coordinates.
        """
        arr = self.extract_features_array(hand)
        return [float(x) for x in arr.tolist()]

    def extract_features_array(self, hand: NormalizedHand) -> np.ndarray:
        """Vectorized feature extraction returning a NumPy float64 array of shape (107,)."""
        if not hand.landmarks:
            raise EmptyLandmarksError("Cannot extract features from empty hand landmarks.")

        if len(hand.landmarks) != EXPECTED_LANDMARK_COUNT:
            raise InvalidFeatureVectorError(
                f"Expected exactly {EXPECTED_LANDMARK_COUNT} landmarks, got {len(hand.landmarks)}."
            )

        # 1. Parse coordinates into (21, 3) matrix
        coords = np.empty((EXPECTED_LANDMARK_COUNT, 3), dtype=np.float64)
        for i, lm in enumerate(hand.landmarks):
            if not (math.isfinite(lm.x) and math.isfinite(lm.y) and math.isfinite(lm.z)):
                raise InvalidFeatureVectorError(
                    f"Landmark {i} has non-finite coordinates: ({lm.x}, {lm.y}, {lm.z})"
                )
            coords[i, 0] = lm.x
            coords[i, 1] = lm.y
            coords[i, 2] = lm.z

        # 2. Handedness Canonicalization (Right-Hand Canonicalization)
        # If LEFT hand: mirror x-axis across the sagittal plane (x -> -x).
        # RIGHT or UNKNOWN remain unchanged.
        if hand.handedness == Handedness.LEFT:
            coords[:, 0] = -coords[:, 0]

        features: list[float] = []

        # Feature Group 1: 63 Normalized Cartesian Coordinates
        features.extend(coords.ravel().tolist())

        # Feature Group 2: 26 Pairwise Euclidean Distances
        for i, j in KEY_DISTANCE_PAIRS:
            diff = coords[i] - coords[j]
            dist = float(np.linalg.norm(diff))
            features.append(dist)

        # Feature Group 3: 15 Joint Angle Cosines
        # 14 segment-pair angles:
        for u_s, u_e, v_s, v_e in SKELETAL_ANGLE_SEGMENTS:
            u = coords[u_e] - coords[u_s]
            v = coords[v_e] - coords[v_s]
            cos_angle = self._compute_cosine(u, v)
            features.append(cos_angle)

        # 1 Inter-finger MCP spread: angle between v(0->5) and v(0->17) originating at wrist
        v_0_5 = coords[5] - coords[0]
        v_0_17 = coords[17] - coords[0]
        cos_mcp_spread = self._compute_cosine(v_0_5, v_0_17)
        features.append(cos_mcp_spread)

        # Feature Group 4: 3 Palm Normal Vector coordinates
        # n_raw = v(0->5) x v(0->17)
        n_raw = np.cross(v_0_5, v_0_17)
        norm_mag = float(np.linalg.norm(n_raw))
        if norm_mag < EPSILON:
            # Degenerate case fallback: canonical unit normal along z-axis
            n_palm = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            n_palm = n_raw / norm_mag

        features.extend(n_palm.tolist())

        if len(features) != TOTAL_FEATURE_DIM:
            raise InvalidFeatureVectorError(
                f"Computed feature vector has unexpected length: "
                f"{len(features)} != {TOTAL_FEATURE_DIM}"
            )

        return np.asarray(features, dtype=np.float64)

    @staticmethod
    def _compute_cosine(u: np.ndarray, v: np.ndarray) -> float:
        """Compute cosine between vectors u and v with numerical stability fallback."""
        norm_u = float(np.linalg.norm(u))
        norm_v = float(np.linalg.norm(v))
        if norm_u < EPSILON or norm_v < EPSILON:
            return 1.0  # Deterministic 0-degree deflection fallback

        dot_val = float(np.dot(u, v))
        cos_val = dot_val / (norm_u * norm_v)
        # Clamp to [-1.0, 1.0] to prevent floating point overshoot
        return float(max(-1.0, min(1.0, cos_val)))

    @staticmethod
    def get_feature_names() -> list[str]:
        """Return the 107 standard feature names for the Stage 3 schema."""
        names: list[str] = []

        # 1. 63 coordinates
        for i in range(EXPECTED_LANDMARK_COUNT):
            names.append(f"coord_{i}_x")
            names.append(f"coord_{i}_y")
            names.append(f"coord_{i}_z")

        # 2. 26 distances
        for i, j in KEY_DISTANCE_PAIRS:
            names.append(f"dist_{i}_{j}")

        # 3. 15 joint angle cosines
        for u_s, u_e, v_s, v_e in SKELETAL_ANGLE_SEGMENTS:
            names.append(f"angle_{u_s}_{u_e}_to_{v_s}_{v_e}")
        names.append("angle_mcp_spread_5_0_17")

        # 4. 3 palm normal coordinates
        names.extend(["palm_normal_x", "palm_normal_y", "palm_normal_z"])

        return names


GeometricFeatureExtractorV1 = GeometricFeatureExtractor


class GeometricFeatureExtractorV2(GeometricFeatureExtractor):
    """Extracts a 111-dimensional deterministic feature representation from a NormalizedHand (V2).

    Extends V1 (107 features) with 4 targeted geometric descriptors:
      1. dist_4_5: ||p4 - p5|| (Thumb Tip to Index MCP)
      2. dist_4_6: ||p4 - p6|| (Thumb Tip to Index PIP)
      3. dist_4_10: ||p4 - p10|| (Thumb Tip to Middle PIP)
      4. signed_lateral_crossing_8_12: (p12 - p8) . ((p5 - p17) / ||p5 - p17||)
    """

    schema_version: ClassVar[str] = SCHEMA_VERSION_V2
    feature_dim: ClassVar[int] = TOTAL_FEATURE_DIM_V2

    def extract_features(self, hand: NormalizedHand) -> list[float]:
        """Transform NormalizedHand into a 111-dimensional feature vector.

        Args:
            hand: Verified NormalizedHand from Stage 2.

        Returns:
            A list of 111 float values.
        """
        arr = self.extract_features_array(hand)
        return [float(x) for x in arr.tolist()]

    def extract_features_array(self, hand: NormalizedHand) -> np.ndarray:
        """Vectorized feature extraction returning a NumPy float64 array of shape (111,)."""
        v1_features = super().extract_features_array(hand)

        # Reconstruct canonicalized (21, 3) coordinate matrix from first 63 features
        coords = v1_features[: EXPECTED_LANDMARK_COUNT * 3].reshape(EXPECTED_LANDMARK_COUNT, 3)

        # 1. d(4, 5) = ||p4 - p5|| (Thumb Tip to Index MCP)
        d_4_5 = float(np.linalg.norm(coords[4] - coords[5]))

        # 2. d(4, 6) = ||p4 - p6|| (Thumb Tip to Index PIP)
        d_4_6 = float(np.linalg.norm(coords[4] - coords[6]))

        # 3. d(4, 10) = ||p4 - p10|| (Thumb Tip to Middle PIP)
        d_4_10 = float(np.linalg.norm(coords[4] - coords[10]))

        # 4. Signed lateral finger-crossing metric:
        # u_transverse = (p5 - p17) / ||p5 - p17||
        # delta = p12 - p8
        # f_crossing = delta . u_transverse
        v_transverse = coords[5] - coords[17]
        norm_transverse = float(np.linalg.norm(v_transverse))
        if norm_transverse < EPSILON:
            # Degenerate case fallback: safe deterministic 0.0
            f_crossing = 0.0
        else:
            u_transverse = v_transverse / norm_transverse
            delta_8_12 = coords[12] - coords[8]
            f_crossing = float(np.dot(delta_8_12, u_transverse))

        v2_features = np.empty(TOTAL_FEATURE_DIM_V2, dtype=np.float64)
        v2_features[:TOTAL_FEATURE_DIM_V1] = v1_features
        v2_features[107] = d_4_5
        v2_features[108] = d_4_6
        v2_features[109] = d_4_10
        v2_features[110] = f_crossing

        if not np.all(np.isfinite(v2_features)):
            raise InvalidFeatureVectorError("V2 feature vector contains non-finite values.")

        return v2_features

    @staticmethod
    def get_feature_names() -> list[str]:
        """Return the 111 standard feature names for the Stage 3 V2 schema."""
        return GeometricFeatureExtractor.get_feature_names() + [
            "dist_4_5",
            "dist_4_6",
            "dist_4_10",
            "signed_lateral_crossing_8_12",
        ]


class GeometricFeatureExtractorV3(GeometricFeatureExtractor):
    """Extracts a 111-dimensional intrinsic-coordinate representation from a NormalizedHand (V3).

    Transforms the 63 normalized landmark coordinates from the extrinsic camera frame
    into a deterministic intrinsic local hand coordinate frame:
      - Origin: Wrist (Landmark 0)
      - Longitudinal axis (uy): Unit vector from Wrist (0) to Middle MCP (9)
      - Palm normal (uz): Gram-Schmidt orthogonalized palm normal from (p5 - p0) x (p17 - p0)
      - Transverse axis (ux): uy x uz, directed towards radial Index MCP (5)

    Features:
      - 0..62: 21 3D local coordinates p_i^* = R @ p_i (rotation, scale, translation invariant)
      - 63..88: 26 pairwise Euclidean distances (invariant)
      - 89..103: 15 skeletal joint angles (invariant)
      - 104..106: Local palm normal vector R @ n_palm (invariant)
      - 107: dist_4_5: ||p4^* - p5^*|| (Thumb Tip to Index MCP)
      - 108: dist_4_6: ||p4^* - p6^*|| (Thumb Tip to Index PIP)
      - 109: dist_4_10: ||p4^* - p10^*|| (Thumb Tip to Middle PIP)
      - 110: signed_lateral_crossing_8_12: p12_x^* - p8_x^* (transverse displacement)
    """

    schema_version: ClassVar[str] = SCHEMA_VERSION_V3
    feature_dim: ClassVar[int] = TOTAL_FEATURE_DIM_V3

    def extract_features(self, hand: NormalizedHand) -> list[float]:
        """Transform NormalizedHand into a 111-dimensional feature vector.

        Args:
            hand: Verified NormalizedHand from Stage 2.

        Returns:
            A list of 111 float values.
        """
        arr = self.extract_features_array(hand)
        return [float(x) for x in arr.tolist()]

    def _canonicalize_and_validate(self, hand: NormalizedHand) -> np.ndarray:
        """Validate input landmarks and apply right-hand sagittal canonicalization."""
        if not hand.landmarks:
            raise EmptyLandmarksError("Cannot extract features from empty hand landmarks.")

        if len(hand.landmarks) != EXPECTED_LANDMARK_COUNT:
            raise InvalidFeatureVectorError(
                f"Expected exactly {EXPECTED_LANDMARK_COUNT} landmarks, got {len(hand.landmarks)}."
            )

        coords = np.empty((EXPECTED_LANDMARK_COUNT, 3), dtype=np.float64)
        for i, lm in enumerate(hand.landmarks):
            if not (math.isfinite(lm.x) and math.isfinite(lm.y) and math.isfinite(lm.z)):
                raise InvalidFeatureVectorError(
                    f"Landmark {i} has non-finite coordinates: ({lm.x}, {lm.y}, {lm.z})"
                )
            coords[i, 0] = lm.x
            coords[i, 1] = lm.y
            coords[i, 2] = lm.z

        # Handedness Canonicalization (Right-Hand Canonicalization)
        if hand.handedness == Handedness.LEFT:
            coords[:, 0] = -coords[:, 0]

        return coords

    @staticmethod
    def compute_intrinsic_frame(coords: np.ndarray) -> tuple[np.ndarray, float]:
        """Compute the intrinsic hand coordinate basis matrix R and palm scale.

        Returns:
            R: (3, 3) right-handed orthonormal rotation matrix with rows [ux, uy, uz]
               such that R @ R.T = I and det(R) = +1.0.
            scale: longitudinal palm scale ||p9 - p0||.
        """
        p0 = coords[0]
        p9 = coords[9]
        p5 = coords[5]
        p17 = coords[17]

        # 1. Longitudinal axis (uy): Wrist (0) to Middle MCP (9)
        vy = p9 - p0
        scale = float(np.linalg.norm(vy))
        if scale < EPSILON:
            scale = 1.0
            uy = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            uy = vy / scale

        # 2. Palm normal vector (uz): (p5 - p0) x (p17 - p0)
        v1 = p5 - p0
        v2 = p17 - p0
        npalm = np.cross(v1, v2)
        norm_palm = float(np.linalg.norm(npalm))
        if norm_palm < EPSILON:
            candidate = (
                np.array([0.0, 0.0, 1.0], dtype=np.float64)
                if abs(float(uy[2])) < 0.9
                else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            )
            npalm = np.cross(uy, candidate)
            norm_palm = float(np.linalg.norm(npalm))
            if norm_palm < EPSILON:
                npalm = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            else:
                npalm = npalm / norm_palm
        else:
            npalm = npalm / norm_palm

        # Gram-Schmidt orthogonalization against uy
        vz = npalm - float(np.dot(npalm, uy)) * uy
        norm_z = float(np.linalg.norm(vz))
        if norm_z < EPSILON:
            candidate = (
                np.array([0.0, 0.0, 1.0], dtype=np.float64)
                if abs(float(uy[2])) < 0.9
                else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            )
            vz = np.cross(uy, candidate)
            norm_z = float(np.linalg.norm(vz))
            uz = vz / (norm_z if norm_z > EPSILON else 1.0)
        else:
            uz = vz / norm_z

        # 3. Transverse axis (ux): Right-handed cross product uy x uz
        ux = np.cross(uy, uz)
        norm_x = float(np.linalg.norm(ux))
        if norm_x > EPSILON:
            ux = ux / norm_x

        # Orientation check: ux must point towards radial side (Index MCP 5)
        if float(np.dot(ux, p5 - p17)) < 0.0:
            ux = -ux
            uz = -uz

        # Rotation matrix from camera frame to intrinsic hand frame
        R = np.vstack([ux, uy, uz])  # shape (3, 3)
        return R, scale

    def extract_features_array(self, hand: NormalizedHand) -> np.ndarray:
        """Extract a 111-dimensional geometric feature vector in local intrinsic coordinates."""
        coords = self._canonicalize_and_validate(hand)
        p0 = coords[0]

        # Compute Intrinsic Hand Coordinate Basis
        R, scale = self.compute_intrinsic_frame(coords)

        # Intrinsic local coordinates normalized by wrist origin and palm scale
        local_coords = ((coords - p0) / scale) @ R.T  # shape (21, 3)

        features = np.empty(TOTAL_FEATURE_DIM_V3, dtype=np.float64)

        # Feature Group 1: 63 Local Coordinates (p0* .. p20*)
        features[: EXPECTED_LANDMARK_COUNT * 3] = local_coords.ravel()

        # Feature Group 2: 26 Pairwise Euclidean Distances
        offset = EXPECTED_LANDMARK_COUNT * 3
        for idx, (i, j) in enumerate(KEY_DISTANCE_PAIRS):
            features[offset + idx] = float(np.linalg.norm(local_coords[i] - local_coords[j]))

        # Feature Group 3: 15 Skeletal Joint Angles
        offset += len(KEY_DISTANCE_PAIRS)
        for idx, (u_s, u_e, v_s, v_e) in enumerate(SKELETAL_ANGLE_SEGMENTS):
            u_vec = local_coords[u_e] - local_coords[u_s]
            v_vec = local_coords[v_e] - local_coords[v_s]
            norm_u = float(np.linalg.norm(u_vec))
            norm_v = float(np.linalg.norm(v_vec))
            if norm_u < EPSILON or norm_v < EPSILON:
                cos_theta = 0.0
            else:
                cos_theta = float(np.dot(u_vec, v_vec) / (norm_u * norm_v))
                cos_theta = max(-1.0, min(1.0, cos_theta))
            features[offset + idx] = cos_theta

        # Outer MCP spread angle (5 - 0 - 17)
        u_palm = local_coords[5] - local_coords[0]
        v_palm = local_coords[17] - local_coords[0]
        norm_up = float(np.linalg.norm(u_palm))
        norm_vp = float(np.linalg.norm(v_palm))
        if norm_up < EPSILON or norm_vp < EPSILON:
            cos_spread = 0.0
        else:
            cos_spread = float(np.dot(u_palm, v_palm) / (norm_up * norm_vp))
            cos_spread = max(-1.0, min(1.0, cos_spread))
        features[offset + len(SKELETAL_ANGLE_SEGMENTS)] = cos_spread

        # Feature Group 4: 3 Local Palm Normal Coordinates
        offset += len(SKELETAL_ANGLE_SEGMENTS) + 1
        n_raw = np.cross(local_coords[5] - local_coords[0], local_coords[17] - local_coords[0])
        norm_n = float(np.linalg.norm(n_raw))
        if norm_n < EPSILON:
            n_local = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            n_local = n_raw / norm_n
        features[offset] = float(n_local[0])
        features[offset + 1] = float(n_local[1])
        features[offset + 2] = float(n_local[2])

        # Feature Group 5: 4 V2/V3 additions
        offset += 3
        features[offset] = float(np.linalg.norm(local_coords[4] - local_coords[5]))
        features[offset + 1] = float(np.linalg.norm(local_coords[4] - local_coords[6]))
        features[offset + 2] = float(np.linalg.norm(local_coords[4] - local_coords[10]))
        features[offset + 3] = float(local_coords[12, 0] - local_coords[8, 0])

        if not np.all(np.isfinite(features)):
            raise InvalidFeatureVectorError("V3 feature vector contains non-finite values.")

        return features

    @staticmethod
    def get_feature_names() -> list[str]:
        """Return the 111 standard feature names for the Stage 3 V3 schema."""
        names: list[str] = []
        for i in range(EXPECTED_LANDMARK_COUNT):
            names.extend([f"local_coord_{i}_x", f"local_coord_{i}_y", f"local_coord_{i}_z"])
        for i, j in KEY_DISTANCE_PAIRS:
            names.append(f"dist_{i}_{j}")
        for u_s, u_e, v_s, v_e in SKELETAL_ANGLE_SEGMENTS:
            names.append(f"angle_{u_s}_{u_e}_to_{v_s}_{v_e}")
        names.append("angle_mcp_spread_5_0_17")
        names.extend(["palm_normal_x", "palm_normal_y", "palm_normal_z"])
        names.extend(
            [
                "dist_4_5",
                "dist_4_6",
                "dist_4_10",
                "signed_lateral_crossing_8_12",
            ]
        )
        return names


class GeometricFeatureExtractorV4(GeometricFeatureExtractorV3):
    """Extracts a 111-dimensional intrinsic-coordinate representation from a NormalizedHand (V4).

    Conforms to schema version 4.0.0 specified in STAGE_03_V4_FEATURE_DESIGN.md:
      - 0..62: 21 3D local coordinates p_i^* = (1/s) R (p_i - p0) (retained from V3)
      - 63..88: 26 pairwise Euclidean distances (retained from V3)
      - 89..103: 15 skeletal joint angles + MCP spread (retained from V3)
      - 104..106: Local palm normal components (retained from V3)
      - 107: thumb_distal_index_prox_cos (replaces dist_4_6)
      - 108: thumb_tip_knuckle_clearance (replaces dist_4_5)
      - 109: thumb_abd_cos (replaces dist_4_10)
      - 110: index_middle_crossing_sin (replaces signed_lateral_crossing_8_12)
    """

    schema_version: ClassVar[str] = SCHEMA_VERSION_V4
    feature_dim: ClassVar[int] = TOTAL_FEATURE_DIM_V4

    def extract_features(self, hand: NormalizedHand) -> list[float]:
        """Transform NormalizedHand into a 111-dimensional feature vector.

        Args:
            hand: Verified NormalizedHand from Stage 2.

        Returns:
            A list of 111 float values conforming to schema 4.0.0.
        """
        arr = self.extract_features_array(hand)
        return [float(x) for x in arr.tolist()]

    def extract_features_array(self, hand: NormalizedHand) -> np.ndarray:
        """Extract a 111-dim geometric feature vector in local intrinsic coordinates (V4)."""
        coords = self._canonicalize_and_validate(hand)
        p0 = coords[0]

        # Compute Intrinsic Hand Coordinate Basis
        R, scale = self.compute_intrinsic_frame(coords)

        # Intrinsic local coordinates normalized by wrist origin and palm scale
        local_coords = ((coords - p0) / scale) @ R.T  # shape (21, 3)

        features = np.empty(TOTAL_FEATURE_DIM_V4, dtype=np.float64)

        # Feature Group 1: 63 Local Coordinates (p0* .. p20*)
        features[: EXPECTED_LANDMARK_COUNT * 3] = local_coords.ravel()

        # Feature Group 2: 26 Pairwise Euclidean Distances
        offset = EXPECTED_LANDMARK_COUNT * 3
        for idx, (i, j) in enumerate(KEY_DISTANCE_PAIRS):
            features[offset + idx] = float(np.linalg.norm(local_coords[i] - local_coords[j]))

        # Feature Group 3: 15 Skeletal Joint Angles
        offset += len(KEY_DISTANCE_PAIRS)
        for idx, (u_s, u_e, v_s, v_e) in enumerate(SKELETAL_ANGLE_SEGMENTS):
            u_vec = local_coords[u_e] - local_coords[u_s]
            v_vec = local_coords[v_e] - local_coords[v_s]
            norm_u = float(np.linalg.norm(u_vec))
            norm_v = float(np.linalg.norm(v_vec))
            if norm_u < EPSILON or norm_v < EPSILON:
                cos_theta = 0.0
            else:
                cos_theta = float(np.dot(u_vec, v_vec) / (norm_u * norm_v))
                cos_theta = max(-1.0, min(1.0, cos_theta))
            features[offset + idx] = cos_theta

        # Outer MCP spread angle (5 - 0 - 17)
        u_palm = local_coords[5] - local_coords[0]
        v_palm = local_coords[17] - local_coords[0]
        norm_up = float(np.linalg.norm(u_palm))
        norm_vp = float(np.linalg.norm(v_palm))
        if norm_up < EPSILON or norm_vp < EPSILON:
            cos_spread = 0.0
        else:
            cos_spread = float(np.dot(u_palm, v_palm) / (norm_up * norm_vp))
            cos_spread = max(-1.0, min(1.0, cos_spread))
        features[offset + len(SKELETAL_ANGLE_SEGMENTS)] = cos_spread

        # Feature Group 4: 3 Local Palm Normal Coordinates
        offset += len(SKELETAL_ANGLE_SEGMENTS) + 1
        n_raw = np.cross(local_coords[5] - local_coords[0], local_coords[17] - local_coords[0])
        norm_n = float(np.linalg.norm(n_raw))
        if norm_n < EPSILON:
            n_local = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            n_local = n_raw / norm_n
        features[offset] = float(n_local[0])
        features[offset + 1] = float(n_local[1])
        features[offset + 2] = float(n_local[2])

        # Feature Group 5: 4 V4 Replacements (Features 107–110)
        # Feature 107: thumb_distal_index_prox_cos (replaces dist_4_6)
        u_107 = local_coords[4] - local_coords[3]
        w_107 = local_coords[6] - local_coords[5]
        norm_u_107 = float(np.linalg.norm(u_107))
        norm_w_107 = float(np.linalg.norm(w_107))
        if norm_u_107 < EPSILON or norm_w_107 < EPSILON:
            f_107 = 0.0
        else:
            dot_107 = float(np.dot(u_107, w_107))
            f_107 = max(-1.0, min(1.0, dot_107 / (norm_u_107 * norm_w_107)))
        features[107] = f_107

        # Feature 108: thumb_tip_knuckle_clearance (replaces dist_4_5)
        m_5_9 = 0.5 * (local_coords[5] + local_coords[9])
        w_knuckle = float(np.linalg.norm(local_coords[9] - local_coords[5]))
        f_108 = 0.0 if w_knuckle < EPSILON else float((local_coords[4, 2] - m_5_9[2]) / w_knuckle)
        features[108] = f_108

        # Feature 109: thumb_abd_cos (replaces dist_4_10)
        v_thumb = local_coords[4] - local_coords[2]
        v_xy_norm = float(math.hypot(float(v_thumb[0]), float(v_thumb[1])))
        f_109 = 0.0 if v_xy_norm < EPSILON else max(-1.0, min(1.0, float(v_thumb[0]) / v_xy_norm))
        features[109] = f_109

        # Feature 110: index_middle_crossing_sin (replaces signed_lateral_crossing_8_12)
        v_I_x = float(local_coords[8, 0] - local_coords[5, 0])
        v_I_y = float(local_coords[8, 1] - local_coords[5, 1])
        v_M_x = float(local_coords[12, 0] - local_coords[9, 0])
        v_M_y = float(local_coords[12, 1] - local_coords[9, 1])
        norm_I_xy = float(math.hypot(v_I_x, v_I_y))
        norm_M_xy = float(math.hypot(v_M_x, v_M_y))
        if norm_I_xy < EPSILON or norm_M_xy < EPSILON:
            f_110 = 0.0
        else:
            cross_2d = v_I_x * v_M_y - v_I_y * v_M_x
            f_110 = max(-1.0, min(1.0, cross_2d / (norm_I_xy * norm_M_xy)))
        features[110] = f_110

        if not np.all(np.isfinite(features)):
            raise InvalidFeatureVectorError("V4 feature vector contains non-finite values.")

        return features

    @staticmethod
    def get_feature_names() -> list[str]:
        """Return the 111 standard feature names for the Stage 3 V4 schema."""
        names: list[str] = []
        for i in range(EXPECTED_LANDMARK_COUNT):
            names.extend([f"local_coord_{i}_x", f"local_coord_{i}_y", f"local_coord_{i}_z"])
        for i, j in KEY_DISTANCE_PAIRS:
            names.append(f"dist_{i}_{j}")
        for u_s, u_e, v_s, v_e in SKELETAL_ANGLE_SEGMENTS:
            names.append(f"angle_{u_s}_{u_e}_to_{v_s}_{v_e}")
        names.append("angle_mcp_spread_5_0_17")
        names.extend(["palm_normal_x", "palm_normal_y", "palm_normal_z"])
        names.extend(
            [
                "thumb_distal_index_prox_cos",
                "thumb_tip_knuckle_clearance",
                "thumb_abd_cos",
                "index_middle_crossing_sin",
            ]
        )
        return names
