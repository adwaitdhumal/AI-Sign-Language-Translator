"""Kinematic landmark data augmenter for Stage 3 ASL recognition.

Applies controlled biometric and hand-scale augmentations directly in raw landmark space
(21 x 3 3D normalized coordinates) using forward kinematic propagation along the hand's
skeletal tree.

Preserves:
- Rigid bone connectivity (no disjoint joint translation)
- Original bone orientations (bone directions held constant)
- Joint flexion angles (invariant within numerical precision)
- MCP ordering and palm topology
- Handedness and sign semantics (zero pose perturbation)

Strictly enforces:
- Training signers (A, C, E) allowed
- Protected signers (B, D) strictly rejected
- Fully deterministic reproducible generation with fixed random seed
"""

from __future__ import annotations

import math
from typing import ClassVar, Final

import numpy as np

from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark

EXPECTED_LANDMARK_COUNT: Final[int] = 21
EPSILON: Final[float] = 1e-7

# Locked parameter ranges approved in feasibility design (single configuration, no tuning)
GLOBAL_SCALE_RANGE: Final[tuple[float, float]] = (0.92, 1.08)
PALM_WIDTH_SCALE_RANGE: Final[tuple[float, float]] = (0.96, 1.04)
RAY_SCALE_RANGE: Final[tuple[float, float]] = (0.96, 1.04)
PHALANX_SCALE_RANGE: Final[tuple[float, float]] = (0.98, 1.02)

# Maximum allowable landmark drift in normalized coordinates to detect catastrophic deformation
MAX_ALLOWABLE_DISPLACEMENT: Final[float] = 0.50

# Strict signer isolation sets
ALLOWED_TRAINING_SIGNERS: Final[frozenset[str]] = frozenset({"A", "C", "E"})
PROTECTED_SIGNERS: Final[frozenset[str]] = frozenset({"B", "D"})

# 5 Kinematic Finger Rays radiating from the palm MCP / CMC joints:
# Each entry is (base_joint, (parent, child) segments)
RAY_SEGMENTS: Final[tuple[tuple[int, tuple[tuple[int, int], ...]], ...]] = (
    # Ray 0 (Thumb): Base CMC 1 -> MCP 2 -> IP 3 -> TIP 4
    (1, ((1, 2), (2, 3), (3, 4))),
    # Ray 1 (Index): Base MCP 5 -> PIP 6 -> DIP 7 -> TIP 8
    (5, ((5, 6), (6, 7), (7, 8))),
    # Ray 2 (Middle): Base MCP 9 -> PIP 10 -> DIP 11 -> TIP 12
    (9, ((9, 10), (10, 11), (11, 12))),
    # Ray 3 (Ring): Base MCP 13 -> PIP 14 -> DIP 15 -> TIP 16
    (13, ((13, 14), (14, 15), (15, 16))),
    # Ray 4 (Pinky): Base MCP 17 -> PIP 18 -> DIP 19 -> TIP 20
    (17, ((17, 18), (18, 19), (19, 20))),
)

# Palm MCP joints connected to wrist (0)
PALM_BASE_JOINTS: Final[tuple[int, ...]] = (1, 5, 9, 13, 17)


class SignerProtectionViolationError(ValueError):
    """Raised when an attempt is made to augment protected validation or test signers."""


class InvalidKinematicDeformationError(ValueError):
    """Raised when an augmented landmark configuration violates hard physical invariants."""


class KinematicLandmarkAugmenter:
    """Applies forward-kinematic scale and biometric jitter to 21 hand landmarks."""

    global_scale_range: ClassVar[tuple[float, float]] = GLOBAL_SCALE_RANGE
    palm_width_range: ClassVar[tuple[float, float]] = PALM_WIDTH_SCALE_RANGE
    ray_scale_range: ClassVar[tuple[float, float]] = RAY_SCALE_RANGE
    phalanx_scale_range: ClassVar[tuple[float, float]] = PHALANX_SCALE_RANGE

    def __init__(self, random_state: int | np.random.RandomState = 42) -> None:
        """Initialize augmenter with deterministic random state.

        Args:
            random_state: Integer seed or numpy RandomState instance.
        """
        if isinstance(random_state, np.random.RandomState):
            self._rng = random_state
        else:
            self._rng = np.random.RandomState(random_state)

    def verify_signer_eligibility(self, signer_id: str) -> None:
        """Enforce strict signer isolation.

        Args:
            signer_id: Identifier of the signer to verify.

        Raises:
            SignerProtectionViolationError: If signer is B, D, or not in allowed training set.
        """
        clean_id = str(signer_id).strip().upper()
        if clean_id in PROTECTED_SIGNERS:
            raise SignerProtectionViolationError(
                f"CRITICAL LEAKAGE ATTEMPT: Signer '{clean_id}' is strictly protected "
                f"(Validation/Test partition) and must NEVER be augmented."
            )
        if clean_id not in ALLOWED_TRAINING_SIGNERS:
            allowed = sorted(ALLOWED_TRAINING_SIGNERS)
            raise SignerProtectionViolationError(
                f"Signer '{clean_id}' is not in approved training signers {allowed}."
            )

    def augment_landmarks_array(
        self,
        coords: np.ndarray,
        signer_id: str | None = None,
    ) -> np.ndarray:
        """Apply forward-kinematic biometric augmentation to a (21, 3) landmark array.

        Args:
            coords: Landmark array of shape (21, 3).
            signer_id: Optional signer identifier. If provided, isolation rules are enforced.

        Returns:
            Augmented landmark array of shape (21, 3) as float64.

        Raises:
            SignerProtectionViolationError: If signer_id is protected.
            ValueError: If input dimensions or values are invalid.
            InvalidKinematicDeformationError: If resulting landmarks violate physical invariants.
        """
        if signer_id is not None:
            self.verify_signer_eligibility(signer_id)

        if not isinstance(coords, np.ndarray):
            coords = np.asarray(coords, dtype=np.float64)

        if coords.shape != (EXPECTED_LANDMARK_COUNT, 3):
            raise ValueError(
                f"Expected coordinates of shape ({EXPECTED_LANDMARK_COUNT}, 3), got {coords.shape}"
            )

        if not np.all(np.isfinite(coords)):
            raise ValueError("Input coordinates contain non-finite values (NaN or Inf).")

        out = np.empty_like(coords, dtype=np.float64)
        p0 = coords[0].copy()
        out[0] = p0

        # ---------------------------------------------------------------------
        # Step A: Palm Transverse Scaling (Aspect Ratio Variation)
        # ---------------------------------------------------------------------
        v_long = coords[9] - p0
        norm_long = float(np.linalg.norm(v_long))
        if norm_long < EPSILON:
            u_long = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            u_long = v_long / norm_long

        v_trans = coords[5] - coords[17]
        # Gram-Schmidt orthogonalization against u_long
        v_trans_perp = v_trans - float(np.dot(v_trans, u_long)) * u_long
        norm_trans = float(np.linalg.norm(v_trans_perp))
        if norm_trans < EPSILON:
            candidate = (
                np.array([1.0, 0.0, 0.0], dtype=np.float64)
                if abs(float(u_long[0])) < 0.9
                else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            v_trans_perp = np.cross(u_long, candidate)
            norm_trans = float(np.linalg.norm(v_trans_perp))
            u_trans = v_trans_perp / (norm_trans if norm_trans > EPSILON else 1.0)
        else:
            u_trans = v_trans_perp / norm_trans

        # Palm normal axis completes right-handed orthonormal palm basis
        u_norm = np.cross(u_trans, u_long)
        norm_n = float(np.linalg.norm(u_norm))
        if norm_n > EPSILON:
            u_norm = u_norm / norm_n

        # Sample palm width scale s_width ~ Uniform(0.96, 1.04)
        s_width = float(self._rng.uniform(*self.palm_width_range))

        # Transform base MCP / CMC joints relative to wrist p0
        for j in PALM_BASE_JOINTS:
            d_j = coords[j] - p0
            c_long = float(np.dot(d_j, u_long))
            c_trans = float(np.dot(d_j, u_trans))
            c_norm = float(np.dot(d_j, u_norm))

            # Transverse scale applied while preserving longitudinal & normal dimensions
            c_trans_scaled = s_width * c_trans
            out[j] = p0 + c_long * u_long + c_trans_scaled * u_trans + c_norm * u_norm

        # ---------------------------------------------------------------------
        # Steps B & C: Ray-Level and Phalanx-Level Kinematic Forward Propagation
        # ---------------------------------------------------------------------
        for _ray_idx, (_base_joint, segments) in enumerate(RAY_SEGMENTS):
            # Sample ray scale s_ray ~ Uniform(0.96, 1.04)
            s_ray = float(self._rng.uniform(*self.ray_scale_range))

            for parent_idx, child_idx in segments:
                # Sample phalanx scale s_phalanx ~ Uniform(0.98, 1.02)
                s_phalanx = float(self._rng.uniform(*self.phalanx_scale_range))
                sigma = s_ray * s_phalanx

                v_bone = coords[child_idx] - coords[parent_idx]
                bone_len = float(np.linalg.norm(v_bone))

                if bone_len < EPSILON:
                    # Deterministic fallback for coincident landmarks
                    out[child_idx] = out[parent_idx].copy()
                else:
                    direction = v_bone / bone_len
                    # Propagate from transformed parent along invariant original direction
                    out[child_idx] = out[parent_idx] + (sigma * bone_len) * direction

        # ---------------------------------------------------------------------
        # Step D: Global Hand Scaling
        # ---------------------------------------------------------------------
        s_global = float(self._rng.uniform(*self.global_scale_range))
        out = np.asarray(p0 + s_global * (out - p0), dtype=np.float64)

        # ---------------------------------------------------------------------
        # Runtime Physical Invariant Validations
        # ---------------------------------------------------------------------
        self._validate_physical_invariants(coords, out)

        return out

    def augment_hand(
        self,
        hand: NormalizedHand,
        signer_id: str | None = None,
    ) -> NormalizedHand:
        """Augment a domain NormalizedHand instance.

        Args:
            hand: Input NormalizedHand containing 21 landmarks.
            signer_id: Optional signer identifier.

        Returns:
            New NormalizedHand with transformed landmarks.
        """
        coords = np.empty((EXPECTED_LANDMARK_COUNT, 3), dtype=np.float64)
        for i, lm in enumerate(hand.landmarks):
            coords[i, 0] = lm.x
            coords[i, 1] = lm.y
            coords[i, 2] = lm.z

        aug_coords = self.augment_landmarks_array(coords, signer_id=signer_id)

        aug_landmarks = tuple(
            NormalizedLandmark(
                x=float(aug_coords[i, 0]), y=float(aug_coords[i, 1]), z=float(aug_coords[i, 2])
            )
            for i in range(EXPECTED_LANDMARK_COUNT)
        )
        return NormalizedHand(landmarks=aug_landmarks, handedness=hand.handedness)

    @staticmethod
    def _validate_physical_invariants(orig: np.ndarray, aug: np.ndarray) -> None:
        """Verify that augmented landmarks satisfy all hard physical and geometric constraints."""
        # 1. Finite values check
        if not np.all(np.isfinite(aug)):
            raise InvalidKinematicDeformationError("Augmented landmarks contain NaN or Inf values.")

        # 2. Maximum displacement limit (prevents extreme drift or explosion)
        max_disp = float(np.max(np.linalg.norm(aug - orig, axis=1)))
        if max_disp > MAX_ALLOWABLE_DISPLACEMENT:
            msg = f"Displacement {max_disp:.4f} exceeds ceiling {MAX_ALLOWABLE_DISPLACEMENT}."
            raise InvalidKinematicDeformationError(msg)

        # 3. Bone length positivity
        for _base, segments in RAY_SEGMENTS:
            for p, c in segments:
                orig_len = float(np.linalg.norm(orig[c] - orig[p]))
                if orig_len >= EPSILON:
                    aug_len = float(np.linalg.norm(aug[c] - aug[p]))
                    if aug_len < EPSILON / 10.0:
                        raise InvalidKinematicDeformationError(
                            f"Bone ({p} -> {c}) collapsed to near-zero length ({aug_len:.6e})."
                        )

        # 4. Joint angle invariance verification (theta invariant within numerical tolerance 1e-5)
        for _base, segments in RAY_SEGMENTS:
            if len(segments) >= 2:
                for idx in range(len(segments) - 1):
                    p1, c1 = segments[idx]
                    p2, c2 = segments[idx + 1]  # c1 == p2
                    u_orig = orig[c1] - orig[p1]
                    v_orig = orig[c2] - orig[p2]
                    u_aug = aug[c1] - aug[p1]
                    v_aug = aug[c2] - aug[p2]

                    len_u_orig = float(np.linalg.norm(u_orig))
                    len_v_orig = float(np.linalg.norm(v_orig))
                    len_u_aug = float(np.linalg.norm(u_aug))
                    len_v_aug = float(np.linalg.norm(v_aug))

                    if (
                        len_u_orig > EPSILON
                        and len_v_orig > EPSILON
                        and len_u_aug > EPSILON
                        and len_v_aug > EPSILON
                    ):
                        cos_orig = float(np.dot(u_orig, v_orig) / (len_u_orig * len_v_orig))
                        cos_aug = float(np.dot(u_aug, v_aug) / (len_u_aug * len_v_aug))
                        if not math.isclose(cos_orig, cos_aug, abs_tol=1e-5):
                            diff = abs(cos_orig - cos_aug)
                            msg = (
                                f"Joint angle between bones ({p1}->{c1}) and ({p2}->{c2}) "
                                f"violated: orig={cos_orig:.6f}, aug={cos_aug:.6f}, diff={diff:.4e}"
                            )
                            raise InvalidKinematicDeformationError(msg)


def augment_dataset_landmarks(
    raw_landmarks: np.ndarray,
    labels: np.ndarray,
    signers: np.ndarray,
    handedness_list: list[Handedness] | tuple[Handedness, ...],
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Handedness]]:
    """Augment an entire training split by generating 1 augmented sample per real sample.

    Args:
        raw_landmarks: Array of shape (N, 21, 3) containing pristine landmarks.
        labels: Array of shape (N,) containing class labels.
        signers: Array of shape (N,) containing signer IDs.
        handedness_list: List of N Handedness enums.
        random_state: PRNG seed for deterministic execution.

    Returns:
        tuple of (combined_landmarks, combined_labels, combined_signers, combined_handedness)
        where combined arrays have length 2 * N.

    Raises:
        SignerProtectionViolationError: If any sample belongs to Signer B or D.
    """
    n_samples = len(labels)
    if (
        len(raw_landmarks) != n_samples
        or len(signers) != n_samples
        or len(handedness_list) != n_samples
    ):
        raise ValueError("Mismatched sample counts across input arrays.")

    # Strict partition pre-check
    unique_signers = {str(s) for s in signers}
    for s in unique_signers:
        if s in PROTECTED_SIGNERS:
            raise SignerProtectionViolationError(
                f"CRITICAL LEAKAGE: Protected signer '{s}' detected in augmentation batch."
            )
        if s not in ALLOWED_TRAINING_SIGNERS:
            raise SignerProtectionViolationError(
                f"Disallowed signer '{s}' detected in augmentation batch."
            )

    augmenter = KinematicLandmarkAugmenter(random_state=random_state)
    aug_landmarks = np.empty_like(raw_landmarks, dtype=np.float64)

    for i in range(n_samples):
        aug_landmarks[i] = augmenter.augment_landmarks_array(raw_landmarks[i], signer_id=signers[i])

    # Combine pristine and augmented samples (1:1 ratio)
    combined_landmarks = np.concatenate([raw_landmarks, aug_landmarks], axis=0)
    combined_labels = np.concatenate([labels, labels], axis=0)
    # Mark augmented signers with deterministic suffix for auditability
    combined_signers = np.concatenate([signers, np.array([f"{s}_aug" for s in signers])], axis=0)
    combined_handedness = list(handedness_list) + list(handedness_list)

    return combined_landmarks, combined_labels, combined_signers, combined_handedness
