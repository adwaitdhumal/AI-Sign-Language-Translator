"""Unit tests for the KinematicLandmarkAugmenter.

Verifies:
1. Exact kinematic bone length scaling along parent-child vectors
2. Strict joint-angle invariance (theta / cosine invariant within numerical tolerance)
3. 100% deterministic reproducibility with identical random state
4. End-to-end compatibility with GeometricFeatureExtractorV3 (111 finite features)
5. Strict signer isolation enforcement (rejection of B and D with custom exception)
6. Robustness against NaN, Inf, invalid dimensions, and degenerate geometries
7. Topology and bone connectivity preservation
8. Input immutability (no in-place mutation of input arrays)
9. Batch augmentation doubling (1:1 ratio) with auditability tracking
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    TOTAL_FEATURE_DIM_V3,
    GeometricFeatureExtractorV3,
)
from asl_translator.infrastructure.ml.landmark_augmenter import (
    EXPECTED_LANDMARK_COUNT,
    RAY_SEGMENTS,
    KinematicLandmarkAugmenter,
    SignerProtectionViolationError,
    augment_dataset_landmarks,
)
from tests.fixtures.sample_landmarks import make_normalized_hand


@pytest.fixture
def sample_coords() -> np.ndarray:
    """Deterministic (21, 3) landmark coordinates shaped like a realistic right hand."""
    hand = make_normalized_hand(handedness=Handedness.RIGHT)
    coords = np.empty((EXPECTED_LANDMARK_COUNT, 3), dtype=np.float64)
    for i, lm in enumerate(hand.landmarks):
        coords[i, 0] = lm.x
        coords[i, 1] = lm.y
        coords[i, 2] = lm.z
    return coords


@pytest.fixture
def augmenter() -> KinematicLandmarkAugmenter:
    """Deterministic augmenter instance."""
    return KinematicLandmarkAugmenter(random_state=42)


def test_kinematic_bone_lengths_scaled(
    augmenter: KinematicLandmarkAugmenter, sample_coords: np.ndarray
) -> None:
    """Child joints must propagate along original bone vectors with scaled lengths."""
    aug_coords = augmenter.augment_landmarks_array(sample_coords, signer_id="A")

    assert aug_coords.shape == (21, 3)
    assert np.all(np.isfinite(aug_coords))

    # For each segment in the finger rays, verify direction is preserved
    for _base_joint, segments in RAY_SEGMENTS:
        for p, c in segments:
            v_orig = sample_coords[c] - sample_coords[p]
            v_aug = aug_coords[c] - aug_coords[p]

            len_orig = np.linalg.norm(v_orig)
            len_aug = np.linalg.norm(v_aug)

            assert len_aug > 0.0, f"Bone ({p}->{c}) collapsed to 0 length!"

            dir_orig = v_orig / len_orig
            dir_aug = v_aug / len_aug

            # Direction cosine should be 1.0 within floating-point tolerance
            cos_dir = float(np.dot(dir_orig, dir_aug))
            assert math.isclose(
                cos_dir, 1.0, abs_tol=1e-5
            ), f"Bone ({p}->{c}) direction diverged: cos={cos_dir}"


def test_joint_angles_invariant(
    augmenter: KinematicLandmarkAugmenter, sample_coords: np.ndarray
) -> None:
    """Cosine of adjacent finger joint flexion angles must remain invariant within 1e-5."""
    aug_coords = augmenter.augment_landmarks_array(sample_coords, signer_id="C")

    for _base, segments in RAY_SEGMENTS:
        for idx in range(len(segments) - 1):
            p1, c1 = segments[idx]
            p2, c2 = segments[idx + 1]  # c1 == p2

            u_orig = sample_coords[c1] - sample_coords[p1]
            v_orig = sample_coords[c2] - sample_coords[p2]
            u_aug = aug_coords[c1] - aug_coords[p1]
            v_aug = aug_coords[c2] - aug_coords[p2]

            len_u_orig = np.linalg.norm(u_orig)
            len_v_orig = np.linalg.norm(v_orig)
            len_u_aug = np.linalg.norm(u_aug)
            len_v_aug = np.linalg.norm(v_aug)

            cos_orig = float(np.dot(u_orig, v_orig) / (len_u_orig * len_v_orig))
            cos_aug = float(np.dot(u_aug, v_aug) / (len_u_aug * len_v_aug))

            assert math.isclose(
                cos_orig, cos_aug, abs_tol=1e-5
            ), f"Joint angle violated: orig={cos_orig:.6f}, aug={cos_aug:.6f}"


def test_deterministic_reproducibility(sample_coords: np.ndarray) -> None:
    """Same seed and same input must yield byte-for-byte identical output."""
    aug1 = KinematicLandmarkAugmenter(random_state=12345).augment_landmarks_array(sample_coords)
    aug2 = KinematicLandmarkAugmenter(random_state=12345).augment_landmarks_array(sample_coords)

    np.testing.assert_array_equal(aug1, aug2)


def test_v3_feature_compatibility(
    augmenter: KinematicLandmarkAugmenter, sample_coords: np.ndarray
) -> None:
    """Augmented landmarks must pass cleanly through V3 extractor into 111 finite features."""
    aug_coords = augmenter.augment_landmarks_array(sample_coords, signer_id="E")

    landmarks = tuple(
        NormalizedLandmark(
            x=float(aug_coords[i, 0]), y=float(aug_coords[i, 1]), z=float(aug_coords[i, 2])
        )
        for i in range(21)
    )
    hand = NormalizedHand(landmarks=landmarks, handedness=Handedness.RIGHT)

    extractor_v3 = GeometricFeatureExtractorV3()
    features = extractor_v3.extract_features_array(hand)

    assert len(features) == TOTAL_FEATURE_DIM_V3 == 111
    assert np.all(np.isfinite(features))


def test_signer_isolation_assertion(
    augmenter: KinematicLandmarkAugmenter, sample_coords: np.ndarray
) -> None:
    """Protected signers B and D must raise SignerProtectionViolationError."""
    # Disallowed protected signers
    for protected in ("B", "D", "b", "d"):
        with pytest.raises(SignerProtectionViolationError, match="CRITICAL LEAKAGE ATTEMPT"):
            augmenter.verify_signer_eligibility(protected)

        with pytest.raises(SignerProtectionViolationError, match="CRITICAL LEAKAGE ATTEMPT"):
            augmenter.augment_landmarks_array(sample_coords, signer_id=protected)

    # Allowed training signers
    for allowed in ("A", "C", "E"):
        augmenter.verify_signer_eligibility(allowed)
        aug = augmenter.augment_landmarks_array(sample_coords, signer_id=allowed)
        assert aug.shape == (21, 3)

    # Unknown non-training signer
    with pytest.raises(SignerProtectionViolationError, match="not in approved training signers"):
        augmenter.verify_signer_eligibility("Z")


def test_nan_inf_input_handling(
    augmenter: KinematicLandmarkAugmenter, sample_coords: np.ndarray
) -> None:
    """Input containing NaN or Inf must raise ValueError."""
    bad_coords = sample_coords.copy()
    bad_coords[3, 1] = float("nan")

    with pytest.raises(ValueError, match="non-finite"):
        augmenter.augment_landmarks_array(bad_coords)

    bad_coords[3, 1] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        augmenter.augment_landmarks_array(bad_coords)


def test_invalid_shape_handling(augmenter: KinematicLandmarkAugmenter) -> None:
    """Inputs with incorrect shape must raise ValueError."""
    with pytest.raises(ValueError, match="Expected coordinates of shape"):
        augmenter.augment_landmarks_array(np.zeros((20, 3)))

    with pytest.raises(ValueError, match="Expected coordinates of shape"):
        augmenter.augment_landmarks_array(np.zeros((21, 2)))


def test_degenerate_geometry_handling(augmenter: KinematicLandmarkAugmenter) -> None:
    """Coincident landmarks or zero-length bones must be handled without producing NaN."""
    # Degenerate hand where fingertips are coincident with wrist
    degenerate = np.zeros((21, 3), dtype=np.float64)
    # Minimal palm structure to avoid singular matrix
    degenerate[9, 1] = 1.0
    degenerate[5, 0] = 0.5
    degenerate[17, 0] = -0.5

    aug = augmenter.augment_landmarks_array(degenerate)
    assert np.all(np.isfinite(aug))


def test_no_input_array_mutation(
    augmenter: KinematicLandmarkAugmenter, sample_coords: np.ndarray
) -> None:
    """Augmentation must not modify the original input array."""
    orig_copy = sample_coords.copy()
    _ = augmenter.augment_landmarks_array(sample_coords)

    np.testing.assert_array_equal(sample_coords, orig_copy)


def test_augment_hand_domain_model(augmenter: KinematicLandmarkAugmenter) -> None:
    """Verify augment_hand method cleanly handles NormalizedHand domain instances."""
    hand = make_normalized_hand(handedness=Handedness.RIGHT)
    aug_hand = augmenter.augment_hand(hand, signer_id="A")

    assert len(aug_hand.landmarks) == 21
    assert aug_hand.handedness == Handedness.RIGHT
    for lm in aug_hand.landmarks:
        assert math.isfinite(lm.x)
        assert math.isfinite(lm.y)
        assert math.isfinite(lm.z)


def test_batch_augment_dataset_landmarks(sample_coords: np.ndarray) -> None:
    """Batch augment_dataset_landmarks must double sample count and preserve signer tags."""
    n_samples = 10
    raw_landmarks = np.stack([sample_coords] * n_samples, axis=0)
    labels = np.array(["A", "B", "C", "D", "E", "F", "G", "H", "I", "K"])
    signers = np.array(["A", "C", "E", "A", "C", "E", "A", "C", "E", "A"])
    handedness = [Handedness.RIGHT] * n_samples

    comb_lm, comb_lbl, comb_sgn, comb_hnd = augment_dataset_landmarks(
        raw_landmarks=raw_landmarks,
        labels=labels,
        signers=signers,
        handedness_list=handedness,
        random_state=42,
    )

    assert len(comb_lm) == 20
    assert len(comb_lbl) == 20
    assert len(comb_sgn) == 20
    assert len(comb_hnd) == 20

    # Pristine first half
    np.testing.assert_array_equal(comb_lm[:10], raw_landmarks)
    np.testing.assert_array_equal(comb_lbl[:10], labels)
    np.testing.assert_array_equal(comb_sgn[:10], signers)

    # Augmented second half
    assert all(str(s).endswith("_aug") for s in comb_sgn[10:])


def test_batch_augment_rejects_protected_signers(sample_coords: np.ndarray) -> None:
    """Batch augmentation must fail immediately if Signer B or D is present."""
    raw_landmarks = np.stack([sample_coords] * 3, axis=0)
    labels = np.array(["A", "B", "C"])
    signers_with_b = np.array(["A", "B", "C"])
    handedness = [Handedness.RIGHT] * 3

    with pytest.raises(SignerProtectionViolationError, match="Protected signer 'B' detected"):
        augment_dataset_landmarks(
            raw_landmarks=raw_landmarks,
            labels=labels,
            signers=signers_with_b,
            handedness_list=handedness,
        )

    signers_with_d = np.array(["A", "D", "C"])
    with pytest.raises(SignerProtectionViolationError, match="Protected signer 'D' detected"):
        augment_dataset_landmarks(
            raw_landmarks=raw_landmarks,
            labels=labels,
            signers=signers_with_d,
            handedness_list=handedness,
        )
