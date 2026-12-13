"""Unit tests for dataset ingestion, schema validation, and partition splitting.

All fixtures and sample data used in this test file are synthetic test fixtures.
"""

from __future__ import annotations

import numpy as np
import pytest

from asl_translator.domain.recognition.errors import InsufficientSignersError
from asl_translator.infrastructure.ml.dataset import (
    ALL_SCHEMA_COLUMNS,
    PRIMARY_CLASSES,
    create_dataset_splits,
    get_signer_coverage,
    parse_dataset_rows,
    validate_dataset_schema,
)
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    TOTAL_FEATURE_DIM,
    GeometricFeatureExtractor,
)
from tests.fixtures.sample_landmarks import plausible_hand_points


@pytest.fixture
def extractor() -> GeometricFeatureExtractor:
    return GeometricFeatureExtractor()


def _make_synthetic_row(
    sample_id: str,
    signer_id: str,
    label: str,
    handedness: str = "Right",
) -> dict[str, str]:
    """Build a single synthetic row matching the standardized schema."""
    row: dict[str, str] = {
        "sample_id": sample_id,
        "signer_id": signer_id,
        "label": label,
        "handedness": handedness,
    }
    pts = plausible_hand_points()
    for i, (x, y, z) in enumerate(pts):
        row[f"landmark_{i}_x"] = str(x)
        row[f"landmark_{i}_y"] = str(y)
        row[f"landmark_{i}_z"] = str(z)
    return row


def test_validate_dataset_schema_valid() -> None:
    """Header containing all required columns must pass validation."""
    header = list(ALL_SCHEMA_COLUMNS)
    validate_dataset_schema(header)


def test_validate_dataset_schema_missing_column() -> None:
    """Header missing a required column must raise ValueError."""
    header = [col for col in ALL_SCHEMA_COLUMNS if col != "landmark_0_x"]
    with pytest.raises(ValueError, match="missing 1 required columns"):
        validate_dataset_schema(header)


def test_parse_dataset_rows(extractor: GeometricFeatureExtractor) -> None:
    """Valid rows must parse into X (N, 107), y (N,), signers (N,), and DatasetSummary."""
    rows = [
        _make_synthetic_row(f"s_{i}", f"signer_{i % 3}", PRIMARY_CLASSES[i % 5]) for i in range(20)
    ]
    X, y, signers, summary = parse_dataset_rows(rows, extractor)

    assert X.shape == (20, TOTAL_FEATURE_DIM)
    assert len(y) == 20
    assert len(signers) == 20
    assert summary.total_samples == 20
    assert summary.is_signer_aware_capable is True
    assert len(summary.signers) == 3


def test_signer_aware_split_isolation() -> None:
    """With >= 3 full-coverage signers, partitions must have disjoint signers and full classes."""
    n_samples = 100
    classes = ("A", "B", "C", "D")
    signers_pool = ("signer_1", "signer_2", "signer_3", "signer_4", "signer_5")

    X = np.random.randn(n_samples, TOTAL_FEATURE_DIM)
    y = np.array([classes[i % 4] for i in range(n_samples)])
    signers = np.array([signers_pool[i % 5] for i in range(n_samples)])
    feature_names = [f"f_{i}" for i in range(TOTAL_FEATURE_DIM)]

    split = create_dataset_splits(X, y, signers, feature_names, random_state=42)

    # Verify disjoint signer sets (strict signer independence)
    train_signers = set(split.signers_train)
    val_signers = set(split.signers_val)
    test_signers = set(split.signers_test)

    assert train_signers.isdisjoint(test_signers)
    assert val_signers.isdisjoint(test_signers)
    assert train_signers.isdisjoint(val_signers)

    # Total samples conserved
    assert len(split.y_train) + len(split.y_val) + len(split.y_test) == n_samples


def test_insufficient_full_coverage_signers_raises_error() -> None:
    """Datasets with < 3 full-coverage signers must raise InsufficientSignersError."""
    # Single-signer dataset
    n_samples = 24
    X = np.random.randn(n_samples, TOTAL_FEATURE_DIM)
    y = np.array(PRIMARY_CLASSES)
    signers_single = np.array(["signer_only"] * n_samples)
    feature_names = [f"f_{i}" for i in range(TOTAL_FEATURE_DIM)]

    with pytest.raises(
        InsufficientSignersError, match="insufficient number of full-coverage signers"
    ):
        create_dataset_splits(X, y, signers_single, feature_names, random_state=42)

    # Two-signer dataset (both full coverage, but still < 3)
    y_two = np.tile(PRIMARY_CLASSES, 2)
    X_two = np.random.randn(len(y_two), TOTAL_FEATURE_DIM)
    signers_two = np.array(["signer_1"] * 24 + ["signer_2"] * 24)

    with pytest.raises(
        InsufficientSignersError, match="insufficient number of full-coverage signers"
    ):
        create_dataset_splits(X_two, y_two, signers_two, feature_names, random_state=42)


def test_get_signer_coverage_dynamic_detection() -> None:
    """Dynamically detects full-coverage vs partial-coverage signers without hardcoding names."""
    # Signers 1, 2, 3 have all 24 classes
    # Signer 4 has only 23 classes (missing 'Y')
    labels: list[str] = []
    signers: list[str] = []
    for s in ("s1", "s2", "s3"):
        labels.extend(PRIMARY_CLASSES)
        signers.extend([s] * len(PRIMARY_CLASSES))

    # Partial signer missing 'Y'
    labels.extend(PRIMARY_CLASSES[:-1])
    signers.extend(["s4_partial"] * (len(PRIMARY_CLASSES) - 1))

    y_arr = np.array(labels)
    s_arr = np.array(signers)

    full, partial = get_signer_coverage(y_arr, s_arr)
    assert sorted(full) == ["s1", "s2", "s3"]
    assert partial == ["s4_partial"]


def test_vocabulary_constrained_split_5_signers_structure() -> None:
    """Simulate the Pugeault & Bowden 5-signer structure (4 full coverage, 1 partial E)."""
    # Build synthetic dataset: signers A, B, C, D have all 24 classes; E has only 15 classes (A-P)
    labels: list[str] = []
    signers: list[str] = []
    for s in ("A", "B", "C", "D"):
        # 3 repetitions per class = 72 samples per full signer
        for _ in range(3):
            labels.extend(PRIMARY_CLASSES)
            signers.extend([s] * len(PRIMARY_CLASSES))

    # Partial signer E has 15 classes
    partial_classes = PRIMARY_CLASSES[:15]
    for _ in range(3):
        labels.extend(partial_classes)
        signers.extend(["E"] * len(partial_classes))

    total_samples = len(labels)
    X = np.random.randn(total_samples, TOTAL_FEATURE_DIM)
    y = np.array(labels)
    s_arr = np.array(signers)
    feature_names = [f"f_{i}" for i in range(TOTAL_FEATURE_DIM)]

    # Dynamic coverage check
    full, partial = get_signer_coverage(y, s_arr)
    assert sorted(full) == ["A", "B", "C", "D"]
    assert partial == ["E"]

    # Test split
    split = create_dataset_splits(X, y, s_arr, feature_names, random_state=42)

    # 1. Signer E MUST be forced into training partition
    assert "E" in set(split.signers_train)
    assert "E" not in set(split.signers_val)
    assert "E" not in set(split.signers_test)

    # 2. Strict signer independence (zero leakage)
    train_signers = set(split.signers_train)
    val_signers = set(split.signers_val)
    test_signers = set(split.signers_test)

    assert train_signers.isdisjoint(val_signers)
    assert train_signers.isdisjoint(test_signers)
    assert val_signers.isdisjoint(test_signers)

    # 3. All 24 classes exist in EVERY partition
    assert set(split.y_train) == set(PRIMARY_CLASSES)
    assert set(split.y_val) == set(PRIMARY_CLASSES)
    assert set(split.y_test) == set(PRIMARY_CLASSES)

    # 4. Total samples strictly conserved
    assert len(split.y_train) + len(split.y_val) + len(split.y_test) == total_samples

    # 5. Full-coverage signers partitioned as 2 Train, 1 Val, 1 Test
    assert len(val_signers) == 1
    assert len(test_signers) == 1
    assert len(train_signers) == 3  # 2 full-coverage + E

    # 6. Determinism: identical random_state produces identical assignments
    split_rep = create_dataset_splits(X, y, s_arr, feature_names, random_state=42)
    assert np.array_equal(split.signers_train, split_rep.signers_train)
    assert np.array_equal(split.signers_val, split_rep.signers_val)
    assert np.array_equal(split.signers_test, split_rep.signers_test)

    # 7. Seed variation: different seeds explore different valid assignments
    # while maintaining guarantees
    seen_val_signers = set()
    for seed in (42, 43, 44, 45, 46, 0, 1, 2, 7, 99):
        sp = create_dataset_splits(X, y, s_arr, feature_names, random_state=seed)
        # E is always in train
        assert "E" in set(sp.signers_train)
        assert "E" not in set(sp.signers_val)
        assert "E" not in set(sp.signers_test)
        # All 24 classes present in all splits
        assert len(set(sp.y_train)) == 24
        assert len(set(sp.y_val)) == 24
        assert len(set(sp.y_test)) == 24
        # Disjoint signers
        assert set(sp.signers_train).isdisjoint(set(sp.signers_val))
        assert set(sp.signers_train).isdisjoint(set(sp.signers_test))
        assert set(sp.signers_val).isdisjoint(set(sp.signers_test))
        seen_val_signers.add(tuple(sorted(set(sp.signers_val))))

    # Over multiple seeds, different signers are assigned to validation
    assert len(seen_val_signers) > 1
