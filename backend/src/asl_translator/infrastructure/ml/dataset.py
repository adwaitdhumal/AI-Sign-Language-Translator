"""Dataset ingestion, schema validation, and partition splitting for Stage 3.

Enforces the standardized tabular schema:
- sample_id (str)
- signer_id (str)
- label (str)
- handedness (str: "Left", "Right", "Unknown")
- landmark_0_x ... landmark_20_z (63 float columns)

Provides deterministic feature transformation via GeometricFeatureExtractor and
reproducible 70/15/15 train/val/test splitting with strict test-partition isolation.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from asl_translator.domain.recognition.errors import InsufficientSignersError
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    EXPECTED_LANDMARK_COUNT,
    GeometricFeatureExtractor,
)

# 24 static ASL alphabet letters (J and Z excluded per Stage 3 spec Section 7)
PRIMARY_CLASSES: Final[tuple[str, ...]] = (
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
)

# Optional extension: 24 letters + 10 static digits
EXTENDED_CLASSES: Final[tuple[str, ...]] = PRIMARY_CLASSES + (
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
)

REQUIRED_METADATA_COLUMNS: Final[tuple[str, ...]] = (
    "sample_id",
    "signer_id",
    "label",
    "handedness",
)

LANDMARK_COORD_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"landmark_{i}_{axis}" for i in range(EXPECTED_LANDMARK_COUNT) for axis in ("x", "y", "z")
)

ALL_SCHEMA_COLUMNS: Final[tuple[str, ...]] = REQUIRED_METADATA_COLUMNS + LANDMARK_COORD_COLUMNS


@dataclass(frozen=True, slots=True)
class DatasetSummary:
    """Summary statistics for a validated landmark dataset."""

    total_samples: int
    classes: tuple[str, ...]
    class_counts: dict[str, int]
    signers: tuple[str, ...]
    signer_counts: dict[str, int]
    handedness_counts: dict[str, int]
    is_signer_aware_capable: bool


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    """Train, validation, and test partitions with complete test isolation."""

    X_train: np.ndarray
    y_train: np.ndarray
    signers_train: np.ndarray

    X_val: np.ndarray
    y_val: np.ndarray
    signers_val: np.ndarray

    X_test: np.ndarray
    y_test: np.ndarray
    signers_test: np.ndarray

    feature_names: list[str]


def validate_dataset_schema(header: list[str]) -> None:
    """Verify that all required columns exist in the dataset header."""
    header_set = set(header)
    missing_cols = [col for col in ALL_SCHEMA_COLUMNS if col not in header_set]
    if missing_cols:
        sample_missing = missing_cols[:5]
        raise ValueError(
            f"Dataset header is missing {len(missing_cols)} required columns: {sample_missing}..."
        )


def _parse_handedness(raw_val: str) -> Handedness:
    """Map raw handedness string to domain Handedness enum."""
    val_lower = raw_val.strip().lower()
    if val_lower == "left":
        return Handedness.LEFT
    if val_lower == "right":
        return Handedness.RIGHT
    return Handedness.UNKNOWN


def parse_dataset_rows(
    rows: Sequence[dict[str, Any]],
    feature_extractor: GeometricFeatureExtractor,
    allow_extended_digits: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, DatasetSummary]:
    """Parse raw tabular rows, extract features, and return structured arrays."""
    allowed_classes = set(EXTENDED_CLASSES if allow_extended_digits else PRIMARY_CLASSES)

    features_list: list[np.ndarray] = []
    labels_list: list[str] = []
    signers_list: list[str] = []
    class_counts: dict[str, int] = {}
    signer_counts: dict[str, int] = {}
    handedness_counts: dict[str, int] = {}

    for row_idx, row in enumerate(rows):
        label = str(row.get("label", "")).strip()
        if label not in allowed_classes:
            continue  # Ignore classes outside the approved vocabulary

        signer_id = str(row.get("signer_id", "unknown_signer")).strip()
        handedness = _parse_handedness(str(row.get("handedness", "")))

        # Parse 21 landmarks
        landmarks: list[NormalizedLandmark] = []
        for i in range(EXPECTED_LANDMARK_COUNT):
            try:
                lx = float(row[f"landmark_{i}_x"])
                ly = float(row[f"landmark_{i}_y"])
                lz = float(row[f"landmark_{i}_z"])
            except (KeyError, ValueError) as err:
                raise ValueError(
                    f"Row {row_idx}: invalid coordinate for landmark {i} ({err})"
                ) from err

            if not (math.isfinite(lx) and math.isfinite(ly) and math.isfinite(lz)):
                raise ValueError(
                    f"Row {row_idx}: non-finite coordinate in landmark {i}: ({lx}, {ly}, {lz})"
                )
            landmarks.append(NormalizedLandmark(x=lx, y=ly, z=lz))

        hand = NormalizedHand(landmarks=tuple(landmarks), handedness=handedness)
        feat_vec = feature_extractor.extract_features_array(hand)

        features_list.append(feat_vec)
        labels_list.append(label)
        signers_list.append(signer_id)

        class_counts[label] = class_counts.get(label, 0) + 1
        signer_counts[signer_id] = signer_counts.get(signer_id, 0) + 1
        h_str = handedness.value
        handedness_counts[h_str] = handedness_counts.get(h_str, 0) + 1

    if not features_list:
        raise ValueError("No valid samples matching the approved class vocabulary were found.")

    X = np.array(features_list, dtype=np.float64)
    y = np.array(labels_list, dtype=str)
    signers = np.array(signers_list, dtype=str)

    unique_signers = tuple(sorted(signer_counts.keys()))
    unique_classes = tuple(sorted(class_counts.keys()))

    summary = DatasetSummary(
        total_samples=len(labels_list),
        classes=unique_classes,
        class_counts=class_counts,
        signers=unique_signers,
        signer_counts=signer_counts,
        handedness_counts=handedness_counts,
        is_signer_aware_capable=len(unique_signers) >= 3,
    )

    return X, y, signers, summary


def load_dataset_from_csv(
    file_path: Path | str,
    feature_extractor: GeometricFeatureExtractor,
    allow_extended_digits: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, DatasetSummary]:
    """Load and validate a CSV dataset file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Dataset file {path} is empty or missing a header row.")
        validate_dataset_schema(list(reader.fieldnames))
        rows: list[dict[str, Any]] = list(reader)

    return parse_dataset_rows(rows, feature_extractor, allow_extended_digits)


def load_dataset_from_parquet(
    file_path: Path | str,
    feature_extractor: GeometricFeatureExtractor,
    allow_extended_digits: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, DatasetSummary]:
    """Load and validate a Parquet dataset file."""
    import pyarrow.parquet as pq

    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    table = pq.read_table(str(path))
    validate_dataset_schema(table.column_names)
    rows: list[dict[str, Any]] = table.to_pylist()

    return parse_dataset_rows(rows, feature_extractor, allow_extended_digits)


def load_dataset(
    file_path: Path | str,
    feature_extractor: GeometricFeatureExtractor,
    allow_extended_digits: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, DatasetSummary]:
    """Load and validate a dataset file, automatically selecting Parquet or CSV."""
    path = Path(file_path)
    if path.suffix.lower() == ".parquet":
        return load_dataset_from_parquet(path, feature_extractor, allow_extended_digits)
    return load_dataset_from_csv(path, feature_extractor, allow_extended_digits)


def get_signer_coverage(
    y: np.ndarray,
    signers: np.ndarray,
    target_classes: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Partition unique signers into full-coverage and partial-coverage signers.

    A signer is considered full-coverage if and only if it contains all required classes.
    """
    if target_classes is not None:
        required = set(target_classes)
    elif set(PRIMARY_CLASSES).issubset(set(y)):
        required = set(PRIMARY_CLASSES)
    else:
        required = set(y)

    unique_signers = sorted(set(signers))
    signer_classes: dict[str, set[str]] = {str(s): set() for s in unique_signers}
    for label, signer in zip(y, signers, strict=True):
        signer_classes[str(signer)].add(str(label))

    full_coverage = [str(s) for s in unique_signers if required.issubset(signer_classes[str(s)])]
    partial_coverage = [
        str(s) for s in unique_signers if not required.issubset(signer_classes[str(s)])
    ]

    return full_coverage, partial_coverage


def create_dataset_splits(
    X: np.ndarray,
    y: np.ndarray,
    signers: np.ndarray,
    feature_names: list[str],
    random_state: int = 42,
    target_classes: Sequence[str] | None = None,
) -> DatasetSplit:
    """Split dataset into train, validation, and test partitions with strict signer independence.

    Implements Vocabulary-Constrained Signer-Aware Splitting (Stage 3 Option A):
    1. Identifies full-coverage signers and partial-coverage signers dynamically.
    2. Partial-coverage signers are deterministically assigned to the training partition to avoid
       validation or test partitions missing vocabulary classes.
    3. Full-coverage signers are partitioned without signer overlap:
       - 2 full-coverage signers -> TRAIN (when 4 full-coverage signers exist)
       - 1 full-coverage signer -> VALIDATION
       - 1 full-coverage signer -> TEST
    4. Enforces strict zero-leakage signer disjointness:
       train_signers ∩ val_signers = empty
       train_signers ∩ test_signers = empty
       val_signers ∩ test_signers = empty
    5. Validates that every partition contains all required classes.
    """
    if target_classes is not None:
        required_classes = set(target_classes)
    elif set(PRIMARY_CLASSES).issubset(set(y)):
        required_classes = set(PRIMARY_CLASSES)
    else:
        required_classes = set(y)

    full_coverage, partial_coverage = get_signer_coverage(y, signers, target_classes=target_classes)

    if len(full_coverage) < 3:
        raise InsufficientSignersError(
            f"Dataset has an insufficient number of full-coverage signers "
            f"({len(full_coverage)} found). At least 3 full-coverage signers containing "
            f"all {len(required_classes)} required classes are mandatory to construct partitions."
        )

    # Deterministic permutation of full-coverage signers
    rng = np.random.RandomState(random_state)
    permuted_full = [str(s) for s in rng.permutation(sorted(full_coverage))]

    n_full = len(permuted_full)
    n_val = max(1, int(round(n_full * 0.15)))
    n_test = max(1, int(round(n_full * 0.15)))
    if n_val + n_test >= n_full:
        n_val = 1
        n_test = 1

    val_signers_list = permuted_full[:n_val]
    test_signers_list = permuted_full[n_val : n_val + n_test]
    train_full_signers = permuted_full[n_val + n_test :]

    train_signers_set = set(train_full_signers) | set(partial_coverage)
    val_signers_set = set(val_signers_list)
    test_signers_set = set(test_signers_list)

    train_mask = np.isin(signers, list(train_signers_set))
    val_mask = np.isin(signers, list(val_signers_set))
    test_mask = np.isin(signers, list(test_signers_set))

    train_idx = np.where(train_mask)[0]
    val_idx = np.where(val_mask)[0]
    test_idx = np.where(test_mask)[0]

    # Validate all required classes exist in every partition
    for part_name, indices in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        part_classes = set(y[indices])
        missing = required_classes - part_classes
        if missing:
            msg = (
                f"Partition '{part_name}' is missing {len(missing)} "
                f"required classes: {sorted(missing)}"
            )
            raise InsufficientSignersError(msg)

    return DatasetSplit(
        X_train=X[train_idx],
        y_train=y[train_idx],
        signers_train=signers[train_idx],
        X_val=X[val_idx],
        y_val=y[val_idx],
        signers_val=signers[val_idx],
        X_test=X[test_idx],
        y_test=y[test_idx],
        signers_test=signers[test_idx],
        feature_names=feature_names,
    )
