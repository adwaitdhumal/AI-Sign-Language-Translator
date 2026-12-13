"""Offline dataset ingestion and landmark extraction CLI.

Extracts, pads, detects, normalizes, and serializes hand landmarks from the
Pugeault & Bowden ASL Finger Spelling Dataset into Stage-2-normalized Parquet.

Usage:
    uv run python scripts/extract_dataset_landmarks.py \\
        --source <path-or-url> --output data/asl_static_landmarks.parquet
    uv run python scripts/extract_dataset_landmarks.py \\
        --source fingerspelling5.tar.bz2 --max-samples 100
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from asl_translator.config.settings import get_settings
from asl_translator.infrastructure.ml.dataset import (
    ALL_SCHEMA_COLUMNS,
    PRIMARY_CLASSES,
    load_dataset_from_parquet,
)
from asl_translator.infrastructure.ml.dataset_extractor import (
    INVARIANT_TOLERANCE,
    VALID_SIGNERS,
    DatasetLandmarkExtractor,
    ExtractionRecord,
    ExtractionSummary,
    export_records_to_parquet,
    iter_archive_members,
    iter_directory_images,
    load_records_from_parquet,
)
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    EXPECTED_LANDMARK_COUNT,
    GeometricFeatureExtractor,
)
from asl_translator.infrastructure.vision.mediapipe_hand_landmarker import (
    MediaPipeHandLandmarkerAdapter,
    MediaPipeHandLandmarkerConfig,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("extract_dataset_landmarks")

DEFAULT_DATASET_URL = "http://www.cvssp.org/FingerSpellingKinect2011/fingerspelling5.tar.bz2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract and normalize landmarks from Pugeault & Bowden ASL dataset."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=DEFAULT_DATASET_URL,
        help="Path to dataset archive (.tar.bz2/.tar.gz/.tar), extracted directory, or HTTP URL.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/asl_static_landmarks.parquet"),
        help="Output destination for the normalized Parquet dataset.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=Path("data/asl_static_landmarks.checkpoint.parquet"),
        help="Checkpoint Parquet file path for resumable extraction.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=1000,
        help="Save checkpoint every N newly extracted samples.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to hand_landmarker.task model (defaults to configured application settings).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum total successful samples to extract (useful for smoke tests).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Maximum successful samples per class.",
    )
    parser.add_argument(
        "--max-per-signer-class",
        type=int,
        default=None,
        help="Maximum successful samples per signer/class combination.",
    )
    parser.add_argument(
        "--signers",
        type=str,
        default=None,
        help="Comma-separated signers to include (e.g. 'A,B,C').",
    )
    parser.add_argument(
        "--classes",
        type=str,
        default=None,
        help="Comma-separated class labels to include (e.g. 'A,B,C,D').",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write the JSON extraction report.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Run full validation suite on the generated Parquet dataset after extraction.",
    )
    return parser.parse_args()


def format_signer_class_matrix(summary: ExtractionSummary) -> str:
    """Format the complete 5x24 signer x class matrix as a Markdown table."""
    signers = list(VALID_SIGNERS)
    classes = list(PRIMARY_CLASSES)

    header = "| Class | " + " | ".join(f"Signer {s}" for s in signers) + " | Total |"
    separator = "| :---: | " + " | ".join(":---:" for _ in signers) + " | :---: |"
    rows: list[str] = [header, separator]

    signer_col_totals: dict[str, int] = defaultdict(int)
    grand_total = 0

    for c in classes:
        row_cells = [c]
        row_total = 0
        for s in signers:
            cnt = summary.samples_per_signer_class.get(s, {}).get(c, 0)
            row_cells.append(str(cnt))
            row_total += cnt
            signer_col_totals[s] += cnt
        row_cells.append(str(row_total))
        rows.append("| " + " | ".join(row_cells) + " |")
        grand_total += row_total

    total_cells = ["**Total**"]
    for s in signers:
        total_cells.append(f"**{signer_col_totals[s]}**")
    total_cells.append(f"**{grand_total}**")
    rows.append("| " + " | ".join(total_cells) + " |")

    return "\n".join(rows)


def validate_extracted_dataset(
    parquet_path: Path,
    tolerance: float = INVARIANT_TOLERANCE,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Perform strict independent verification of the extracted Parquet dataset.

    Returns:
        (passed, error_messages, metrics_dict)
    """
    errors: list[str] = []
    metrics: dict[str, Any] = {}

    if not parquet_path.is_file():
        return False, [f"Dataset file does not exist: {parquet_path}"], {}

    file_size_bytes = parquet_path.stat().st_size
    metrics["file_size_bytes"] = file_size_bytes
    metrics["file_size_mb"] = round(file_size_bytes / (1024 * 1024), 2)

    # 1. Parquet Schema & Column Names
    table = pq.read_table(str(parquet_path))
    actual_columns = table.column_names
    if actual_columns != list(ALL_SCHEMA_COLUMNS):
        errors.append(
            f"Schema mismatch: expected {len(ALL_SCHEMA_COLUMNS)} columns, "
            f"got {len(actual_columns)}"
        )

    num_rows = table.num_rows
    metrics["num_rows"] = num_rows
    if num_rows == 0:
        errors.append("Dataset has 0 rows.")
        return False, errors, metrics

    col_dict = table.to_pydict()
    sample_ids = col_dict["sample_id"]
    signer_ids = col_dict["signer_id"]
    labels = col_dict["label"]
    handedness_vals = col_dict["handedness"]

    # 2. Duplicate Sample IDs
    unique_ids = set(sample_ids)
    metrics["unique_sample_ids"] = len(unique_ids)
    if len(unique_ids) != num_rows:
        dup_count = num_rows - len(unique_ids)
        errors.append(f"Found {dup_count} duplicate sample IDs.")

    # 3. Class Validation
    unique_labels = sorted(set(labels))
    metrics["unique_classes"] = unique_labels
    metrics["num_unique_classes"] = len(unique_labels)

    expected_classes = sorted(PRIMARY_CLASSES)
    if unique_labels != expected_classes:
        missing = set(expected_classes) - set(unique_labels)
        unexpected = set(unique_labels) - set(expected_classes)
        if missing:
            errors.append(f"Missing required classes: {sorted(missing)}")
        if unexpected:
            errors.append(f"Unexpected classes found (e.g. J/Z): {sorted(unexpected)}")

    # Check minimum samples per class (>= 100)
    class_counts: dict[str, int] = defaultdict(int)
    for lbl in labels:
        class_counts[lbl] += 1
    metrics["samples_per_class"] = dict(sorted(class_counts.items()))

    underrepresented = {cls: cnt for cls, cnt in class_counts.items() if cnt < 100}
    if underrepresented:
        errors.append(f"Classes with fewer than 100 samples: {underrepresented}")

    # 4. Signer Validation
    unique_signers = sorted(set(signer_ids))
    metrics["unique_signers"] = unique_signers
    metrics["num_signers"] = len(unique_signers)
    if len(unique_signers) < 3:
        errors.append(
            f"Spec requires >= 3 signers, but only found {len(unique_signers)}: {unique_signers}"
        )

    signer_counts: dict[str, int] = defaultdict(int)
    for s in signer_ids:
        signer_counts[s] += 1
    metrics["samples_per_signer"] = dict(sorted(signer_counts.items()))

    # 5. Handedness Validation
    handedness_counts: dict[str, int] = defaultdict(int)
    for h in handedness_vals:
        handedness_counts[h] += 1
    metrics["handedness_counts"] = dict(sorted(handedness_counts.items()))

    # 6. Coordinate Values & Normalization Invariants
    x0 = np.array(col_dict["landmark_0_x"], dtype=np.float32)
    y0 = np.array(col_dict["landmark_0_y"], dtype=np.float32)
    z0 = np.array(col_dict["landmark_0_z"], dtype=np.float32)

    x9 = np.array(col_dict["landmark_9_x"], dtype=np.float32)
    y9 = np.array(col_dict["landmark_9_y"], dtype=np.float32)
    z9 = np.array(col_dict["landmark_9_z"], dtype=np.float32)

    # Check non-finite coordinates across all 63 columns
    non_finite_count = 0
    for i in range(EXPECTED_LANDMARK_COUNT):
        for axis in ("x", "y", "z"):
            arr = np.array(col_dict[f"landmark_{i}_{axis}"], dtype=np.float32)
            if not np.all(np.isfinite(arr)):
                non_finite_count += int(np.sum(~np.isfinite(arr)))

    metrics["non_finite_coordinates"] = non_finite_count
    if non_finite_count > 0:
        errors.append(f"Found {non_finite_count} non-finite coordinate values in Parquet table.")

    # Wrist origin invariant: sqrt(x0^2 + y0^2 + z0^2) <= tolerance
    wrist_dists = np.sqrt(x0**2 + y0**2 + z0**2)
    max_wrist_dist = float(np.max(wrist_dists))
    metrics["max_wrist_origin_distance"] = round(max_wrist_dist, 7)
    if max_wrist_dist > tolerance:
        violations = int(np.sum(wrist_dists > tolerance))
        errors.append(
            f"Wrist origin invariant violated in {violations} samples "
            f"(max dist={max_wrist_dist:.6f} > {tolerance})"
        )

    # Scale invariant: |dist(0, 9) - 1.0| <= tolerance
    scale_dists = np.sqrt((x9 - x0) ** 2 + (y9 - y0) ** 2 + (z9 - z0) ** 2)
    max_scale_diff = float(np.max(np.abs(scale_dists - 1.0)))
    metrics["max_scale_invariant_diff"] = round(max_scale_diff, 7)
    if max_scale_diff > tolerance:
        violations = int(np.sum(np.abs(scale_dists - 1.0) > tolerance))
        errors.append(
            f"Scale invariant violated in {violations} samples "
            f"(max diff={max_scale_diff:.6f} > {tolerance})"
        )

    # 7. Ingestion test through load_dataset_from_parquet
    try:
        extractor = GeometricFeatureExtractor()
        X, y, signers, summary = load_dataset_from_parquet(parquet_path, extractor)
        metrics["feature_matrix_shape"] = list(X.shape)
        if X.shape != (num_rows, 107):
            errors.append(
                f"Feature matrix shape mismatch: expected ({num_rows}, 107), got {X.shape}"
            )
        if not np.all(np.isfinite(X)):
            errors.append("Feature matrix X contains NaN or infinite values.")
        if len(y) != num_rows:
            errors.append(f"Label vector y length {len(y)} != num_rows {num_rows}")
        if len(signers) != num_rows:
            errors.append(f"Signers vector length {len(signers)} != num_rows {num_rows}")
    except Exception as exc:
        errors.append(f"Failed to ingest dataset through load_dataset_from_parquet: {exc}")

    passed = len(errors) == 0
    return passed, errors, metrics


def main() -> int:
    args = parse_args()
    settings = get_settings()

    model_path = args.model_path or settings.hand_landmarker_model_path
    if not model_path.is_file():
        logger.error(f"MediaPipe model file not found at: {model_path}")
        return 1

    logger.info("Initializing MediaPipeHandLandmarkerAdapter...")
    landmarker_config = MediaPipeHandLandmarkerConfig(
        model_path=model_path,
        max_num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    adapter = MediaPipeHandLandmarkerAdapter(landmarker_config)
    extractor = DatasetLandmarkExtractor(adapter, target_size=256)

    # Resolve filters
    filter_signers = (
        {s.strip().upper() for s in args.signers.split(",") if s.strip()} if args.signers else None
    )
    filter_classes = (
        {c.strip().upper() for c in args.classes.split(",") if c.strip()} if args.classes else None
    )

    logger.info(f"Source: {args.source}")
    logger.info(f"Output destination: {args.output}")
    logger.info(f"Checkpoint path: {args.checkpoint_path}")

    # Checkpoint recovery check
    initial_records: list[ExtractionRecord] = []
    if args.checkpoint_path and args.checkpoint_path.is_file():
        try:
            initial_records = load_records_from_parquet(args.checkpoint_path)
            logger.info(
                f"Found checkpoint at {args.checkpoint_path} with "
                f"{len(initial_records)} records. Resuming..."
            )
        except Exception as exc:
            logger.warning(
                f"Failed to load checkpoint from {args.checkpoint_path} ({exc}). Starting fresh."
            )
            initial_records = []

    # Member tracking counter
    archive_members_count = 0

    def count_member(item: Any) -> None:
        nonlocal archive_members_count
        archive_members_count += 1

    source_path = Path(args.source)
    if source_path.is_dir():
        logger.info(f"Reading from local directory: {source_path}")
        stream = iter_directory_images(source_path, on_file=count_member)
    else:
        logger.info(f"Streaming from archive: {args.source}")
        stream = iter_archive_members(args.source, on_member=count_member)

    logger.info("Starting landmark extraction pipeline...")
    records, summary = extractor.process_stream(
        stream,
        max_samples=args.max_samples,
        max_per_class=args.max_per_class,
        max_per_signer_class=args.max_per_signer_class,
        filter_signers=filter_signers,
        filter_classes=filter_classes,
        checkpoint_path=args.checkpoint_path,
        checkpoint_interval=args.checkpoint_interval,
        initial_records=initial_records,
    )

    summary.total_archive_members_encountered = archive_members_count

    if not records:
        logger.error("No valid landmark records were extracted. Aborting export.")
        return 1

    # Final Export to Parquet
    logger.info(f"Exporting {len(records)} records to {args.output}...")
    export_records_to_parquet(records, args.output)
    file_size_bytes = args.output.stat().st_size
    file_size_kb = file_size_bytes / 1024.0
    file_size_mb = file_size_bytes / (1024.0 * 1024.0)
    summary.output_parquet_row_count = len(records)
    summary.output_file_size_bytes = file_size_bytes

    logger.info(
        f"Parquet file written successfully ({file_size_mb:.2f} MB / {file_size_kb:.1f} KB)."
    )

    # Signer x Class Matrix
    matrix_table = format_signer_class_matrix(summary)

    # Print Full Extraction Summary Report
    print("\n" + "=" * 70)
    print("FULL DATASET EXTRACTION SUMMARY REPORT")
    print("=" * 70)
    print(f"Total Archive Members Encountered: {summary.total_archive_members_encountered}")
    print(f"Color Images Discovered:           {summary.total_color_images_discovered}")
    print(f"Images Processed:                  {summary.images_processed}")
    print(f"Successful Detections:             {summary.successful_detections}")
    print(f"Failed Detections:                 {summary.failed_detections}")
    print(f"Detection Rate:                    {summary.detection_rate * 100:.2f}%")
    print(f"Normalization Failures:            {summary.normalization_failures}")
    print(f"Invalid Landmark Records:          {summary.invalid_landmark_records}")
    print(f"Duplicate Sample IDs:              {summary.duplicate_sample_ids}")
    print(f"Excluded Files Count:              {summary.excluded_files_count}")
    print(f"Processing Duration:               {summary.processing_time_sec:.2f}s")
    print(f"Output Parquet Row Count:          {summary.output_parquet_row_count}")
    print(
        f"Output File Size:                  "
        f"{summary.output_file_size_bytes} bytes ({file_size_mb:.2f} MB)"
    )
    print("-" * 70)
    print("Samples per Signer:")
    for s, cnt in sorted(summary.samples_per_signer.items()):
        print(f"  Signer {s}: {cnt}")
    print("-" * 70)
    print("Samples per Class:")
    for c, cnt in sorted(summary.samples_per_class.items()):
        print(f"  Class {c}: {cnt}")
    print("-" * 70)
    print("Handedness Distribution:")
    for h, cnt in sorted(summary.handedness_counts.items()):
        print(f"  {h}: {cnt}")
    if summary.failure_reasons:
        print("-" * 70)
        print("Failure Reasons Breakdown:")
        for r, cnt in sorted(summary.failure_reasons.items()):
            print(f"  {r}: {cnt}")
    print("=" * 70)
    print("\nSIGNER x CLASS DISTRIBUTION MATRIX:\n")
    print(matrix_table)
    print("\n" + "=" * 70 + "\n")

    # Independent Validation
    validation_passed = True
    val_errors: list[str] = []
    val_metrics: dict[str, Any] = {}
    if args.verify:
        logger.info("Executing independent dataset validation...")
        validation_passed, val_errors, val_metrics = validate_extracted_dataset(args.output)
        if validation_passed:
            logger.info("VALIDATION PASSED: All Stage 2 & Stage 3 dataset invariants verified!")
        else:
            logger.error(f"VALIDATION FAILED: {len(val_errors)} errors detected:")
            for err in val_errors:
                logger.error(f"  - {err}")

    # JSON report export
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        report_data = summary.to_dict()
        report_data["source"] = str(args.source)
        report_data["output_file"] = str(args.output)
        report_data["output_file_size_bytes"] = file_size_bytes
        report_data["output_file_size_mb"] = round(file_size_mb, 2)
        report_data["validation_passed"] = validation_passed
        report_data["validation_errors"] = val_errors
        report_data["validation_metrics"] = val_metrics
        args.report_json.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
        logger.info(f"Extraction report written to {args.report_json}")

    return 0 if validation_passed else 1


if __name__ == "__main__":
    sys.exit(main())
