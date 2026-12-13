"""Offline dataset ingestion and landmark extraction engine.

Processes raw color images from the Pugeault & Bowden ASL Finger Spelling Dataset
(Dataset A / dataset5), applies 256x256 canvas padding, runs the Stage 2 MediaPipe
Hand Landmarker, validates Stage 2 normalization invariants, and exports Stage-2-normalized
landmarks to Apache Parquet.
"""

from __future__ import annotations

import io
import logging
import math
import tarfile
import time
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from asl_translator.domain.vision.errors import DegenerateHandGeometryError
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.domain.vision.normalization import normalize_hand
from asl_translator.infrastructure.ml.dataset import LANDMARK_COORD_COLUMNS, PRIMARY_CLASSES
from asl_translator.infrastructure.ml.geometric_feature_extractor import EXPECTED_LANDMARK_COUNT
from asl_translator.infrastructure.vision.mediapipe_hand_landmarker import (
    MediaPipeHandLandmarkerAdapter,
)

VALID_SIGNERS: tuple[str, ...] = ("A", "B", "C", "D", "E")
PRIMARY_CLASSES_SET: frozenset[str] = frozenset(PRIMARY_CLASSES)
INVARIANT_TOLERANCE: float = 1e-3

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ExtractedMetadata:
    """Metadata derived deterministically from archive/image file path."""

    sample_id: str
    signer_id: str
    label: str
    raw_path: str


@dataclass(frozen=True, slots=True)
class ExtractionRecord:
    """A single successfully extracted, normalized sample."""

    sample_id: str
    signer_id: str
    label: str
    handedness: str
    landmarks: tuple[NormalizedLandmark, ...]

    def to_row_dict(self) -> dict[str, Any]:
        """Convert record to a flat dictionary conforming to ALL_SCHEMA_COLUMNS."""
        row: dict[str, Any] = {
            "sample_id": self.sample_id,
            "signer_id": self.signer_id,
            "label": self.label,
            "handedness": self.handedness,
        }
        for i, lm in enumerate(self.landmarks):
            row[f"landmark_{i}_x"] = float(lm.x)
            row[f"landmark_{i}_y"] = float(lm.y)
            row[f"landmark_{i}_z"] = float(lm.z)
        return row


@dataclass(slots=True)
class ExtractionSummary:
    """Deterministic extraction statistics and metrics."""

    total_archive_members_encountered: int = 0
    total_color_images_discovered: int = 0
    images_processed: int = 0
    successful_detections: int = 0
    failed_detections: int = 0
    detection_rate: float = 0.0
    normalization_failures: int = 0
    invalid_landmark_records: int = 0
    duplicate_sample_ids: int = 0
    samples_per_class: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    samples_per_signer: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    samples_per_signer_class: dict[str, dict[str, int]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int))
    )
    handedness_counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    excluded_files_count: int = 0
    failure_reasons: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    processing_time_sec: float = 0.0
    output_parquet_row_count: int = 0
    output_file_size_bytes: int = 0

    def compute_metrics(self) -> None:
        """Update derived metrics like detection_rate."""
        if self.images_processed > 0:
            self.detection_rate = self.successful_detections / self.images_processed
        else:
            self.detection_rate = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to a standard dictionary."""
        return {
            "total_archive_members_encountered": self.total_archive_members_encountered,
            "total_color_images_discovered": self.total_color_images_discovered,
            "images_processed": self.images_processed,
            "successful_detections": self.successful_detections,
            "failed_detections": self.failed_detections,
            "detection_rate": round(self.detection_rate, 4),
            "normalization_failures": self.normalization_failures,
            "invalid_landmark_records": self.invalid_landmark_records,
            "duplicate_sample_ids": self.duplicate_sample_ids,
            "samples_per_class": dict(sorted(self.samples_per_class.items())),
            "samples_per_signer": dict(sorted(self.samples_per_signer.items())),
            "samples_per_signer_class": {
                s: dict(sorted(cls_map.items()))
                for s, cls_map in sorted(self.samples_per_signer_class.items())
            },
            "handedness_counts": dict(sorted(self.handedness_counts.items())),
            "excluded_files_count": self.excluded_files_count,
            "failure_reasons": dict(sorted(self.failure_reasons.items())),
            "processing_time_sec": round(self.processing_time_sec, 2),
            "output_parquet_row_count": self.output_parquet_row_count,
            "output_file_size_bytes": self.output_file_size_bytes,
        }


def parse_archive_member_path(path_str: str) -> ExtractedMetadata | None:
    """Derive signer_id, label, and sample_id from a dataset file path.

    Expected formats:
    - dataset5/<signer>/<letter>/color_<index>.png
    - <signer>/<letter>/color_<index>.png

    Returns None for:
    - Non-color files (e.g. depth_*.png)
    - Dynamic letters ('j', 'z') or letters outside PRIMARY_CLASSES
    - Unknown signers (outside 'A'..'E')
    - Non-png files or malformed folder hierarchies
    """
    normalized = path_str.replace("\\", "/").strip("/")
    parts = [p for p in normalized.split("/") if p]

    if not parts:
        return None

    # Strip leading 'dataset5' if present
    if parts[0].lower() == "dataset5":
        parts = parts[1:]

    # Must have at least signer, letter, filename
    if len(parts) < 3:
        return None

    signer_candidate = parts[0].upper()
    if signer_candidate not in VALID_SIGNERS:
        return None

    letter_candidate = parts[1].upper()
    # Exclude dynamic letters J and Z, and non-primary classes
    if letter_candidate not in PRIMARY_CLASSES_SET:
        return None

    filename = parts[-1]
    if not filename.lower().endswith(".png"):
        return None

    # Strictly process color images only (exclude depth_*.png)
    if not filename.lower().startswith("color_"):
        return None

    stem = filename.rsplit(".", 1)[0]
    sample_id = f"{signer_candidate}_{letter_candidate}_{stem}"

    return ExtractedMetadata(
        sample_id=sample_id,
        signer_id=signer_candidate,
        label=letter_candidate,
        raw_path=path_str,
    )


def pad_image_to_square(image_bytes: bytes, target_size: int = 256) -> bytes:
    """Pad a cropped hand image centered onto a target_size x target_size RGB canvas.

    MediaPipe Hand Landmarker's SSD Palm Detector requires surrounding context.
    This centers the cropped hand with zero-value (black) border padding.
    """
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Failed to decode image bytes: {exc}") from exc

    w, h = img.size
    if w == 0 or h == 0:
        raise ValueError(f"Invalid image dimensions: {w}x{h}")

    # Scale down preserving aspect ratio if dimensions exceed target_size
    if w > target_size or h > target_size:
        scale = target_size / max(w, h)
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        w, h = img.size

    canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    offset_x = (target_size - w) // 2
    offset_y = (target_size - h) // 2
    canvas.paste(img, (offset_x, offset_y))

    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def validate_normalized_invariants(
    hand: NormalizedHand, tolerance: float = INVARIANT_TOLERANCE
) -> None:
    """Validate that the NormalizedHand strictly satisfies Stage 2 normalization invariants.

    Invariants:
    1. Exactly 21 landmarks.
    2. All coordinates are finite.
    3. Wrist (landmark 0) is situated at origin (0, 0, 0) within tolerance.
    4. Euclidean distance from wrist (0) to middle MCP (9) is 1.0 within tolerance.
    """
    if len(hand.landmarks) != EXPECTED_LANDMARK_COUNT:
        raise ValueError(f"Expected {EXPECTED_LANDMARK_COUNT} landmarks, got {len(hand.landmarks)}")

    for i, lm in enumerate(hand.landmarks):
        if not (math.isfinite(lm.x) and math.isfinite(lm.y) and math.isfinite(lm.z)):
            raise ValueError(
                f"Landmark {i} contains non-finite coordinate: ({lm.x}, {lm.y}, {lm.z})"
            )

    # Wrist origin invariant
    w = hand.landmarks[0]
    wrist_dist = math.sqrt(w.x**2 + w.y**2 + w.z**2)
    if wrist_dist > tolerance:
        raise ValueError(
            f"Wrist landmark is not at origin: dist={wrist_dist:.6f} > tolerance={tolerance}"
        )

    # Scale invariant: wrist (0) to middle MCP (9)
    m = hand.landmarks[9]
    scale_dist = math.sqrt((m.x - w.x) ** 2 + (m.y - w.y) ** 2 + (m.z - w.z) ** 2)
    if abs(scale_dist - 1.0) > tolerance:
        raise ValueError(
            f"Middle MCP scale distance is {scale_dist:.6f}, expected 1.0 (+/- {tolerance})"
        )


def build_pyarrow_schema() -> pa.Schema:
    """Construct PyArrow schema strictly matching ALL_SCHEMA_COLUMNS."""
    fields = [
        pa.field("sample_id", pa.string(), nullable=False),
        pa.field("signer_id", pa.string(), nullable=False),
        pa.field("label", pa.string(), nullable=False),
        pa.field("handedness", pa.string(), nullable=False),
    ]
    for col in LANDMARK_COORD_COLUMNS:
        fields.append(pa.field(col, pa.float32(), nullable=False))
    return pa.schema(fields)


def export_records_to_parquet(
    records: Sequence[ExtractionRecord],
    output_path: Path | str,
) -> None:
    """Export validated extraction records to a Parquet file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    schema = build_pyarrow_schema()
    arrays: list[pa.Array] = []

    # Metadata columns
    arrays.append(pa.array([r.sample_id for r in records], type=pa.string()))
    arrays.append(pa.array([r.signer_id for r in records], type=pa.string()))
    arrays.append(pa.array([r.label for r in records], type=pa.string()))
    arrays.append(pa.array([r.handedness for r in records], type=pa.string()))

    # 63 coordinate columns
    # Transpose landmarks into column arrays
    n_records = len(records)
    coord_matrices = np.empty((n_records, EXPECTED_LANDMARK_COUNT, 3), dtype=np.float32)
    for row_idx, r in enumerate(records):
        for lm_idx, lm in enumerate(r.landmarks):
            coord_matrices[row_idx, lm_idx, 0] = lm.x
            coord_matrices[row_idx, lm_idx, 1] = lm.y
            coord_matrices[row_idx, lm_idx, 2] = lm.z

    for lm_idx in range(EXPECTED_LANDMARK_COUNT):
        for axis_idx in range(3):
            col_data = coord_matrices[:, lm_idx, axis_idx]
            arrays.append(pa.array(col_data, type=pa.float32()))

    table = pa.Table.from_arrays(arrays, schema=schema)
    tmp_path = path.with_suffix(".tmp.parquet")
    pq.write_table(table, str(tmp_path), compression="snappy")
    tmp_path.replace(path)


def load_records_from_parquet(parquet_path: Path | str) -> list[ExtractionRecord]:
    """Load previously exported ExtractionRecords from a Parquet file.

    Enables resuming interrupted extractions from a checkpoint file.
    """
    path = Path(parquet_path)
    if not path.is_file():
        raise FileNotFoundError(f"Parquet file not found: {path}")

    table = pq.read_table(str(path))
    col_dict = table.to_pydict()
    n_rows = table.num_rows

    sample_ids = col_dict["sample_id"]
    signer_ids = col_dict["signer_id"]
    labels = col_dict["label"]
    handednesses = col_dict["handedness"]

    # Pre-extract coordinate columns
    xs = [col_dict[f"landmark_{i}_x"] for i in range(EXPECTED_LANDMARK_COUNT)]
    ys = [col_dict[f"landmark_{i}_y"] for i in range(EXPECTED_LANDMARK_COUNT)]
    zs = [col_dict[f"landmark_{i}_z"] for i in range(EXPECTED_LANDMARK_COUNT)]

    records: list[ExtractionRecord] = []
    for row_idx in range(n_rows):
        lms = tuple(
            NormalizedLandmark(
                x=float(xs[i][row_idx]),
                y=float(ys[i][row_idx]),
                z=float(zs[i][row_idx]),
            )
            for i in range(EXPECTED_LANDMARK_COUNT)
        )
        records.append(
            ExtractionRecord(
                sample_id=str(sample_ids[row_idx]),
                signer_id=str(signer_ids[row_idx]),
                label=str(labels[row_idx]),
                handedness=str(handednesses[row_idx]),
                landmarks=lms,
            )
        )
    return records


class DatasetLandmarkExtractor:
    """Extracts, normalizes, and records landmarks from raw image streams."""

    def __init__(
        self,
        landmarker_adapter: MediaPipeHandLandmarkerAdapter,
        target_size: int = 256,
    ) -> None:
        self._adapter = landmarker_adapter
        self._target_size = target_size

    def extract_single_image(
        self,
        raw_bytes: bytes,
        meta: ExtractedMetadata,
    ) -> ExtractionRecord | None:
        """Process one image through padding, MediaPipe, normalization, and validation.

        Returns ExtractionRecord on success, or None on failure.
        Raises specific ValueError or DegenerateHandGeometryError on unhandled errors.
        """
        # 1. Canvas padding
        padded_bytes = pad_image_to_square(raw_bytes, target_size=self._target_size)

        # 2. MediaPipe Detection
        result = self._adapter.extract(padded_bytes)
        if not result.hands:
            return None

        # Take primary detected hand (index 0)
        detected_hand = result.hands[0]

        # 3. Stage 2 Normalization
        norm_hand = normalize_hand(detected_hand)

        # 4. Invariants Defense
        validate_normalized_invariants(norm_hand)

        handedness_str = (
            detected_hand.handedness.value
            if detected_hand.handedness != Handedness.UNKNOWN
            else "Unknown"
        )

        return ExtractionRecord(
            sample_id=meta.sample_id,
            signer_id=meta.signer_id,
            label=meta.label,
            handedness=handedness_str,
            landmarks=norm_hand.landmarks,
        )

    def process_stream(
        self,
        items: Iterable[tuple[ExtractedMetadata, bytes]],
        max_samples: int | None = None,
        max_per_class: int | None = None,
        max_per_signer_class: int | None = None,
        filter_signers: set[str] | None = None,
        filter_classes: set[str] | None = None,
        checkpoint_path: Path | str | None = None,
        checkpoint_interval: int = 1000,
        initial_records: Sequence[ExtractionRecord] | None = None,
    ) -> tuple[list[ExtractionRecord], ExtractionSummary]:
        """Process an iterable stream of (ExtractedMetadata, image_bytes) items."""
        start_time = time.perf_counter()
        summary = ExtractionSummary()
        records: list[ExtractionRecord] = []
        checkpoint_ids: set[str] = (
            {rec.sample_id for rec in initial_records} if initial_records else set()
        )
        seen_in_stream: set[str] = set()
        class_record_counts: dict[str, int] = defaultdict(int)
        signer_class_record_counts: dict[tuple[str, str], int] = defaultdict(int)

        # Restore from initial records if provided (e.g. checkpoint recovery)
        if initial_records:
            for init_rec in initial_records:
                records.append(init_rec)
                summary.successful_detections += 1
                summary.samples_per_class[init_rec.label] += 1
                summary.samples_per_signer[init_rec.signer_id] += 1
                summary.samples_per_signer_class[init_rec.signer_id][init_rec.label] += 1
                summary.handedness_counts[init_rec.handedness] += 1
                class_record_counts[init_rec.label] += 1
                signer_class_record_counts[(init_rec.signer_id, init_rec.label)] += 1

        new_samples_since_checkpoint = 0

        for meta, raw_bytes in items:
            summary.total_color_images_discovered += 1

            # Filter signers if specified
            if filter_signers and meta.signer_id not in filter_signers:
                summary.excluded_files_count += 1
                continue

            # Filter classes if specified
            if filter_classes and meta.label not in filter_classes:
                summary.excluded_files_count += 1
                continue

            # Per-class limit check
            if max_per_class is not None and class_record_counts[meta.label] >= max_per_class:
                summary.excluded_files_count += 1
                continue

            # Per-signer-class limit check
            if (
                max_per_signer_class is not None
                and signer_class_record_counts[(meta.signer_id, meta.label)] >= max_per_signer_class
            ):
                summary.excluded_files_count += 1
                continue

            # Check duplicate sample ID in stream
            if meta.sample_id in seen_in_stream:
                summary.duplicate_sample_ids += 1
                summary.failure_reasons["DUPLICATE_SAMPLE_ID"] += 1
                continue

            seen_in_stream.add(meta.sample_id)

            # Skip processing if already extracted in checkpoint
            if meta.sample_id in checkpoint_ids:
                summary.images_processed += 1
                continue

            summary.images_processed += 1

            # Execute pipeline
            try:
                rec = self.extract_single_image(raw_bytes, meta)
            except DegenerateHandGeometryError:
                summary.normalization_failures += 1
                summary.failed_detections += 1
                summary.failure_reasons["DEGENERATE_HAND_GEOMETRY"] += 1
                continue
            except ValueError as val_err:
                summary.normalization_failures += 1
                summary.invalid_landmark_records += 1
                summary.failed_detections += 1
                summary.failure_reasons[f"INVALID_GEOMETRY_{val_err}"] += 1
                continue
            except Exception as exc:
                summary.failed_detections += 1
                summary.failure_reasons[f"ERROR_{type(exc).__name__}"] += 1
                continue

            if rec is None:
                summary.failed_detections += 1
                summary.failure_reasons["NO_HAND_DETECTED"] += 1
                continue

            # Success
            records.append(rec)
            summary.successful_detections += 1
            summary.samples_per_class[meta.label] += 1
            summary.samples_per_signer[meta.signer_id] += 1
            summary.samples_per_signer_class[meta.signer_id][meta.label] += 1
            summary.handedness_counts[rec.handedness] += 1
            class_record_counts[meta.label] += 1
            signer_class_record_counts[(meta.signer_id, meta.label)] += 1
            new_samples_since_checkpoint += 1

            # Periodic checkpoint export
            if checkpoint_path and new_samples_since_checkpoint >= checkpoint_interval:
                export_records_to_parquet(records, checkpoint_path)
                logger.info(
                    f"Checkpoint saved: {len(records)} records written to {checkpoint_path}"
                )
                new_samples_since_checkpoint = 0

            # Periodic progress logging
            if summary.images_processed % 1000 == 0:
                summary.compute_metrics()
                logger.info(
                    f"Progress: {summary.images_processed} images processed | "
                    f"{summary.successful_detections} detected "
                    f"({summary.detection_rate * 100:.1f}%) | "
                    f"{summary.failed_detections} failed"
                )

            if max_samples is not None and len(records) >= max_samples:
                break

        # Final checkpoint sync if any new samples
        if checkpoint_path and new_samples_since_checkpoint > 0:
            export_records_to_parquet(records, checkpoint_path)
            logger.info(f"Final checkpoint: {len(records)} records written to {checkpoint_path}")

        summary.processing_time_sec = time.perf_counter() - start_time
        summary.compute_metrics()
        return records, summary


def iter_archive_members(
    archive_path_or_url: str | Path,
    on_member: Callable[[tarfile.TarInfo], None] | None = None,
) -> Generator[tuple[ExtractedMetadata, bytes], None, None]:
    """Stream color images from a local tar archive (.tar.bz2, .tar.gz, .tar) or HTTP URL."""
    path_str = str(archive_path_or_url)
    is_url = path_str.startswith("http://") or path_str.startswith("https://")

    if is_url:
        req = urllib.request.Request(path_str, headers={"User-Agent": "Mozilla/5.0"})
        with (
            urllib.request.urlopen(req, timeout=60) as stream_obj,
            tarfile.open(fileobj=stream_obj, mode="r|*") as tar,
        ):
            for member in tar:
                if on_member is not None:
                    on_member(member)
                if not member.isfile():
                    continue
                meta = parse_archive_member_path(member.name)
                if meta is None:
                    continue
                f = tar.extractfile(member)
                if f is None:
                    continue
                yield meta, f.read()
    else:
        local_path = Path(path_str)
        if not local_path.is_file():
            raise FileNotFoundError(f"Archive file not found: {local_path}")
        with (
            local_path.open("rb") as stream_obj,
            tarfile.open(fileobj=stream_obj, mode="r|*") as tar,
        ):
            for member in tar:
                if on_member is not None:
                    on_member(member)
                if not member.isfile():
                    continue
                meta = parse_archive_member_path(member.name)
                if meta is None:
                    continue
                f = tar.extractfile(member)
                if f is None:
                    continue
                yield meta, f.read()


def iter_directory_images(
    dir_path: Path | str,
    on_file: Callable[[Path], None] | None = None,
) -> Generator[tuple[ExtractedMetadata, bytes], None, None]:
    """Stream color images from an extracted directory on disk."""
    root = Path(dir_path)
    if not root.is_dir():
        raise NotADirectoryError(f"Directory not found: {root}")

    for file_path in root.rglob("*.png"):
        if on_file is not None:
            on_file(file_path)
        rel_path = file_path.relative_to(root).as_posix()
        meta = parse_archive_member_path(rel_path)
        if meta is None:
            continue
        raw_bytes = file_path.read_bytes()
        yield meta, raw_bytes
