"""Model bundle serialization and validation for sign recognition models.

Handles packing, versioning, integrity validation, and deserialization of
trained scikit-learn classification pipelines.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from asl_translator.application.errors import IncompatibleModelError, ModelLoadError

MODEL_BUNDLE_VERSION = "1.0.0"
FEATURE_SCHEMA_VERSION = "2.0.0"
SUPPORTED_FEATURE_SCHEMA_VERSIONS = frozenset({"1.0.0", "2.0.0", "3.0.0"})
SUPPORTED_FEATURE_SCHEMA_VERSIONS = frozenset({"1.0.0", "2.0.0", "3.0.0", "4.0.0"})
REQUIRED_BUNDLE_KEYS = frozenset(
    {"model_version", "feature_schema_version", "feature_names", "classes", "pipeline", "metadata"}
)


def save_model_bundle(
    pipeline: Any,
    feature_names: list[str],
    classes: list[str],
    file_path: Path | str,
    metadata: dict[str, Any] | None = None,
    model_version: str = MODEL_BUNDLE_VERSION,
    feature_schema_version: str = FEATURE_SCHEMA_VERSION,
) -> Path:
    """Serialize a trained pipeline and associated metadata into a self-contained bundle."""
    target_path = Path(file_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    meta = {
        "created_at": datetime.now(UTC).isoformat(),
        **(metadata or {}),
    }

    bundle: dict[str, Any] = {
        "model_version": model_version,
        "feature_schema_version": feature_schema_version,
        "feature_names": list(feature_names),
        "classes": list(classes),
        "pipeline": pipeline,
        "metadata": meta,
    }

    joblib.dump(bundle, target_path, compress=3)
    return target_path


def load_model_bundle(file_path: Path | str) -> dict[str, Any]:
    """Load and strictly validate a model bundle artifact.

    Raises:
        ModelLoadError: If the file does not exist, cannot be read, or is corrupt.
        IncompatibleModelError: If the bundle schema version is incompatible.
    """
    path = Path(file_path)
    if not path.exists():
        raise ModelLoadError(f"Model file not found at: {path}")
    if not path.is_file():
        raise ModelLoadError(f"Model path is not a file: {path}")

    try:
        bundle = joblib.load(path)
    except Exception as err:
        raise ModelLoadError(f"Failed to read/unpickle model bundle from {path}: {err}") from err

    if not isinstance(bundle, dict):
        raise ModelLoadError(f"Corrupt model artifact: expected dict, got {type(bundle).__name__}")

    missing_keys = REQUIRED_BUNDLE_KEYS - set(bundle.keys())
    if missing_keys:
        raise ModelLoadError(
            f"Corrupt model artifact: missing required keys: {sorted(missing_keys)}"
        )

    if bundle["feature_schema_version"] not in SUPPORTED_FEATURE_SCHEMA_VERSIONS:
        raise IncompatibleModelError(
            f"Incompatible feature schema version '{bundle['feature_schema_version']}' "
            f"(supported: {sorted(SUPPORTED_FEATURE_SCHEMA_VERSIONS)})"
        )

    return bundle
