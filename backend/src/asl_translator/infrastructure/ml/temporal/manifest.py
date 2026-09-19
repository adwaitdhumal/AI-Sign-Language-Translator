"""Experiment manifest generation infrastructure for Stage 4 M8 benchmarking.

Generates reproducible, checksummed experiment manifests recording git commit,
dataset identity (explicitly flagged as UNAVAILABLE when Dataset C is absent,
with zero fabricated hashes), dependency lock state, hardware target,
random seeds, and model/training configurations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, UTC
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

PRE_REGISTERED_SEEDS: tuple[int, ...] = (42, 1337, 2026)


@dataclass(frozen=True)
class ExperimentManifest:
    """Immutable data record capturing complete provenance for an M8 experiment."""

    manifest_version: str
    created_at_utc: str
    git_commit: str
    dataset_manifest_or_version_identity: dict[str, Any]
    dependency_lock_state: dict[str, Any]
    hardware_target: dict[str, Any]
    random_seed: int
    model_configuration: dict[str, Any]
    window_configuration: dict[str, Any]
    preprocessing_configuration: dict[str, Any]
    training_configuration: dict[str, Any]
    evaluation_configuration: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert manifest to standard nested dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize manifest to deterministic formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save(self, output_path: Path | str) -> Path:
        """Write manifest deterministically to target file path."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path


class ExperimentManifestGenerator:
    """Builder for generating verified M8 experiment manifests."""

    REQUIRED_TOP_LEVEL_KEYS: tuple[str, ...] = (
        "git_commit",
        "dataset_manifest_or_version_identity",
        "dependency_lock_state",
        "hardware_target",
        "random_seed",
        "model_configuration",
        "window_configuration",
        "preprocessing_configuration",
        "training_configuration",
        "evaluation_configuration",
    )

    def __init__(self, repo_root: Path | str | None = None) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else Path.cwd()

    def get_git_commit(self) -> str:
        """Retrieve authoritative Git commit SHA from repository."""
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=self.repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            return result.stdout.strip()
        except Exception:
            return "UNKNOWN"

    def inspect_dataset_identity(self, manifest_path: Path | str | None = None) -> dict[str, Any]:
        """Inspect Dataset C manifest without fabricating non-existent hashes or data."""
        if manifest_path is None:
            manifest_path = self.repo_root / "data" / "dataset_c" / "dataset_c_manifest.json"
        else:
            manifest_path = Path(manifest_path)

        if not manifest_path.exists() or not manifest_path.is_file():
            return {
                "status": "UNAVAILABLE",
                "identity": None,
                "manifest_path": str(manifest_path),
                "sha256": None,
                "is_admitted": False,
                "unresolved_reason": "Dataset C physical ingress/admission not yet executed",
            }

        try:
            content_bytes = manifest_path.read_bytes()
            sha256_hash = hashlib.sha256(content_bytes).hexdigest()
            data = json.loads(content_bytes.decode("utf-8"))
            dataset_id = data.get("dataset_id")
            qc_state = data.get("qc_state", "UNVALIDATED")

            return {
                "status": "AVAILABLE" if dataset_id else "INVALID",
                "identity": dataset_id,
                "manifest_path": str(manifest_path),
                "sha256": sha256_hash,
                "is_admitted": qc_state == "ADMITTED",
                "total_clips": data.get("total_clips"),
            }
        except Exception as err:
            return {
                "status": "ERROR",
                "identity": None,
                "manifest_path": str(manifest_path),
                "sha256": None,
                "is_admitted": False,
                "unresolved_reason": f"Failed to parse manifest: {err}",
            }

    def inspect_dependency_lock(self) -> dict[str, Any]:
        """Inspect project lockfile state and core dependency versions."""
        lock_paths = [
            self.repo_root / "backend" / "uv.lock",
            self.repo_root / "uv.lock",
        ]
        lock_info: dict[str, Any] = {
            "lockfile_found": False,
            "lockfile_path": None,
            "lockfile_sha256": None,
        }
        for lp in lock_paths:
            if lp.exists() and lp.is_file():
                lock_info["lockfile_found"] = True
                lock_info["lockfile_path"] = str(lp.relative_to(self.repo_root))
                lock_info["lockfile_sha256"] = hashlib.sha256(lp.read_bytes()).hexdigest()
                break

        # Record runtime package versions
        import numpy as np
        import sklearn
        import torch

        packages = {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        }
        lock_info["runtime_packages"] = packages
        return lock_info

    def inspect_hardware_target(self) -> dict[str, Any]:
        """Inspect hardware and execution device targets."""
        import torch

        cuda_avail = torch.cuda.is_available()
        return {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python_implementation": platform.python_implementation(),
            "cuda_available": cuda_avail,
            "device": "cuda" if cuda_avail else "cpu",
            "cuda_device_name": torch.cuda.get_device_name(0) if cuda_avail else None,
            "cpu_count": platform.os.cpu_count(),
        }

    def create_manifest(
        self,
        model_name: str,
        model_configuration: dict[str, Any],
        window_size: int,
        random_seed: int = 42,
        git_commit: str | None = None,
        dataset_manifest_path: Path | str | None = None,
        stride: int = 1,
        nominal_fps: float = 60.0,
        feature_dim: int = 111,
        preprocessing_configuration: dict[str, Any] | None = None,
        training_configuration: dict[str, Any] | None = None,
        evaluation_configuration: dict[str, Any] | None = None,
    ) -> ExperimentManifest:
        """Create a validated ExperimentManifest instance."""
        commit = git_commit or self.get_git_commit()
        dataset_id = self.inspect_dataset_identity(dataset_manifest_path)
        dep_lock = self.inspect_dependency_lock()
        hw_target = self.inspect_hardware_target()

        window_config = {
            "window_size": window_size,
            "stride": stride,
            "nominal_fps": nominal_fps,
            "temporal_span_ms": (window_size - 1) * (1000.0 / nominal_fps)
            if nominal_fps > 0
            else 0.0,
            "target_feature_schema": "4.0.0",
        }

        prep_config = preprocessing_configuration or {
            "representation_name": "feature_vector_v4",
            "feature_dimension": feature_dim,
            "normalization": "per_split_standard_scaler",
            "fit_split_strictly": "TRAIN",
        }

        train_config = training_configuration or {
            "optimizer": "AdamW",
            "initial_lr": 0.001,
            "lr_schedule": "CosineAnnealingLR",
            "lr_min": 1e-6,
            "warmup_epochs": 5,
            "batch_size": 64,
            "patience": 10,
            "weight_decay": 1e-4,
            "loss_function": "CrossEntropyLoss(label_smoothing=0.05)",
        }

        eval_config = evaluation_configuration or {
            "evaluation_stride": 1,
            "metrics": [
                "Macro_F1",
                "Per_Class_Recall",
                "Worst_Class_Recall",
                "Multiclass_Brier",
                "ECE",
                "tIoU",
                "Boundary_Offset_Error",
                "Exact_Match",
                "NLED",
            ],
            "signer_split_policy": "SIGNER_DISJOINT",
            "sealed_signers": ["D"],
            "bootstrap_replicates": 1000,
        }

        model_config = {
            "model_family": model_name,
            **model_configuration,
        }

        return ExperimentManifest(
            manifest_version="1.0.0",
            created_at_utc=datetime.now(UTC).isoformat(),
            git_commit=commit,
            dataset_manifest_or_version_identity=dataset_id,
            dependency_lock_state=dep_lock,
            hardware_target=hw_target,
            random_seed=random_seed,
            model_configuration=model_config,
            window_configuration=window_config,
            preprocessing_configuration=prep_config,
            training_configuration=train_config,
            evaluation_configuration=eval_config,
        )

    @classmethod
    def validate_manifest_schema(cls, manifest_data: dict[str, Any]) -> tuple[bool, list[str]]:
        """Validate that manifest dictionary contains all mandatory fields."""
        errors: list[str] = []
        for key in cls.REQUIRED_TOP_LEVEL_KEYS:
            if key not in manifest_data:
                errors.append(f"Missing required top-level key: '{key}'")

        ds = manifest_data.get("dataset_manifest_or_version_identity")
        if not isinstance(ds, dict):
            errors.append("dataset_manifest_or_version_identity must be a dictionary")
        elif "status" not in ds:
            errors.append("dataset_manifest_or_version_identity must contain 'status'")

        return len(errors) == 0, errors
