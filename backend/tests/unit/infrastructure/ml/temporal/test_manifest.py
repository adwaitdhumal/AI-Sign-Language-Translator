"""Unit tests for ExperimentManifest and ExperimentManifestGenerator.

Verifies schema completeness, deterministic serialization, mandatory field validation,
and un-fabricated Dataset C identity handling when data is unavailable.
"""

import json
from pathlib import Path

from asl_translator.infrastructure.ml.temporal.manifest import (
    PRE_REGISTERED_SEEDS,
    ExperimentManifestGenerator,
)


class TestExperimentManifest:
    """Test suite for experiment manifest generation and provenance validation."""

    def test_manifest_creation_and_required_fields(self, tmp_path: Path) -> None:
        """Generator must create a manifest containing all required top-level keys."""
        generator = ExperimentManifestGenerator(repo_root=tmp_path)
        manifest = generator.create_manifest(
            model_name="CAUSAL_TCN",
            model_configuration={"channels": 64, "layers": 3},
            window_size=12,
            random_seed=42,
        )

        manifest_dict = manifest.to_dict()

        for key in ExperimentManifestGenerator.REQUIRED_TOP_LEVEL_KEYS:
            assert key in manifest_dict, f"Missing required top-level key: {key}"

        assert manifest.manifest_version == "1.0.0"
        assert manifest.random_seed in PRE_REGISTERED_SEEDS
        assert manifest.window_configuration["window_size"] == 12

    def test_unfabricated_dataset_c_identity_when_absent(self, tmp_path: Path) -> None:
        """When Dataset C is absent, manifest must report UNAVAILABLE with zero fake hashes."""
        generator = ExperimentManifestGenerator(repo_root=tmp_path)
        manifest = generator.create_manifest(
            model_name="TEMPORAL_MLP",
            model_configuration={"hidden_dims": [256, 128]},
            window_size=12,
            random_seed=1337,
            dataset_manifest_path=tmp_path / "non_existent_manifest.json",
        )

        ds_id = manifest.dataset_manifest_or_version_identity
        assert ds_id["status"] == "UNAVAILABLE"
        assert ds_id["identity"] is None
        assert ds_id["sha256"] is None
        assert ds_id["is_admitted"] is False
        assert "not yet executed" in ds_id["unresolved_reason"]

    def test_deterministic_json_serialization(self, tmp_path: Path) -> None:
        """Serialized JSON must be identical across multiple calls with same data (sorted keys)."""
        generator = ExperimentManifestGenerator(repo_root=tmp_path)
        manifest = generator.create_manifest(
            model_name="CAUSAL_GRU",
            model_configuration={"hidden_dim": 64},
            window_size=16,
            random_seed=2026,
            git_commit="test_commit_hash",
        )

        json1 = manifest.to_json()
        json2 = manifest.to_json()
        assert json1 == json2

        # Validate that keys are sorted
        data = json.loads(json1)
        keys = list(data.keys())
        assert keys == sorted(keys)

    def test_save_manifest_to_disk(self, tmp_path: Path) -> None:
        """Manifest save must write valid UTF-8 JSON to disk."""
        generator = ExperimentManifestGenerator(repo_root=tmp_path)
        manifest = generator.create_manifest(
            model_name="TEMPORAL_MLP",
            model_configuration={},
            window_size=12,
            random_seed=42,
        )

        out_file = tmp_path / "artifacts" / "test_manifest.json"
        saved_path = manifest.save(out_file)

        assert saved_path.exists()
        assert saved_path.is_file()

        loaded_data = json.loads(saved_path.read_text(encoding="utf-8"))
        is_valid, errors = ExperimentManifestGenerator.validate_manifest_schema(loaded_data)
        assert is_valid, f"Validation failed: {errors}"

    def test_manifest_schema_validation_detects_missing_keys(self) -> None:
        """Schema validator must flag missing mandatory fields."""
        incomplete_manifest = {
            "git_commit": "abc123",
            "random_seed": 42,
        }
        is_valid, errors = ExperimentManifestGenerator.validate_manifest_schema(incomplete_manifest)
        assert not is_valid
        assert any("dataset_manifest_or_version_identity" in err for err in errors)
