"""Unit tests for M8 continuous benchmark runner script.

Verifies fail-closed execution on missing Dataset C, prohibition of synthetic/fallback
datasets, configuration argument parsing, and Signer D sequestration verification.
"""

from pathlib import Path
import subprocess
import sys
import pytest

from backend.scripts.run_m8_continuous_benchmark import (
    build_model_candidate,
    verify_dataset_c_preconditions,
)


class TestBenchmarkRunner:
    """Test suite for benchmark execution safety guards and configuration handling."""

    def test_verify_preconditions_fails_closed_when_data_root_absent(self, tmp_path: Path) -> None:
        """Missing Dataset C data root must cause fail-closed precondition check."""
        non_existent_root = tmp_path / "dataset_c_missing"
        non_existent_manifest = tmp_path / "dataset_c_manifest.json"

        is_valid, errors = verify_dataset_c_preconditions(
            data_root=non_existent_root,
            manifest_path=non_existent_manifest,
        )
        assert not is_valid
        assert any("root directory does not exist" in err for err in errors)
        assert any("manifest does not exist" in err for err in errors)

    def test_verify_preconditions_fails_closed_on_unadmitted_manifest(self, tmp_path: Path) -> None:
        """A manifest that is not marked ADMITTED must fail precondition verification."""
        data_root = tmp_path / "data_c"
        data_root.mkdir()
        manifest_path = data_root / "dataset_c_manifest.json"
        manifest_path.write_text(
            '{"dataset_id": "dataset_c_pilot", "qc_state": "PENDING_QC"}',
            encoding="utf-8",
        )

        is_valid, errors = verify_dataset_c_preconditions(
            data_root=data_root,
            manifest_path=manifest_path,
        )
        assert not is_valid
        assert any("must be 'ADMITTED'" in err for err in errors)

    def test_verify_preconditions_detects_signer_d_violation(self, tmp_path: Path) -> None:
        """Split metadata containing Signer D must fail precondition verification."""
        data_root = tmp_path / "data_c"
        data_root.mkdir()
        manifest_path = data_root / "dataset_c_manifest.json"
        manifest_path.write_text(
            '{"dataset_id": "dataset_c_v1", "qc_state": "ADMITTED"}',
            encoding="utf-8",
        )

        split_path = data_root / "splits.json"
        split_path.write_text(
            '{"train_signers": ["Signer01", "D"]}',
            encoding="utf-8",
        )

        is_valid, errors = verify_dataset_c_preconditions(
            data_root=data_root,
            manifest_path=manifest_path,
            split_path=split_path,
        )
        assert not is_valid
        assert any("Signer D sequestration violation" in err for err in errors)

    def test_build_model_candidate_instantiates_approved_families(self) -> None:
        """Harness model factory must instantiate MLP, TCN, and GRU candidates."""
        mlp = build_model_candidate("mlp", window_size=12, feature_dim=111)
        tcn = build_model_candidate("tcn", window_size=12, feature_dim=111)
        gru = build_model_candidate("gru", window_size=12, feature_dim=111)

        assert mlp.__class__.__name__ == "TemporalMLP"
        assert tcn.__class__.__name__ == "CausalTCN"
        assert gru.__class__.__name__ == "CausalGRU"

    def test_build_model_candidate_rejects_unapproved_families(self) -> None:
        """Harness must reject unauthorized model families (e.g. transformers)."""
        with pytest.raises(ValueError, match="Unsupported model candidate: 'transformer'"):
            build_model_candidate("transformer")

    def test_cli_execution_fails_closed_with_exit_code_2(self, tmp_path: Path) -> None:
        """Invoking script directly without Dataset C must exit with code 2
        and fail-closed message.
        """
        runner_script = Path("backend/scripts/run_m8_continuous_benchmark.py").resolve()

        result = subprocess.run(
            [
                sys.executable,
                str(runner_script),
                "--model",
                "tcn",
                "-w",
                "12",
                "--seed",
                "42",
                "--data-root",
                str(tmp_path / "non_existent_data"),
                "--manifest-path",
                str(tmp_path / "non_existent_manifest.json"),
            ],
            capture_output=True,
            text=True,
        )

        assert result.returncode == 2
        assert "STAGE 4 M8 BENCHMARK PRECONDITION FAILURE: DATASET C UNAVAILABLE" in result.stderr
        assert "Zero temporal models trained." in result.stderr
        assert "Zero benchmark runs executed." in result.stderr
        assert "Fallback to Stage 3 or synthetic data is strictly prohibited." in result.stderr

    def test_cli_manifest_only_mode_succeeds(self, tmp_path: Path) -> None:
        """Invoking script with --manifest-only must write manifest and exit 0
        without running benchmark.
        """
        runner_script = Path("backend/scripts/run_m8_continuous_benchmark.py").resolve()
        out_dir = tmp_path / "manifest_test_out"

        result = subprocess.run(
            [
                sys.executable,
                str(runner_script),
                "--model",
                "mlp",
                "-w",
                "16",
                "--seed",
                "1337",
                "--manifest-only",
                "--output-dir",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0
        assert "[M8 MANIFEST] Emitted experiment manifest to:" in result.stdout
        generated_manifests = list(out_dir.glob("*.json"))
        assert len(generated_manifests) == 1
