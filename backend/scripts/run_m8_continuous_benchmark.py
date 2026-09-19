#!/usr/bin/env python3
"""Stage 4 M8 Continuous Temporal Model Benchmark Harness.

Controlled entry point for evaluating temporal models (TemporalMLP, CausalTCN, CausalGRU)
on continuous ASL sequences from future Dataset C across pre-registered seeds (42, 1337, 2026).

GOVERNANCE NOTICE:
This runner enforces strict fail-closed safety guards:
1. Dataset C Requirement: Benchmark execution halts immediately if genuine Dataset C data
   root or validated dataset_c_manifest.json is absent.
2. Zero Fallback: Never falls back to Stage 3, synthetic, or fixture data for benchmarking.
3. Signer D Sequestration: Ingestion or evaluation of Signer D is strictly prohibited.
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import random
import sys

# Ensure backend/src is in sys.path when script is executed directly
_script_dir = Path(__file__).resolve().parent
_backend_src = _script_dir.parent / "src"
if _backend_src.exists() and str(_backend_src) not in sys.path:
    sys.path.insert(0, str(_backend_src))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from asl_translator.domain.temporal.models import SignerSplitDefinition  # noqa: E402
from asl_translator.infrastructure.ml.temporal.causal_gru import CausalGRU  # noqa: E402
from asl_translator.infrastructure.ml.temporal.causal_tcn import CausalTCN  # noqa: E402
from asl_translator.infrastructure.ml.temporal.manifest import (  # noqa: E402
    ExperimentManifestGenerator,
)
from asl_translator.infrastructure.ml.temporal.temporal_mlp import TemporalMLP  # noqa: E402

PRE_REGISTERED_SEEDS: tuple[int, ...] = (42, 1337, 2026)
SUPPORTED_WINDOW_SIZES: tuple[int, ...] = (8, 12, 16, 24)


class DatasetCUnavailableError(RuntimeError):
    """Raised when mandatory Dataset C prerequisites are not satisfied."""


class SignerDSequestrationViolationError(RuntimeError):
    """Raised when an operation attempts to allocate or ingest sequestered Signer D."""


def set_deterministic_seed(seed: int) -> None:
    """Configure deterministic random seeds across all ML runtimes."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    with contextlib.suppress(Exception):
        torch.use_deterministic_algorithms(True, warn_only=True)


def verify_dataset_c_preconditions(
    data_root: Path,
    manifest_path: Path,
    split_path: Path | None = None,
) -> tuple[bool, list[str]]:
    """Verify physical Dataset C existence, manifest validity, and Signer D sequestration.

    Returns:
        tuple (is_valid, error_messages)
    """
    errors: list[str] = []

    # 1. Physical data root check
    if not data_root.exists():
        errors.append(
            f"Dataset C physical root directory does not exist: '{data_root}'. "
            f"Physical collection under approved M7 protocol is required before M8 execution."
        )
    elif not data_root.is_dir():
        errors.append(f"Dataset C physical root is not a directory: '{data_root}'")

    # 2. Manifest existence and validity check
    if not manifest_path.exists():
        errors.append(
            f"Dataset C manifest does not exist: '{manifest_path}'. "
            f"Validated dataset_c_manifest.json is mandatory."
        )
    elif not manifest_path.is_file():
        errors.append(f"Dataset C manifest path is not a file: '{manifest_path}'")
    else:
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not data.get("dataset_id"):
                errors.append("Dataset C manifest is missing mandatory 'dataset_id'")
            qc_state = data.get("qc_state")
            if qc_state != "ADMITTED":
                errors.append(
                    f"Dataset C quality control state is '{qc_state}'; "
                    "must be 'ADMITTED' for benchmarking."
                )
        except Exception as err:
            errors.append(f"Failed to parse Dataset C manifest: {err}")

    # 3. Signer D Sequestration validation
    split_def = SignerSplitDefinition()
    if split_path is not None and split_path.exists():
        try:
            split_data = json.loads(split_path.read_text(encoding="utf-8"))
            for split_key in ("train_signers", "val_signers", "test_signers"):
                signers = split_data.get(split_key, [])
                if any(split_def.is_signer_sealed(s) for s in signers):
                    errors.append(
                        f"Signer D sequestration violation: sealed signer found in '{split_key}'!"
                    )
        except Exception as err:
            errors.append(f"Failed to parse split metadata '{split_path}': {err}")

    return len(errors) == 0, errors


def build_model_candidate(
    model_name: str,
    window_size: int = 12,
    feature_dim: int = 111,
    num_classes: int = 24,
) -> torch.nn.Module:
    """Instantiate the requested candidate temporal model architecture."""
    if model_name.lower() == "mlp":
        return TemporalMLP(
            window_size=window_size,
            feature_dim=feature_dim,
            num_classes=num_classes,
        )
    elif model_name.lower() == "tcn":
        return CausalTCN(
            window_size=window_size,
            feature_dim=feature_dim,
            num_classes=num_classes,
        )
    elif model_name.lower() == "gru":
        return CausalGRU(
            window_size=window_size,
            feature_dim=feature_dim,
            num_classes=num_classes,
        )
    else:
        raise ValueError(
            f"Unsupported model candidate: '{model_name}'. Must be one of ['mlp', 'tcn', 'gru']."
        )


def parse_args() -> argparse.Namespace:
    """Parse benchmark CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Stage 4 M8 Continuous Temporal Model Benchmark Entry Point",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        choices=["mlp", "tcn", "gru"],
        default="tcn",
        help="Temporal model candidate family to benchmark",
    )
    parser.add_argument(
        "--window-size",
        "-w",
        type=int,
        choices=list(SUPPORTED_WINDOW_SIZES),
        default=12,
        help="Candidate temporal window length W in frames",
    )
    parser.add_argument(
        "--seed",
        type=int,
        choices=list(PRE_REGISTERED_SEEDS),
        default=42,
        help="Pre-registered random seed for reproducibility",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/dataset_c"),
        help="Root path to physical Dataset C directory",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("data/dataset_c/dataset_c_manifest.json"),
        help="Path to validated dataset_c_manifest.json",
    )
    parser.add_argument(
        "--split-metadata",
        type=Path,
        default=None,
        help="Optional path to signer split definition JSON",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/m8_benchmark"),
        help="Output directory for generated benchmark artifacts",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Generate and validate experiment manifest without executing benchmark",
    )
    return parser.parse_args()


def main() -> int:
    """Main CLI execution flow."""
    args = parse_args()

    # 1. Deterministic seed initialization
    set_deterministic_seed(args.seed)

    # 2. Build model metadata for manifest
    model = build_model_candidate(
        model_name=args.model,
        window_size=args.window_size,
        feature_dim=111,
        num_classes=24,
    )
    param_count = sum(p.numel() for p in model.parameters())

    generator = ExperimentManifestGenerator()
    manifest = generator.create_manifest(
        model_name=args.model.upper(),
        model_configuration={
            "parameter_count": param_count,
            "architecture": model.__class__.__name__,
        },
        window_size=args.window_size,
        random_seed=args.seed,
        dataset_manifest_path=args.manifest_path,
    )

    if args.manifest_only:
        manifest_path = (
            args.output_dir / f"manifest_{args.model}_w{args.window_size}_s{args.seed}.json"
        )
        manifest.save(manifest_path)
        print(f"[M8 MANIFEST] Emitted experiment manifest to: {manifest_path}")
        return 0

    # 3. Fail-closed Dataset C safety verification
    is_valid, errors = verify_dataset_c_preconditions(
        data_root=args.data_root,
        manifest_path=args.manifest_path,
        split_path=args.split_metadata,
    )

    if not is_valid:
        banner = "=" * 80
        print(f"\n{banner}", file=sys.stderr)
        print("STAGE 4 M8 BENCHMARK PRECONDITION FAILURE: DATASET C UNAVAILABLE", file=sys.stderr)
        print(f"{banner}", file=sys.stderr)
        print("Continuous benchmarking requires genuine human-recorded Dataset C.", file=sys.stderr)
        print("The following mandatory preconditions failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        print("\nFAIL-CLOSED SAFETY ENFORCEMENT:", file=sys.stderr)
        print("  - Zero temporal models trained.", file=sys.stderr)
        print("  - Zero benchmark runs executed.", file=sys.stderr)
        print("  - Fallback to Stage 3 or synthetic data is strictly prohibited.", file=sys.stderr)
        print(f"{banner}\n", file=sys.stderr)
        return 2

    # In a future phase when Dataset C is admitted, training and evaluation will execute here.
    print("[M8 BENCHMARK] Dataset C verified. Proceeding with benchmark execution...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
