"""Unit tests for Dataset C continuous window loader."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from asl_translator.domain.temporal.errors import (
    SignerSequestrationError,
    TemporalValidationError,
)
from asl_translator.domain.temporal.models import (
    SignerSplitDefinition,
    TemporalFrameInput,
    TemporalFrameState,
    TemporalSegment,
    TemporalSegmentType,
    TemporalSequence,
    TemporalSequenceMetadata,
)
from asl_translator.infrastructure.temporal.training import (
    compute_feature_scaler,
    load_dataset_c_continuous_windows,
    normalize_windows,
)


def _make_dummy_frame(idx: int, fv_val: float = 1.0) -> TemporalFrameInput:
    return TemporalFrameInput(
        frame_index=idx,
        timestamp_ns=idx * 33_333_333,
        delta_time_ms=33.33,
        is_hand_detected=True,
        landmark_confidence=0.95,
        hand=None,
        feature_vector=tuple(float(fv_val) for _ in range(111)),
        feature_schema_version="4.0.0",
        frame_state=TemporalFrameState.VALID,
    )


def _make_dummy_sequence(
    signer_id: str,
    session_id: str,
    sequence_id: str,
    n_frames: int = 24,
    fv_val: float = 1.0,
    segment_label: str | None = None,
) -> TemporalSequence:
    meta = TemporalSequenceMetadata(
        signer_id=signer_id,
        session_id=session_id,
        sequence_id=sequence_id,
        total_frames=n_frames,
        fps=30.0,
    )
    frames = tuple(_make_dummy_frame(i, fv_val) for i in range(n_frames))
    segments = ()
    if segment_label:
        segments = (
            TemporalSegment(
                segment_type=TemporalSegmentType.STEADY_STATE,
                start_frame=0,
                end_frame=n_frames - 1,
                start_timestamp_ns=0,
                end_timestamp_ns=(n_frames - 1) * 33_333_333,
                label=segment_label,
            ),
        )
    return TemporalSequence(metadata=meta, frames=frames, segments=segments)


def _write_manifest(
    path: Path,
    admission_status: str = "ADMITTED",
    qc_state: str = "ADMITTED",
    clips: list[dict] | None = None,
) -> None:
    data = {
        "dataset_id": "DATASET_C_TEST",
        "admission_status": admission_status,
        "qc_state": qc_state,
        "clips": clips or [],
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_ledger(path: Path, entries: list[dict]) -> None:
    data = {
        "schema_version": "1.0.0",
        "dataset": "Dataset C",
        "ledger_entries": entries,
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def test_loader_rejects_pending_or_unadmitted_manifest(tmp_path: Path) -> None:
    """Loader must fail closed if Dataset C manifest admission state is not ADMITTED."""
    manifest = tmp_path / "manifest.json"
    ledger = tmp_path / "ledger.json"
    _write_manifest(manifest, admission_status="PENDING_ADMISSION", qc_state="PENDING_AUDIT")
    _write_ledger(ledger, [])

    with pytest.raises(TemporalValidationError, match="Dataset C is not admitted"):
        load_dataset_c_continuous_windows(
            manifest_path=manifest,
            ledger_path=ledger,
            val_session_id="SES03",
            require_admitted=True,
        )


def test_loader_excludes_unverified_prompt_targets(tmp_path: Path) -> None:
    """TARGET_PERFORMED or UNVERIFIED clips must be excluded from supervised windows."""
    manifest = tmp_path / "manifest.json"
    ledger = tmp_path / "ledger.json"
    _write_manifest(
        manifest,
        admission_status="ADMITTED",
        qc_state="ADMITTED",
        clips=[
            {"clip_id": "clip_train", "admission_status": "admitted", "qc_status": "passed"},
            {"clip_id": "clip_verified", "admission_status": "admitted", "qc_status": "passed"},
            {"clip_id": "clip_performed", "admission_status": "admitted", "qc_status": "passed"},
        ],
    )
    _write_ledger(
        ledger,
        [
            {"clip_id": "clip_train", "target_class": "A", "verification_state": "TARGET_VERIFIED"},
            {"clip_id": "clip_verified", "target_class": "A", "verification_state": "TARGET_VERIFIED"},
            {"clip_id": "clip_performed", "target_class": "B", "verification_state": "TARGET_PERFORMED"},
        ],
    )

    seq_train = _make_dummy_sequence("C-S009", "SES02", "clip_train", n_frames=20)
    seq_verified = _make_dummy_sequence("C-S009", "SES01", "clip_verified", n_frames=20)
    seq_performed = _make_dummy_sequence("C-S009", "SES01", "clip_performed", n_frames=20)

    dataset = load_dataset_c_continuous_windows(
        manifest_path=manifest,
        ledger_path=ledger,
        val_session_id="SES01",
        sequences=[seq_train, seq_verified, seq_performed],
        require_admitted=True,
    )

    # Verified clips should be loaded in their respective partitions
    assert "clip_train" in dataset["train"]["clip_ids"]
    assert "clip_verified" in dataset["val"]["clip_ids"]
    # Performed but unverified clip must NOT be loaded in either
    assert "clip_performed" not in dataset["val"]["clip_ids"]
    assert "clip_performed" not in dataset["train"]["clip_ids"]


def test_loader_excludes_historical_unassigned_events(tmp_path: Path) -> None:
    """Historical unverified events labeled [UNASSIGNED] must be strictly excluded."""
    manifest = tmp_path / "manifest.json"
    ledger = tmp_path / "ledger.json"
    _write_manifest(
        manifest,
        admission_status="ADMITTED",
        qc_state="ADMITTED",
        clips=[
            {"clip_id": "hist_clip", "admission_status": "admitted", "qc_status": "passed"},
        ],
    )
    _write_ledger(ledger, [])

    hist_seq = _make_dummy_sequence(
        "C-S001", "SES01", "hist_clip", n_frames=20, segment_label="[UNASSIGNED]"
    )

    dataset = load_dataset_c_continuous_windows(
        manifest_path=manifest,
        ledger_path=ledger,
        val_session_id="SES01",
        sequences=[hist_seq],
        require_admitted=True,
    )

    assert len(dataset["train"]["v4"]) == 0
    assert len(dataset["val"]["v4"]) == 0
    assert len(dataset["test"]["v4"]) == 0


def test_loader_enforces_clean_disjoint_partitions_and_shapes(tmp_path: Path) -> None:
    """Windows must have shape [W, 111] and correctly separate C-S009 train/val and C-S010 test."""
    manifest = tmp_path / "manifest.json"
    ledger = tmp_path / "ledger.json"
    clips = [
        {"clip_id": "c_train1", "admission_status": "admitted", "qc_status": "passed"},
        {"clip_id": "c_val1", "admission_status": "admitted", "qc_status": "passed"},
        {"clip_id": "c_test1", "admission_status": "admitted", "qc_status": "passed"},
    ]
    entries = [
        {"clip_id": "c_train1", "target_class": "A", "verification_state": "TARGET_VERIFIED"},
        {"clip_id": "c_val1", "target_class": "B", "verification_state": "TARGET_VERIFIED"},
        {"clip_id": "c_test1", "target_class": "C", "verification_state": "TARGET_VERIFIED"},
    ]
    _write_manifest(manifest, admission_status="ADMITTED", qc_state="ADMITTED", clips=clips)
    _write_ledger(ledger, entries)

    seq_train = _make_dummy_sequence("C-S009", "SES01", "c_train1", n_frames=24, fv_val=2.0)
    seq_val = _make_dummy_sequence("C-S009", "SES03", "c_val1", n_frames=24, fv_val=3.0)
    seq_test = _make_dummy_sequence("C-S010", "SES01", "c_test1", n_frames=24, fv_val=4.0)

    W = 12
    stride = 2
    dataset = load_dataset_c_continuous_windows(
        manifest_path=manifest,
        ledger_path=ledger,
        val_session_id="SES03",
        window_size=W,
        stride=stride,
        sequences=[seq_train, seq_val, seq_test],
        require_admitted=True,
    )

    # Check shapes
    expected_wins = (24 - W) // stride + 1
    assert dataset["train"]["v4"].shape == (expected_wins, W, 111)
    assert dataset["val"]["v4"].shape == (expected_wins, W, 111)
    assert dataset["test"]["v4"].shape == (expected_wins, W, 111)

    # Disjointness
    assert set(dataset["train"]["signer_ids"]) == {"C-S009"}
    assert set(dataset["val"]["signer_ids"]) == {"C-S009"}
    assert set(dataset["test"]["signer_ids"]) == {"C-S010"}
    assert set(dataset["train"]["session_ids"]) == {"SES01"}
    assert set(dataset["val"]["session_ids"]) == {"SES03"}


def test_loader_rejects_sealed_signer_d(tmp_path: Path) -> None:
    """Signer D sequences must raise SignerSequestrationError immediately."""
    manifest = tmp_path / "manifest.json"
    ledger = tmp_path / "ledger.json"
    _write_manifest(
        manifest,
        admission_status="ADMITTED",
        qc_state="ADMITTED",
        clips=[
            {"clip_id": "clip_d", "admission_status": "admitted", "qc_status": "passed"},
        ],
    )
    _write_ledger(
        ledger,
        [
            {"clip_id": "clip_d", "target_class": "A", "verification_state": "TARGET_VERIFIED"},
        ],
    )

    seq_d = _make_dummy_sequence("D", "SES01", "clip_d", n_frames=20)
    with pytest.raises(SignerSequestrationError, match="Sealed signer 'D'"):
        load_dataset_c_continuous_windows(
            manifest_path=manifest,
            ledger_path=ledger,
            val_session_id="SES01",
            sequences=[seq_d],
            require_admitted=True,
        )


def test_training_only_scaler_fitting_zero_leakage() -> None:
    """Feature scaler must be fitted strictly on train windows with zero leakage to val or test."""
    train_wins = np.ones((10, 12, 111), dtype=np.float32) * 5.0
    val_wins = np.ones((5, 12, 111), dtype=np.float32) * 100.0
    test_wins = np.ones((5, 12, 111), dtype=np.float32) * 1000.0

    mean, scale = compute_feature_scaler(train_wins)
    np.testing.assert_allclose(mean, 5.0, atol=1e-5)
    np.testing.assert_allclose(scale, 1.0, atol=1e-5)  # zero std -> scale fallback 1.0

    norm_train = normalize_windows(train_wins, mean, scale)
    norm_val = normalize_windows(val_wins, mean, scale)
    norm_test = normalize_windows(test_wins, mean, scale)

    # Train should normalize to ~0
    np.testing.assert_allclose(norm_train, 0.0, atol=1e-5)
    # Val should normalize using train mean (100 - 5 = 95)
    np.testing.assert_allclose(norm_val, 95.0, atol=1e-5)
    # Test should normalize using train mean (1000 - 5 = 995)
    np.testing.assert_allclose(norm_test, 995.0, atol=1e-5)
