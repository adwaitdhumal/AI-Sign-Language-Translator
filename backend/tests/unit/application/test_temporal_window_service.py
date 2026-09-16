"""Unit tests for TemporalWindowingService.

Tests service-level windowing, multi-sequence isolation, and strict Signer D sequestration.
"""

import pytest

from asl_translator.application.services.temporal_window import TemporalWindowingService
from asl_translator.domain.temporal.errors import SignerSequestrationError
from asl_translator.domain.temporal.models import (
    TemporalFrameInput,
    TemporalFrameState,
    TemporalSequence,
    TemporalSequenceMetadata,
    TemporalWindowConfig,
)
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark


def _make_dummy_hand() -> NormalizedHand:
    return NormalizedHand(
        landmarks=tuple(NormalizedLandmark(x=0.5, y=0.5, z=0.0) for _ in range(21)),
        handedness=Handedness.RIGHT,
    )


def _make_seq(signer: str, seq_id: str, num_frames: int = 15) -> TemporalSequence:
    hand = _make_dummy_hand()
    frames = tuple(
        TemporalFrameInput(
            frame_index=i,
            timestamp_ns=1_000_000_000 + i * 33_333_333,
            delta_time_ms=33.33 if i > 0 else 0.0,
            is_hand_detected=True,
            landmark_confidence=0.95,
            hand=hand,
            handedness=Handedness.RIGHT,
            feature_vector=tuple(0.01 * (j + 1) for j in range(111)),
            feature_schema_version="4.0.0",
            frame_state=TemporalFrameState.VALID,
        )
        for i in range(num_frames)
    )
    meta = TemporalSequenceMetadata(
        signer_id=signer,
        session_id="Sess01",
        sequence_id=seq_id,
        total_frames=num_frames,
        fps=30.0,
        start_timestamp_ns=frames[0].timestamp_ns,
        end_timestamp_ns=frames[-1].timestamp_ns,
    )
    return TemporalSequence(metadata=meta, frames=frames)


def test_window_sequence_success() -> None:
    """Service must successfully slice a valid sequence."""
    service = TemporalWindowingService()
    seq = _make_seq("Signer01", "seq01", num_frames=20)
    windows = service.window_sequence(seq, TemporalWindowConfig(window_size=8, stride=2))
    assert len(windows) == 7
    assert all(w.metadata.signer_id == "Signer01" for w in windows)
    assert all(w.metadata.sequence_id == "seq01" for w in windows)


def test_window_sequence_blocks_sealed_signer() -> None:
    """Attempting to window a sequence from a sealed signer must fail unconditionally."""
    service = TemporalWindowingService(sealed_signers=frozenset({"D", "SealedSigner"}))
    seq_sealed = _make_seq("D", "seq_d", num_frames=20)

    with pytest.raises(SignerSequestrationError, match="Signer 'D' is strictly sealed"):
        service.window_sequence(seq_sealed)

    seq_sealed2 = _make_seq("SealedSigner", "seq_sealed", num_frames=20)
    with pytest.raises(SignerSequestrationError, match="Signer 'SealedSigner' is strictly sealed"):
        service.window_sequence(seq_sealed2)


def test_window_dataset_multi_sequence_isolation() -> None:
    """Dataset windowing must maintain 100% isolation across different sequences and signers."""
    service = TemporalWindowingService()
    seq1 = _make_seq("Signer01", "seq01", num_frames=15)
    seq2 = _make_seq("Signer02", "seq02", num_frames=15)
    seq3 = _make_seq("Signer03", "seq03", num_frames=15)

    cfg = TemporalWindowConfig(window_size=10, stride=5)
    windows = service.window_dataset([seq1, seq2, seq3], config=cfg)

    # 15 frames with W=10, S=5 emits 2 windows per sequence (starts at 0, 5)
    assert len(windows) == 6

    # Verify windows for seq1
    w_seq1 = windows[:2]
    assert all(w.metadata.sequence_id == "seq01" for w in w_seq1)
    assert all(w.metadata.signer_id == "Signer01" for w in w_seq1)

    # Verify windows for seq2
    w_seq2 = windows[2:4]
    assert all(w.metadata.sequence_id == "seq02" for w in w_seq2)
    assert all(w.metadata.signer_id == "Signer02" for w in w_seq2)

    # Verify windows for seq3
    w_seq3 = windows[4:]
    assert all(w.metadata.sequence_id == "seq03" for w in w_seq3)
    assert all(w.metadata.signer_id == "Signer03" for w in w_seq3)

    # Confirm zero cross-sequence frames
    for w in windows:
        assert w.metadata.start_frame == w.frames[0].frame_index
        assert w.metadata.end_frame == w.frames[-1].frame_index


def test_window_dataset_blocks_sealed_signer_leakage() -> None:
    """If any sequence in a dataset belongs to a sealed signer, abort immediately."""
    service = TemporalWindowingService()
    seq_ok = _make_seq("Signer01", "seq01", num_frames=15)
    seq_sealed = _make_seq("D", "seq_sealed_D", num_frames=15)

    with pytest.raises(SignerSequestrationError, match="Signer 'D' is strictly sealed"):
        service.window_dataset([seq_ok, seq_sealed])
