#!/usr/bin/env python3
"""Stage 4 M9 Dataset C Verified Take Sequence Preparation Tool.

Mechanically converts the 5 formally verified Dataset C takes (C-S009 and C-S010)
from raw MP4 video into the canonical TemporalSequence JSON representation expected
by LocalTemporalDatasetAdapter and load_dataset_c_continuous_windows.

GOVERNANCE NOTICE:
1. Pure Mechanical Extraction: Zero label inference. Target labels are bound strictly
   from the verified prompt ledger (C-S009 SES01->D, SES04->E; C-S010 SES01->F, SES02->G, SES03->H).
2. Cryptographic Integrity: Raw video SHA-256 is validated against the prompt ledger before extraction.
3. Standard V4 Features: Landmarks are extracted using MediaPipeHandLandmarkerAdapter,
   and 111-dimensional continuous features are computed using GeometricFeatureExtractorV4.
4. Signer D Sequestration: Sealed Signer D is strictly prohibited.
"""

from __future__ import annotations

import argparse
from datetime import datetime, UTC
import hashlib
import json
from pathlib import Path
import sys

# Ensure backend/src is on sys.path
_script_dir = Path(__file__).resolve().parent
_backend_src = _script_dir.parent / "src"
if _backend_src.exists() and str(_backend_src) not in sys.path:
    sys.path.insert(0, str(_backend_src))

import cv2
import numpy as np

from asl_translator.domain.temporal.models import SignerSplitDefinition
from asl_translator.domain.temporal.validation import validate_temporal_sequence
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    GeometricFeatureExtractorV4,
)
from asl_translator.infrastructure.temporal.local_dataset_adapter import (
    sequence_from_dict,
)
from asl_translator.infrastructure.vision.mediapipe_hand_landmarker import (
    MediaPipeHandLandmarkerAdapter,
    MediaPipeHandLandmarkerConfig,
)

DEFAULT_MODEL_PATH = _script_dir.parent / "models" / "hand_landmarker.task"
DEFAULT_LEDGER_PATH = Path("data/dataset_c/ledger/dataset_c_prompt_ledger.json")
DEFAULT_MANIFEST_PATH = Path("data/dataset_c/manifests/dataset_c_manifest.json")
DEFAULT_ROOT_MANIFEST_PATH = Path("data/dataset_c/dataset_c_manifest.json")
DEFAULT_RAW_DIR = Path("data/dataset_c/raw")
DEFAULT_ANNOTATIONS_DIR = Path("data/dataset_c/annotations")

VERIFIED_COHORT: tuple[tuple[str, str, str, str, str], ...] = (
    ("C-S009", "SES01", "TK007", "D", "C-S009-SES01-CLIP007"),
    ("C-S009", "SES04", "TK001", "E", "C-S009-SES04-CLIP001"),
    ("C-S010", "SES01", "TK001", "F", "C-S010-SES01-CLIP001"),
    ("C-S010", "SES02", "TK001", "G", "C-S010-SES02-CLIP001"),
    ("C-S010", "SES03", "TK001", "H", "C-S010-SES03-CLIP001"),
)


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def process_clip(
    signer_id: str,
    session_id: str,
    take_id: str,
    target_class: str,
    clip_id: str,
    raw_dir: Path,
    annotations_dir: Path,
    landmarker: MediaPipeHandLandmarkerAdapter,
    fe_v4: GeometricFeatureExtractorV4,
    ledger_entries: dict[str, dict],
) -> dict:
    """Process a single verified take from MP4 into canonical sequence JSON."""
    pid = f"PRM-{signer_id}-{session_id}-{take_id}-{target_class}"
    ledger_rec = ledger_entries.get(pid)
    if not ledger_rec:
        raise KeyError(f"Prompt {pid} not found in prompt ledger!")
    if ledger_rec.get("verification_state") != "TARGET_VERIFIED":
        raise ValueError(f"Prompt {pid} is not TARGET_VERIFIED (state={ledger_rec.get('verification_state')})")

    video_path = raw_dir / signer_id / session_id / f"{clip_id}.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Raw video not found: {video_path}")

    # Validate byte-level SHA-256 against prompt ledger
    disk_sha = compute_sha256(video_path)
    expected_sha = ledger_rec.get("raw_video_sha256")
    if disk_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {clip_id}: disk={disk_sha} vs ledger={expected_sha}"
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video container: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval_ns = int(round(1_000_000_000 / fps))

    frames_data: list[dict] = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        timestamp_ns = frame_idx * frame_interval_ns
        delta_ms = 1000.0 / fps if frame_idx > 0 else 0.0

        ret_enc, buf = cv2.imencode(".jpg", frame)
        if not ret_enc:
            frame_idx += 1
            continue

        res = landmarker.extract(buf.tobytes())
        is_detected = bool(res and len(res.hands) > 0)

        if is_detected:
            hand = res.hands[0]
            conf = float(hand.handedness_confidence)
            handedness_str = hand.handedness.name.capitalize()
            landmarks_list = [{"x": float(lm.x), "y": float(lm.y), "z": float(lm.z)} for lm in hand.landmarks]
            hand_dict = {
                "handedness": handedness_str,
                "landmarks": landmarks_list,
            }
            fv = fe_v4.extract_features_array(hand)
            fv_list = [float(x) for x in fv]
            state = "VALID"
        else:
            conf = 0.0
            handedness_str = "Unknown"
            hand_dict = None
            fv_list = None
            state = "NO_HAND_DETECTED"

        frame_dict = {
            "frame_index": frame_idx,
            "timestamp_ns": timestamp_ns,
            "delta_time_ms": delta_ms,
            "is_hand_detected": is_detected,
            "landmark_confidence": conf,
            "handedness": handedness_str,
            "hand": hand_dict,
            "feature_vector": fv_list,
            "feature_schema_version": "4.0.0" if is_detected else None,
            "frame_state": state,
        }
        frames_data.append(frame_dict)
        frame_idx += 1

    cap.release()

    if not frames_data:
        raise RuntimeError(f"Zero frames extracted from {video_path}")

    total_frames = len(frames_data)
    start_ts_ns = frames_data[0]["timestamp_ns"]
    end_ts_ns = frames_data[-1]["timestamp_ns"]

    sequence_dict = {
        "metadata": {
            "signer_id": signer_id,
            "session_id": session_id,
            "sequence_id": clip_id,
            "total_frames": total_frames,
            "fps": float(fps),
            "start_timestamp_ns": start_ts_ns,
            "end_timestamp_ns": end_ts_ns,
            "extra_metadata": [
                ["take_id", take_id],
                ["target_class", target_class],
                ["raw_sha256", disk_sha],
            ],
        },
        "segments": [
            {
                "segment_type": "STEADY_STATE",
                "label": target_class,
                "start_frame": 0,
                "end_frame": total_frames - 1,
                "start_timestamp_ns": start_ts_ns,
                "end_timestamp_ns": end_ts_ns,
                "confidence": 1.0,
                "source": "PROMPT_LEDGER",
            }
        ],
        "frames": frames_data,
    }

    # Validate with domain validator
    seq = sequence_from_dict(sequence_dict)
    validate_temporal_sequence(seq)

    # Save to disk
    out_dir = annotations_dir / signer_id / session_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{clip_id}.json"
    out_path.write_text(json.dumps(sequence_dict, indent=2), encoding="utf-8")

    active_frames = sum(1 for f in frames_data if f["is_hand_detected"])
    print(
        f"  [{clip_id}] Processed {total_frames} frames ({active_frames} active, target='{target_class}'). "
        f"Saved to: {out_path}"
    )

    return {
        "admission_status": "admitted",
        "annotation_status": "verified",
        "capture_fps": float(fps),
        "clip_id": clip_id,
        "duration_s": round(total_frames / fps, 3),
        "file_size_bytes": video_path.stat().st_size,
        "ingested_at_utc": ledger_rec.get("captured_at_utc") or datetime.now(UTC).isoformat(),
        "notes": f"Verified static calibration take target '{target_class}'",
        "qc_status": "passed",
        "raw_sha256": disk_sha,
        "repertoire_category": "static_calibration",
        "resolution": [1280, 720],
        "session_id": session_id,
        "signer_id": signer_id,
        "total_frames": total_frames,
        "video_relative_path": f"raw\\{signer_id}\\{session_id}\\{clip_id}.mp4",
    }


def update_manifest(
    manifest_path: Path,
    new_clips: list[dict],
    root_manifest_path: Path | None = None,
) -> tuple[str, dict]:
    """Update dataset manifest with ADMITTED state and the 5 active verified clips."""
    m_data = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Preserve historical clips exactly
    existing_clip_ids = {c["clip_id"] for c in m_data.get("clips", [])}
    for c in new_clips:
        if c["clip_id"] not in existing_clip_ids:
            m_data["clips"].append(c)

    # Update signers and sessions
    signers_set = set(m_data.get("signers", []))
    sessions_set = set(m_data.get("sessions", []))
    for c in new_clips:
        signers_set.add(c["signer_id"])
        sessions_set.add(f"{c['signer_id']}-{c['session_id']}")

    # Enforce Signer D sequestration invariant
    split = SignerSplitDefinition()
    for s in signers_set:
        if split.is_signer_sealed(s):
            raise RuntimeError(f"Signer D sequestration violation in manifest signers: '{s}'")

    m_data["signers"] = sorted(signers_set)
    m_data["sessions"] = sorted(sessions_set)
    m_data["total_clips"] = len(m_data["clips"])
    m_data["admission_status"] = "ADMITTED"
    m_data["qc_state"] = "ADMITTED"
    m_data["last_updated_utc"] = datetime.now(UTC).isoformat()

    out_text = json.dumps(m_data, indent=2, sort_keys=True)
    manifest_path.write_text(out_text, encoding="utf-8")
    new_sha = hashlib.sha256(out_text.encode("utf-8")).hexdigest().upper()

    if root_manifest_path is not None:
        root_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        root_manifest_path.write_text(out_text, encoding="utf-8")

    return new_sha, m_data


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract Dataset C verified takes into canonical sequence JSONs")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--annotations-dir", type=Path, default=DEFAULT_ANNOTATIONS_DIR)
    args = parser.parse_args()

    print("=" * 70)
    print("STAGE 4 M9 DATASET C SEQUENCE EXTRACTION & MANIFEST ADMISSION")
    print("=" * 70)

    # 1. Load Prompt Ledger
    ledger = json.loads(args.ledger_path.read_text(encoding="utf-8"))
    ledger_entries = {e["prompt_id"]: e for e in ledger.get("ledger_entries", [])}
    print(f"Loaded ledger: {len(ledger_entries)} entries")

    # 2. Initialize Landmarker and Feature Extractor
    print(f"Initializing MediaPipeHandLandmarkerAdapter from {args.model_path}...")
    cfg = MediaPipeHandLandmarkerConfig(model_path=args.model_path)
    landmarker = MediaPipeHandLandmarkerAdapter(cfg)
    fe_v4 = GeometricFeatureExtractorV4()
    print("Extractors initialized successfully.")

    # 3. Process each verified take
    new_clip_records: list[dict] = []
    print("\nProcessing verified takes:")
    for signer_id, session_id, take_id, target_class, clip_id in VERIFIED_COHORT:
        rec = process_clip(
            signer_id=signer_id,
            session_id=session_id,
            take_id=take_id,
            target_class=target_class,
            clip_id=clip_id,
            raw_dir=args.raw_dir,
            annotations_dir=args.annotations_dir,
            landmarker=landmarker,
            fe_v4=fe_v4,
            ledger_entries=ledger_entries,
        )
        new_clip_records.append(rec)

    # 4. Update manifest to ADMITTED and register clips
    print("\nUpdating manifest to ADMITTED status with registered verified clips...")
    new_sha, m_data = update_manifest(
        manifest_path=args.manifest_path,
        new_clips=new_clip_records,
        root_manifest_path=DEFAULT_ROOT_MANIFEST_PATH,
    )
    print(f"Manifest admission complete. New Manifest SHA-256: {new_sha}")
    print(f"Total clips in manifest: {m_data['total_clips']}")
    print(f"Signers: {m_data['signers']}")

    print("\n" + "=" * 70)
    print("DATASET C SEQUENCE PREPARATION COMPLETE")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
