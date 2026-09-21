#!/usr/bin/env python3
"""Stage 4 M8 Continuous Dataset C Physical Ingest and Intake Tool.

Provides controlled intake, raw file verification, cryptographic hashing,
signer governance validation, and manifest tracking for genuine continuous-signing
Dataset C recordings conforming to the approved Stage 4 M7 protocol.

GOVERNANCE MANDATE:
1. Strict Signer D Sequestration: Stage 3 sealed-test participant Signer D is strictly
   barred from collection or intake. Any attempt immediately raises a fatal error.
2. Anonymity: All signers must use anonymized tokens (e.g., C-S001, C-S002).
3. Raw Immutability: Raw video files are copied without re-encoding and hashed (SHA-256).
4. No Automatic Admission: Ingested recordings remain in 'candidate' status pending formal
   Senior Lead admission review.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, UTC
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

# Ensure backend/src is in sys.path
_script_dir = Path(__file__).resolve().parent
_backend_src = _script_dir.parent / "src"
if _backend_src.exists() and str(_backend_src) not in sys.path:
    sys.path.insert(0, str(_backend_src))

import cv2  # noqa: E402

from asl_translator.domain.temporal.errors import SignerSequestrationError  # noqa: E402
from asl_translator.infrastructure.vision.mediapipe_hand_landmarker import (  # noqa: E402
    MediaPipeHandLandmarkerAdapter,
    MediaPipeHandLandmarkerConfig,
)

SIGNER_ID_PATTERN = re.compile(r"^C-S\d{3}$")
SESSION_ID_PATTERN = re.compile(r"^SES\d{2}$")
CLIP_ID_PATTERN = re.compile(r"^C-S\d{3}-SES\d{2}-CLIP\d{3}$")

DEFAULT_DATASET_ROOT = Path("data/dataset_c")
DEFAULT_LANDMARKER_MODEL_PATH = _script_dir.parent / "models" / "hand_landmarker.task"

APPROVED_CATEGORIES: tuple[str, ...] = (
    "continuous_words",
    "repeated_signs",
    "variable_speed",
    "resting_postures",
    "ingress_egress",
    "controlled_occlusions",
    "confusable_sequences",
    "coarticulation",
    "unspecified",
)


def validate_signer_id(signer_id: str) -> str:
    """Validate signer identifier for anonymity and strict Signer D exclusion."""
    cleaned = signer_id.strip()

    # Domain-level Signer D sequestration invariant check
    upper = cleaned.upper()
    if "D" in upper:
        raise SignerSequestrationError(
            f"Signer identifier '{cleaned}' violates the deterministic domain-level "
            f"Signer D sequestration invariant. Stage 3 sealed Signer D is strictly "
            f"barred from Dataset C collection."
        )

    if not SIGNER_ID_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid signer ID: '{cleaned}'. Must match format 'C-Sxxx' (e.g., 'C-S001')."
        )
    return cleaned


def validate_session_id(session_id: str) -> str:
    """Validate session identifier format."""
    cleaned = session_id.strip().upper()
    if not SESSION_ID_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid session ID: '{cleaned}'. Must match format 'SESxx' (e.g., 'SES01')."
        )
    return cleaned


def generate_clip_id(signer_id: str, session_id: str, clip_number: int) -> str:
    """Construct deterministic clip identifier preserving hierarchy."""
    return f"{signer_id}-{session_id}-CLIP{clip_number:03d}"


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 cryptographic hash of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_video_file(file_path: Path) -> dict[str, Any]:
    """Inspect raw video file integrity, stream decodability, and capture properties."""
    if not file_path.exists():
        raise FileNotFoundError(f"Video file not found: {file_path}")

    file_size = file_path.stat().st_size
    if file_size == 0:
        raise ValueError(f"Video file is empty (0 bytes): {file_path}")

    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video container with OpenCV: {file_path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Attempt to read the first frame to confirm stream decodability
        ret, frame = cap.read()
        if not ret or frame is None:
            raise ValueError(f"Failed to decode initial frame from video: {file_path}")

        duration_s = total_frames / fps if fps > 0 else 0.0

        return {
            "file_size_bytes": file_size,
            "width": width,
            "height": height,
            "fps": fps,
            "total_frames": total_frames,
            "duration_s": round(duration_s, 3),
            "decodable": True,
            "fps_target_compliant": fps >= 30.0,
            "resolution_target_compliant": (width >= 1280 and height >= 720),
        }
    finally:
        cap.release()


def load_or_create_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load existing manifest or initialize a new candidate manifest structure."""
    if manifest_path.exists():
        try:
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as err:
            raise ValueError(
                f"Failed to parse existing manifest at {manifest_path}: {err}"
            ) from err

    return {
        "dataset_id": "dataset_c",
        "dataset_version": "1.0.0-candidate",
        "protocol_version": "1.1.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "last_updated_utc": datetime.now(UTC).isoformat(),
        "collection_status": "COLLECTION IN PROGRESS",
        "qc_state": "PENDING_AUDIT",
        "admission_status": "PENDING_ADMISSION",
        "nominal_fps": 30.0,
        "target_resolution": [1280, 720],
        "total_clips": 0,
        "signers": [],
        "sessions": [],
        "clips": [],
    }


def save_manifest(manifest_data: dict[str, Any], manifest_path: Path) -> None:
    """Save manifest to disk with deterministic key ordering and indent."""
    manifest_data["last_updated_utc"] = datetime.now(UTC).isoformat()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest_data, indent=2, sort_keys=True), encoding="utf-8")


def ingest_raw_clip(
    source_path: Path,
    signer_id: str,
    session_id: str,
    category: str = "continuous_words",
    notes: str = "",
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Ingest a single raw video recording into Dataset C intake structure."""
    valid_signer = validate_signer_id(signer_id)
    valid_session = validate_session_id(session_id)

    if category not in APPROVED_CATEGORIES:
        raise ValueError(f"Invalid category '{category}'. Must be one of {APPROVED_CATEGORIES}")

    # 1. Inspect source video integrity
    video_meta = inspect_video_file(source_path)

    # 2. Setup destination paths
    raw_dir = dataset_root / "raw" / valid_signer / valid_session
    raw_dir.mkdir(parents=True, exist_ok=True)

    if manifest_path is None:
        manifest_path = dataset_root / "manifests" / "dataset_c_manifest.json"

    manifest_data = load_or_create_manifest(manifest_path)

    # 2. Duplicate content guard: verify raw SHA-256 is unique within manifest namespace
    source_sha256 = compute_sha256(source_path)
    duplicate_clip = next(
        (c for c in manifest_data["clips"] if c.get("raw_sha256") == source_sha256),
        None,
    )
    if duplicate_clip is not None:
        raise ValueError(
            f"Duplicate content detected: Raw video SHA-256 '{source_sha256}' matches "
            f"existing clip '{duplicate_clip['clip_id']}'. Ingestion rejected under "
            f"M7 duplicate prevention invariant."
        )

    # Determine next clip number for this signer and session
    existing_clips = [
        c
        for c in manifest_data["clips"]
        if c.get("signer_id") == valid_signer and c.get("session_id") == valid_session
    ]
    clip_number = len(existing_clips) + 1
    clip_id = generate_clip_id(valid_signer, valid_session, clip_number)

    dest_filename = f"{clip_id}.mp4"
    dest_path = raw_dir / dest_filename

    # 3. Copy file to immutable raw storage
    if dest_path.exists():
        raise FileExistsError(f"Target raw file already exists: {dest_path}")

    dest_path.write_bytes(source_path.read_bytes())

    # 4. Compute real SHA-256 on ingested file
    raw_sha256 = compute_sha256(dest_path)

    # 5. Build clip record
    clip_record = {
        "clip_id": clip_id,
        "signer_id": valid_signer,
        "session_id": valid_session,
        "video_relative_path": str(dest_path.relative_to(dataset_root)),
        "raw_sha256": raw_sha256,
        "resolution": [video_meta["width"], video_meta["height"]],
        "capture_fps": video_meta["fps"],
        "total_frames": video_meta["total_frames"],
        "duration_s": video_meta["duration_s"],
        "file_size_bytes": video_meta["file_size_bytes"],
        "repertoire_category": category,
        "notes": notes,
        "annotation_status": "pending",
        "qc_status": "candidate",
        "admission_status": "pending",
        "ingested_at_utc": datetime.now(UTC).isoformat(),
    }

    # 6. Update manifest
    manifest_data["clips"].append(clip_record)
    manifest_data["total_clips"] = len(manifest_data["clips"])

    if valid_signer not in manifest_data["signers"]:
        manifest_data["signers"].append(valid_signer)
        manifest_data["signers"].sort()

    session_entry = f"{valid_signer}-{valid_session}"
    if session_entry not in manifest_data["sessions"]:
        manifest_data["sessions"].append(session_entry)
        manifest_data["sessions"].sort()

    save_manifest(manifest_data, manifest_path)

    return clip_record


def record_camera_clip(
    camera_id: int,
    output_path: Path,
    duration_s: float = 5.0,
    target_fps: float = 30.0,
    target_width: int = 1280,
    target_height: int = 720,
) -> Path:
    """Record physical video directly from connected webcam device."""
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera device {camera_id}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height)
    cap.set(cv2.CAP_PROP_FPS, target_fps)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, actual_fps, (actual_w, actual_h))

    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}")

    start_time = time.time()
    frames_recorded = 0

    try:
        while time.time() - start_time < duration_s:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            out.write(frame)
            frames_recorded += 1
    finally:
        cap.release()
        out.release()

    if frames_recorded == 0 or not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Recording failed: 0 frames recorded to {output_path}")

    return output_path


@dataclass(frozen=True)
class FramingPreflightResult:
    """Outcome of interactive/automated camera framing and hand-detection preflight."""

    camera_opened: bool
    actual_width: int
    actual_height: int
    actual_fps: float
    frames_sampled: int
    hands_detected_count: int
    hand_detected: bool
    mean_confidence: float
    operator_confirmed: bool
    ready: bool
    status_message: str


def probe_camera_device(
    camera_id: int,
    target_width: int = 1280,
    target_height: int = 720,
    target_fps: float = 30.0,
) -> tuple[bool, int, int, float, cv2.VideoCapture | None]:
    """Attempt to open camera device, configure resolution, and verify frame acquisition."""
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        return False, 0, 0, 0.0, None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height)
    cap.set(cv2.CAP_PROP_FPS, target_fps)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = float(cap.get(cv2.CAP_PROP_FPS)) or target_fps

    ret, frame = cap.read()
    if not ret or frame is None:
        cap.release()
        return False, actual_w, actual_h, actual_fps, None

    return True, actual_w, actual_h, actual_fps, cap


def sample_framing_detector(
    cap: Any,
    num_samples: int = 5,
    landmarker_adapter: Any = None,
) -> tuple[int, int, float]:
    """Sample live frames and evaluate hand presence using landmarker adapter."""
    if landmarker_adapter is None:
        if DEFAULT_LANDMARKER_MODEL_PATH.exists():
            cfg = MediaPipeHandLandmarkerConfig(model_path=DEFAULT_LANDMARKER_MODEL_PATH)
            landmarker_adapter = MediaPipeHandLandmarkerAdapter(cfg)
        else:
            return 0, 0, 0.0

    frames_sampled = 0
    hands_detected_count = 0
    confidences: list[float] = []

    for _ in range(num_samples):
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frames_sampled += 1
        ret_enc, buf = cv2.imencode(".jpg", frame)
        if not ret_enc:
            continue
        try:
            res = landmarker_adapter.extract(buf.tobytes())
            if len(res.hands) > 0:
                hands_detected_count += 1
                for hand in res.hands:
                    confidences.append(hand.handedness_confidence)
        except Exception:
            continue

    mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return frames_sampled, hands_detected_count, mean_conf


def run_framing_preflight(
    camera_id: int = 0,
    target_width: int = 1280,
    target_height: int = 720,
    target_fps: float = 30.0,
    num_samples: int = 5,
    landmarker_adapter: Any = None,
    confirmation_callback: Callable[[], bool] | None = None,
    interactive: bool = True,
    cap_override: Any = None,
) -> FramingPreflightResult:
    """Run camera framing and hand-detection preflight verification.

    Gated checks:
    1. Camera hardware opens and delivers valid frames.
    2. Measures actual resolution and FPS against target/minimum thresholds.
    3. Evaluates hand detection over sampled frames to verify hand visibility.
    4. Requires explicit operator confirmation before recording can be unlocked.
    """
    owned_cap = False
    if cap_override is not None:
        cap = cap_override
        opened = cap.isOpened()
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS)) or target_fps
    else:
        opened, actual_w, actual_h, actual_fps, cap = probe_camera_device(
            camera_id=camera_id,
            target_width=target_width,
            target_height=target_height,
            target_fps=target_fps,
        )
        owned_cap = True

    if not opened or cap is None:
        return FramingPreflightResult(
            camera_opened=False,
            actual_width=actual_w,
            actual_height=actual_h,
            actual_fps=actual_fps,
            frames_sampled=0,
            hands_detected_count=0,
            hand_detected=False,
            mean_confidence=0.0,
            operator_confirmed=False,
            ready=False,
            status_message=(
                f"Preflight FAIL: Cannot open camera device {camera_id} "
                "or frame acquisition failed."
            ),
        )

    try:
        frames_sampled, hands_count, mean_conf = sample_framing_detector(
            cap=cap,
            num_samples=num_samples,
            landmarker_adapter=landmarker_adapter,
        )
    finally:
        if owned_cap:
            cap.release()

    hand_detected = hands_count > 0
    res_compliant = actual_w >= 1280 and actual_h >= 720
    fps_compliant = actual_fps >= 30.0

    res_str = "COMPLIANT (>=720p)" if res_compliant else "NON-COMPLIANT (<720p)"
    fps_str = "COMPLIANT (>=30.0)" if fps_compliant else "NON-COMPLIANT (<30.0)"
    det_str = "DETECTED" if hand_detected else "NOT DETECTED"
    framing_str = "READY" if hand_detected else "ADJUST POSITION - Hand not in view"

    print("\n==================================================")
    print("STAGE 4 M8 CAPTURE FRAMING PREFLIGHT")
    print("==================================================")
    print(f"CAMERA:         Device {camera_id}")
    print(f"RESOLUTION:     {actual_w}x{actual_h} ({res_str})")
    print(f"FPS:            {actual_fps:.1f} ({fps_str})")
    print(
        f"HAND DETECTION: {det_str} ({hands_count}/{frames_sampled} frames, conf: {mean_conf:.2f})"
    )
    print(f"FRAMING:        {framing_str}")
    print("==================================================")

    if not hand_detected:
        print("[PREFLIGHT WARNING] Diagnostic check: No hands detected in capture region.")
        print("Framing status: ADJUST POSITION - Ensure hand(s) are raised into view.\n")
        operator_confirmed = False
        ready = False
        status_msg = (
            "Preflight BLOCKED: No hand detected in active capture frustum. "
            "Adjust framing and position."
        )
    else:
        print("[PREFLIGHT READY] Hand detected in capture frustum.")
        if confirmation_callback is not None:
            operator_confirmed = confirmation_callback()
        elif interactive:
            try:
                ans = input("Confirm framing and proceed to record? [y/N]: ").strip().lower()
                operator_confirmed = ans in ("y", "yes")
            except (EOFError, KeyboardInterrupt):
                operator_confirmed = False
        else:
            operator_confirmed = False

        if operator_confirmed:
            ready = True
            status_msg = "Preflight SUCCESS: Framing verified and confirmed by operator."
            print("ACTION:         CONFIRMED\n")
        else:
            ready = False
            status_msg = "Preflight CANCELLED: Operator declined or cancelled framing confirmation."
            print("ACTION:         CANCELLED\n")

    return FramingPreflightResult(
        camera_opened=True,
        actual_width=actual_w,
        actual_height=actual_h,
        actual_fps=actual_fps,
        frames_sampled=frames_sampled,
        hands_detected_count=hands_count,
        hand_detected=hand_detected,
        mean_confidence=mean_conf,
        operator_confirmed=operator_confirmed,
        ready=ready,
        status_message=status_msg,
    )


def print_intake_status(dataset_root: Path = DEFAULT_DATASET_ROOT) -> None:
    """Print current Dataset C physical collection and intake summary."""
    manifest_path = dataset_root / "manifests" / "dataset_c_manifest.json"
    if not manifest_path.exists():
        print("\n==================================================")
        print("STAGE 4 M8 DATASET C INTAKE STATUS: NOT YET COLLECTED")
        print("==================================================")
        print(f"Dataset root: '{dataset_root}'")
        print(f"Manifest path: '{manifest_path}' (does not exist)")
        print("Raw clips ingested: 0")
        print("Signers: 0")
        print("Sessions: 0")
        print("Admission status: PENDING_ADMISSION")
        print("==================================================\n")
        return

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        print("\n==================================================")
        print("STAGE 4 M8 DATASET C INTAKE STATUS: COLLECTION IN PROGRESS")
        print("==================================================")
        print(f"Dataset root:      '{dataset_root}'")
        print(f"Dataset ID:        {data.get('dataset_id')}")
        print(f"Version:           {data.get('dataset_version')}")
        print(f"Collection status: {data.get('collection_status')}")
        print(f"Admission state:   {data.get('admission_status')}")
        print(f"Total clips:       {data.get('total_clips', 0)}")
        print(f"Signers:           {data.get('signers', [])}")
        print(f"Sessions:          {data.get('sessions', [])}")
        print("==================================================\n")
    except Exception as err:
        print(f"Error reading manifest: {err}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Stage 4 M8 Dataset C Physical Collection and Intake Tool",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print current Dataset C intake and collection status",
    )
    parser.add_argument(
        "--ingest-file",
        type=Path,
        help="Path to pre-recorded raw video file to ingest into Dataset C",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Capture clip directly from connected webcam device",
    )
    parser.add_argument(
        "--camera-id",
        type=int,
        default=0,
        help="Webcam camera index for direct recording",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=5.0,
        help="Duration in seconds for direct camera recording",
    )
    parser.add_argument(
        "--signer",
        type=str,
        help="Anonymized signer identifier conforming to C-Sxxx (e.g., C-S001)",
    )
    parser.add_argument(
        "--session",
        type=str,
        help="Session identifier conforming to SESxx (e.g., SES01)",
    )
    parser.add_argument(
        "--category",
        type=str,
        default="continuous_words",
        choices=APPROVED_CATEGORIES,
        help="Repertoire category conforming to Stage 4 M7 protocol",
    )
    parser.add_argument(
        "--notes",
        type=str,
        default="",
        help="Optional capture or signing notes for this clip",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Root path for Dataset C intake directory",
    )
    parser.add_argument(
        "--verify-framing",
        action="store_true",
        help="Run non-recording camera framing and hand-detection preflight check",
    )
    parser.add_argument(
        "--confirm-framing",
        action="store_true",
        help="Explicitly confirm framing during preflight (for automated/scripted execution)",
    )
    parser.add_argument(
        "--cancel-framing",
        action="store_true",
        help="Explicitly cancel framing during preflight (for automated/scripted execution)",
    )
    return parser.parse_args()


def _resolve_confirmation_callback(
    confirm_flag: bool, cancel_flag: bool
) -> Callable[[], bool] | None:
    """Resolve optional CLI confirmation flags to a boolean callback."""
    if confirm_flag:

        def _confirm() -> bool:
            return True

        return _confirm
    if cancel_flag:

        def _cancel() -> bool:
            return False

        return _cancel
    return None


def main() -> int:
    """Main execution entry point."""
    args = parse_args()

    if args.status:
        print_intake_status(args.data_root)
        return 0

    if args.verify_framing:
        conf_cb = _resolve_confirmation_callback(args.confirm_framing, args.cancel_framing)
        preflight = run_framing_preflight(
            camera_id=args.camera_id,
            confirmation_callback=conf_cb,
            interactive=not (args.confirm_framing or args.cancel_framing),
        )
        print(f"\nPreflight diagnostic result: {preflight.status_message}\n")
        return 0 if preflight.ready or (preflight.camera_opened and not args.confirm_framing) else 1

    if not args.signer or not args.session:
        print("Error: Both --signer and --session are required for intake.", file=sys.stderr)
        return 1

    try:
        # Governance check on signer ID
        validate_signer_id(args.signer)
        validate_session_id(args.session)
    except Exception as err:
        print(f"\nGOVERNANCE REJECTION: {err}\n", file=sys.stderr)
        return 1

    if args.record:
        # Mandatory pre-capture framing verification gate
        conf_cb = _resolve_confirmation_callback(args.confirm_framing, args.cancel_framing)

        preflight = run_framing_preflight(
            camera_id=args.camera_id,
            confirmation_callback=conf_cb,
            interactive=not (args.confirm_framing or args.cancel_framing),
        )
        if not preflight.ready:
            print(f"\n[INTAKE PREFLIGHT BLOCKED] {preflight.status_message}\n", file=sys.stderr)
            print("Recording aborted under Stage 4 M8 preflight safety gate.", file=sys.stderr)
            return 1

        temp_dir = args.data_root / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_file = temp_dir / f"rec_{int(time.time())}.mp4"
        print(f"[INTAKE] Recording {args.duration}s from Camera {args.camera_id}...")
        try:
            record_camera_clip(
                camera_id=args.camera_id,
                output_path=temp_file,
                duration_s=args.duration,
            )
            print("[INTAKE] Recording complete. Ingesting into Dataset C...")
            record = ingest_raw_clip(
                source_path=temp_file,
                signer_id=args.signer,
                session_id=args.session,
                category=args.category,
                notes=args.notes,
                dataset_root=args.data_root,
            )
            temp_file.unlink(missing_ok=True)
            print(f"[INTAKE] Ingested clip '{record['clip_id']}' (SHA-256: {record['raw_sha256']})")
            return 0
        except Exception as err:
            print(f"[INTAKE ERROR] Failed to record/ingest clip: {err}", file=sys.stderr)
            quarantine_dir = args.data_root / "qc" / "quarantine"
            quarantine_dir.mkdir(parents=True, exist_ok=True)
            quarantine_file = quarantine_dir / f"rejected_{temp_file.name}"
            if temp_file.exists():
                try:
                    temp_file.rename(quarantine_file)
                    print(
                        f"[INTAKE QC] Preserved rejected recording to: {quarantine_file}",
                        file=sys.stderr,
                    )
                except Exception:
                    temp_file.unlink(missing_ok=True)
            return 1

    if args.ingest_file:
        try:
            record = ingest_raw_clip(
                source_path=args.ingest_file,
                signer_id=args.signer,
                session_id=args.session,
                category=args.category,
                notes=args.notes,
                dataset_root=args.data_root,
            )
            print(f"[INTAKE] Successfully ingested clip '{record['clip_id']}'")
            print(f"  - SHA-256: {record['raw_sha256']}")
            print(f"  - Resolution: {record['resolution'][0]}x{record['resolution'][1]}")
            print(f"  - FPS: {record['capture_fps']}")
            print(f"  - Duration: {record['duration_s']}s ({record['total_frames']} frames)")
            return 0
        except Exception as err:
            print(f"[INTAKE ERROR] Ingestion failed: {err}", file=sys.stderr)
            return 1

    print("Error: Specify either --ingest-file <path>, --record, or --status.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
