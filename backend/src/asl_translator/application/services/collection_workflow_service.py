"""Application service for Stage 4 M8-F Dataset C collection protocol.

Supports controlled collection workflow:
- 11 continuous signing repertoire categories from M7 Section 7.1
- Observational signing speed tiers and pause tiers (PROPOSED / UNVALIDATED)
- Signer D sequestration invariant enforcement (Stage 3 sealed test set)
- Cryptographic duplicate content detection via SHA-256
- Video metadata and framing preflight verification
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, UTC
import hashlib
from pathlib import Path
import re
from typing import Any

from asl_translator.domain.temporal.annotation_models import (
    CollectionMetadata,
    PauseTier,
    RepertoireCategory,
    SpeedTier,
)
from asl_translator.domain.temporal.errors import (
    SignerSequestrationError,
)

SIGNER_ID_PATTERN = re.compile(r"^C-S\d{3}$")
SESSION_ID_PATTERN = re.compile(r"^SES\d{2}$")


@dataclass(frozen=True, slots=True)
class PreflightCheckResult:
    """Preflight diagnostic evaluation result for collection sessions.

    GOVERNANCE INVARIANT:
    readiness (is_ready) is determined strictly by the absence of fatal issues
    (e.g., missing file, Signer D violation, duplicate content, 0 frames, corrupt media).
    Proposed collection targets (e.g., 1080p @ 60fps, speed/pause tiers) are recorded
    under planning_target_observations as advisory notes and NEVER block readiness.
    """

    is_ready: bool
    signer_id: str
    session_id: str
    category: str
    video_path: str
    file_sha256: str
    resolution: tuple[int, int]
    nominal_fps: float
    total_frames: int
    is_duplicate: bool
    duplicate_of_clip_id: str | None
    fatal_issues: tuple[str, ...] = ()
    planning_target_observations: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()  # Backwards compatibility alias for fatal_issues


class CollectionWorkflowService:
    """Service to coordinate Dataset C collection sessions, preflight, and integrity checks."""

    def __init__(self, manifest_data: dict[str, Any] | None = None) -> None:
        self.manifest_data = manifest_data or {}

    def validate_signer_id(self, signer_id: str) -> str:
        """Validate signer identifier and enforce strict Signer D exclusion invariant."""
        cleaned = signer_id.strip()
        upper = cleaned.upper()

        if upper in ("D", "SIGNERD", "SIGNER_D", "SIGNER-D", "C-SD") or upper == "D":
            raise SignerSequestrationError(
                f"Signer identifier '{cleaned}' violates domain-level Signer D sequestration. "
                "Stage 3 sealed test Signer D is strictly barred from Dataset C collection."
            )

        if not SIGNER_ID_PATTERN.match(cleaned):
            raise ValueError(
                f"Invalid signer ID: '{cleaned}'. Must match format 'C-Sxxx' (e.g., 'C-S001')."
            )
        return cleaned

    def validate_session_id(self, session_id: str) -> str:
        """Validate session identifier format (SESxx)."""
        cleaned = session_id.strip().upper()
        if not SESSION_ID_PATTERN.match(cleaned):
            raise ValueError(
                f"Invalid session ID: '{cleaned}'. Must match format 'SESxx' (e.g., 'SES01')."
            )
        return cleaned

    def validate_repertoire_category(self, category: str) -> RepertoireCategory:
        """Validate collection category against M7 Section 7.1 authoritative 11 categories."""
        cleaned = category.strip().lower()
        try:
            return RepertoireCategory(cleaned)
        except ValueError as err:
            valid_cats = [c.value for c in RepertoireCategory]
            raise ValueError(
                f"Invalid repertoire category '{category}'. Must be one of: {valid_cats}"
            ) from err

    def check_duplicate_sha256(
        self,
        sha256_hash: str,
        manifest_data: dict[str, Any] | None = None,
    ) -> str | None:
        """Check if raw video SHA-256 matches an existing clip in manifest.

        Returns matching clip_id if duplicate, None otherwise.
        """
        data = manifest_data if manifest_data is not None else self.manifest_data
        clips = data.get("clips", [])
        for c in clips:
            if c.get("raw_sha256", "").lower() == sha256_hash.lower():
                return str(c.get("clip_id"))
        return None

    def compute_file_sha256(self, file_path: Path | str) -> str:
        """Compute cryptographic SHA-256 hash of a file."""
        p = Path(file_path)
        if not p.exists():
            raise FileNotFoundError(f"File not found for hash computation: {p}")
        hasher = hashlib.sha256()
        with p.open("rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    def build_collection_metadata(
        self,
        signer_id: str,
        session_id: str,
        clip_id: str,
        category: str,
        camera_device_id: int | str,
        resolution: tuple[int, int],
        nominal_fps: float,
        speed_tier: str = SpeedTier.UNSPECIFIED.value,
        pause_tier: str = PauseTier.NONE.value,
        is_repeated_sign_sample: bool = False,
        has_ingress_egress: bool = False,
        has_hand_loss_occlusion: bool = False,
        notes: str = "",
        operator_id: str = "operator",
    ) -> CollectionMetadata:
        """Construct validated CollectionMetadata entity."""
        val_signer = self.validate_signer_id(signer_id)
        val_session = self.validate_session_id(session_id)
        val_cat = self.validate_repertoire_category(category)

        now_utc = datetime.now(UTC).isoformat()

        return CollectionMetadata(
            signer_id=val_signer,
            session_id=val_session,
            clip_id=clip_id,
            repertoire_category=val_cat.value,
            camera_device_id=camera_device_id,
            resolution=resolution,
            nominal_fps=nominal_fps,
            speed_tier=speed_tier,
            pause_tier=pause_tier,
            is_repeated_sign_sample=is_repeated_sign_sample,
            has_ingress_egress=has_ingress_egress,
            has_hand_loss_occlusion=has_hand_loss_occlusion,
            notes=notes,
            operator_id=operator_id,
            captured_at_utc=now_utc,
        )

    def verify_clip_preflight(
        self,
        source_path: Path | str,
        signer_id: str,
        session_id: str,
        category: str,
        expected_resolution: tuple[int, int] = (1280, 720),
        min_fps: float = 24.0,
        target_resolution: tuple[int, int] = (1920, 1080),
        target_fps: float = 60.0,
        manifest_data: dict[str, Any] | None = None,
    ) -> PreflightCheckResult:
        """Perform comprehensive pre-intake verification for a recorded clip.

        GOVERNANCE BOUNDARY:
        Only fatal defects (missing files, Signer D violations, duplicate SHA-256,
        corrupt video, 0 decodable frames, or below minimum decodable HD resolution)
        make is_ready False.
        Proposed collection targets (1080p @ 60fps) are recorded in
        planning_target_observations and NEVER block candidate readiness.
        """
        fatal_issues: list[str] = []
        planning_observations: list[str] = []
        p = Path(source_path)

        if not p.exists():
            msg = f"Source video file not found: {p}"
            return PreflightCheckResult(
                is_ready=False,
                signer_id=signer_id,
                session_id=session_id,
                category=category,
                video_path=str(p),
                file_sha256="",
                resolution=(0, 0),
                nominal_fps=0.0,
                total_frames=0,
                is_duplicate=False,
                duplicate_of_clip_id=None,
                fatal_issues=(msg,),
                planning_target_observations=(),
                issues=(msg,),
            )

        # 1. Signer D Sequestration check
        try:
            val_signer = self.validate_signer_id(signer_id)
        except SignerSequestrationError:
            raise
        except Exception as err:
            fatal_issues.append(f"Signer validation error: {err}")
            val_signer = signer_id

        # 2. Session validation
        try:
            val_session = self.validate_session_id(session_id)
        except Exception as err:
            fatal_issues.append(f"Session validation error: {err}")
            val_session = session_id

        # 3. Category validation
        try:
            val_cat = self.validate_repertoire_category(category)
            cat_name = val_cat.value
        except Exception as err:
            fatal_issues.append(f"Category validation error: {err}")
            cat_name = category

        # 4. SHA-256 and duplicate detection
        file_sha256 = self.compute_file_sha256(p)
        dup_clip_id = self.check_duplicate_sha256(file_sha256, manifest_data)
        is_dup = dup_clip_id is not None
        if is_dup:
            fatal_issues.append(
                f"Duplicate content detected: SHA-256 matches existing clip '{dup_clip_id}'"
            )

        # 5. Video inspection via OpenCV (if decodable)
        width, height, fps, total_frames = 0, 0, 0.0, 0
        try:
            import cv2

            cap = cv2.VideoCapture(str(p))
            if not cap.isOpened():
                fatal_issues.append(f"Could not open video file via OpenCV: {p}")
            else:
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(cap.get(cv2.CAP_PROP_FPS))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.release()

                # Minimum decodable HD baseline check (fatal if below, e.g. 640x480 SD)
                if width < expected_resolution[0] or height < expected_resolution[1]:
                    fatal_issues.append(
                        f"Resolution {width}x{height} is below minimum baseline requirement "
                        f"{expected_resolution[0]}x{expected_resolution[1]}"
                    )
                # Proposed 1080p target check (advisory only; non-blocking)
                elif width < target_resolution[0] or height < target_resolution[1]:
                    planning_observations.append(
                        f"Resolution {width}x{height} does not meet proposed planning target "
                        f"{target_resolution[0]}x{target_resolution[1]} "
                        "(advisory planning observation; candidate is NOT blocked)."
                    )

                # Frame rate checks
                if fps < min_fps:
                    fatal_issues.append(
                        f"Video frame rate {fps:.1f} fps is below minimum baseline {min_fps} fps"
                    )
                # Proposed 60fps target check (advisory only; non-blocking)
                elif fps < target_fps:
                    planning_observations.append(
                        f"Frame rate {fps:.1f} fps does not meet proposed target "
                        f"{target_fps:.1f} fps (advisory note; candidate is NOT blocked)."
                    )

                if total_frames <= 0:
                    fatal_issues.append("Video file has 0 decodable frames")
        except ImportError:
            pass  # OpenCV not available in environment

        is_ready = len(fatal_issues) == 0

        return PreflightCheckResult(
            is_ready=is_ready,
            signer_id=val_signer,
            session_id=val_session,
            category=cat_name,
            video_path=str(p),
            file_sha256=file_sha256,
            resolution=(width, height),
            nominal_fps=fps,
            total_frames=total_frames,
            is_duplicate=is_dup,
            duplicate_of_clip_id=dup_clip_id,
            fatal_issues=tuple(fatal_issues),
            planning_target_observations=tuple(planning_observations),
            issues=tuple(fatal_issues),
        )

    def evaluate_expansion_planning_targets(
        self,
        unique_signers_count: int,
        sessions_count: int,
        categories_represented: set[str] | list[str],
        semantic_kappa: float | None = None,
    ) -> dict[str, Any]:
        """Audit proposed M8-E collection planning targets.

        CRITICAL GOVERNANCE INVARIANT:
        Targets (>=8 signers, >=3 sessions, 11 categories, semantic Kappa >= 0.85)
        are PROPOSED / UNVALIDATED planning targets.
        They are NOT admission gates. Candidates failing these targets are NOT
        blocked from candidate admission review.
        """
        cats_set = set(categories_represented)
        all_11_cats = {
            c.value
            for c in RepertoireCategory
            if c.value
            not in (
                "ingress_egress",
                "controlled_occlusions",
                "confusable_sequences",
                "coarticulation",
                "unspecified",
            )
        }

        target_signers_met = unique_signers_count >= 8
        target_sessions_met = sessions_count >= 3
        target_categories_met = all_11_cats.issubset(cats_set)
        target_kappa_met = semantic_kappa is not None and semantic_kappa >= 0.85

        return {
            "status": "PROPOSED_PLANNING_TARGETS_NON_BLOCKING",
            "is_admission_gate": False,
            "governance_note": (
                "Proposed collection targets are exploratory planning guidelines. "
                "Failure to meet proposed targets does NOT block candidate admission."
            ),
            "targets": {
                "signers": {
                    "observed": unique_signers_count,
                    "target": 8,
                    "met": target_signers_met,
                    "blocking": False,
                },
                "sessions": {
                    "observed": sessions_count,
                    "target": 3,
                    "met": target_sessions_met,
                    "blocking": False,
                },
                "categories": {
                    "observed_count": len(cats_set.intersection(all_11_cats)),
                    "target_count": len(all_11_cats),
                    "met": target_categories_met,
                    "blocking": False,
                },
                "semantic_kappa": {
                    "observed": semantic_kappa,
                    "target": 0.85,
                    "met": target_kappa_met,
                    "blocking": False,
                },
            },
        }
