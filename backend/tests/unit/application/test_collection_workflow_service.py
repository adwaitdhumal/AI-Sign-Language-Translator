"""Unit tests for Stage 4 M8-F CollectionWorkflowService."""

from __future__ import annotations

from pathlib import Path
import pytest


from asl_translator.application.services.collection_workflow_service import (
    CollectionWorkflowService,
)
from asl_translator.domain.temporal.annotation_models import (
    PauseTier,
    SpeedTier,
)
from asl_translator.domain.temporal.errors import SignerSequestrationError


class TestCollectionWorkflowService:
    """Test suite for collection protocol, preflight, duplicates, and signer sequestration."""

    def test_signer_d_sequestration_rejection(self) -> None:
        """Signer D or any alias is rejected with SignerSequestrationError."""
        service = CollectionWorkflowService()
        with pytest.raises(SignerSequestrationError):
            service.validate_signer_id("D")

        with pytest.raises(SignerSequestrationError):
            service.validate_signer_id("SignerD")

        with pytest.raises(SignerSequestrationError):
            service.validate_signer_id("Signer_D")

        with pytest.raises(SignerSequestrationError):
            service.validate_signer_id("C-SD")

    def test_signer_id_validation_and_anonymization(self) -> None:
        """Valid signers must match anonymized C-Sxxx schema."""
        service = CollectionWorkflowService()
        assert service.validate_signer_id("C-S001") == "C-S001"
        assert service.validate_signer_id("C-S008") == "C-S008"

        with pytest.raises(ValueError, match="Invalid signer ID"):
            service.validate_signer_id("Alice")

        with pytest.raises(ValueError, match="Invalid signer ID"):
            service.validate_signer_id("S1")

    def test_session_id_validation(self) -> None:
        """Session IDs must follow SESxx schema."""
        service = CollectionWorkflowService()
        assert service.validate_session_id("SES01") == "SES01"
        assert service.validate_session_id("ses03") == "SES03"

        with pytest.raises(ValueError, match="Invalid session ID"):
            service.validate_session_id("SESSION_1")

    def test_repertoire_category_validation(self) -> None:
        """All 11 continuous categories from M7 Section 7.1 are validated."""
        service = CollectionWorkflowService()
        for cat in (
            "isolated_static_calibration",
            "continuous_words",
            "repeated_signs",
            "contrasting_transitions",
            "variable_speed",
            "variable_pauses",
            "resting_postures",
            "hand_loss_occlusion",
            "confusable_subsets",
            "alphanumeric_sequences",
            "conversational_phrases",
        ):
            assert service.validate_repertoire_category(cat).value == cat

        with pytest.raises(ValueError, match="Invalid repertoire category"):
            service.validate_repertoire_category("non_existent_category")

    def test_check_duplicate_sha256(self) -> None:
        """Duplicate SHA-256 is detected against manifest clips."""
        manifest_data = {
            "clips": [
                {"clip_id": "C-S001-SES01-CLIP001", "raw_sha256": "abcdef" * 10 + "1234"},
            ]
        }
        service = CollectionWorkflowService(manifest_data=manifest_data)
        assert service.check_duplicate_sha256("abcdef" * 10 + "1234") == "C-S001-SES01-CLIP001"
        assert service.check_duplicate_sha256("999999" * 10 + "1234") is None

    def test_build_collection_metadata(self) -> None:
        """CollectionMetadata is constructed with speed and pause tiers."""
        service = CollectionWorkflowService()
        meta = service.build_collection_metadata(
            signer_id="C-S001",
            session_id="SES03",
            clip_id="C-S001-SES03-CLIP001",
            category="continuous_words",
            camera_device_id=0,
            resolution=(1920, 1080),
            nominal_fps=60.0,
            speed_tier=SpeedTier.NORMAL.value,
            pause_tier=PauseTier.LEXICAL.value,
            notes="Observational speed/pause metadata test",
        )
        assert meta.signer_id == "C-S001"
        assert meta.resolution == (1920, 1080)
        assert meta.nominal_fps == 60.0
        assert meta.speed_tier == "normal"
        assert meta.pause_tier == "lexical"

    def test_verify_clip_preflight_file_not_found(self) -> None:
        """Missing file reports preflight failure cleanly without crashing."""
        service = CollectionWorkflowService()
        result = service.verify_clip_preflight(
            source_path="non_existent_video.mp4",
            signer_id="C-S001",
            session_id="SES03",
            category="continuous_words",
        )
        assert result.is_ready is False
        assert any("not found" in issue for issue in result.issues)
        assert len(result.fatal_issues) == 1

    def test_proposed_targets_do_not_block_candidates_preflight(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """720p @ 30fps clip passes preflight; proposed 1080p@60fps is advisory only."""
        dummy_video = tmp_path / "dummy_clip.mp4"
        dummy_video.write_bytes(b"dummy video content")

        # Mock cv2 to simulate 720p @ 30fps video
        class MockVideoCapture:
            def __init__(self, path: str) -> None:
                pass

            def isOpened(self) -> bool:
                return True

            def get(self, prop_id: int) -> float:
                # 3=WIDTH, 4=HEIGHT, 5=FPS, 7=COUNT
                mapping = {3: 1280.0, 4: 720.0, 5: 30.0, 7: 90.0}
                return mapping.get(prop_id, 0.0)

            def release(self) -> None:
                pass

        import cv2

        monkeypatch.setattr(cv2, "VideoCapture", MockVideoCapture)

        service = CollectionWorkflowService()
        result = service.verify_clip_preflight(
            source_path=dummy_video,
            signer_id="C-S001",
            session_id="SES03",
            category="continuous_words",
            target_resolution=(1920, 1080),  # Proposed target
            target_fps=60.0,  # Proposed target
        )

        # Candidate MUST NOT be blocked by proposed targets
        assert result.is_ready is True
        assert len(result.fatal_issues) == 0
        assert len(result.issues) == 0
        assert len(result.planning_target_observations) == 2
        assert any("1920x1080" in obs for obs in result.planning_target_observations)
        assert any("60.0 fps" in obs for obs in result.planning_target_observations)

    def test_expansion_planning_targets_are_strictly_non_blocking(self) -> None:
        """Expansion planning targets (signers, categories, kappa) are NOT admission gates."""
        service = CollectionWorkflowService()
        audit = service.evaluate_expansion_planning_targets(
            unique_signers_count=1,  # Below proposed 8
            sessions_count=1,  # Below proposed 3
            categories_represented=["continuous_words"],  # 1 out of 11
            semantic_kappa=0.70,  # Below proposed 0.85
        )

        assert audit["is_admission_gate"] is False
        assert audit["status"] == "PROPOSED_PLANNING_TARGETS_NON_BLOCKING"
        assert audit["targets"]["signers"]["met"] is False
        assert audit["targets"]["signers"]["blocking"] is False
        assert audit["targets"]["semantic_kappa"]["met"] is False
        assert audit["targets"]["semantic_kappa"]["blocking"] is False
