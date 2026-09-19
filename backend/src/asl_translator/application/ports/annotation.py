"""Application port interfaces for Stage 4 M8-A annotation and QC.

Pure abstract protocols decoupled from concrete filesystem, database, or ML frameworks.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from asl_translator.domain.temporal.annotation_models import (
    Tier1FrameRecord,
    Tier4SequenceAnnotation,
)


class AnnotationRepositoryPort(Protocol):
    """Abstract port for persisting and loading multi-tier annotations."""

    def save_sequence_annotation(
        self,
        sequence_annotation: Tier4SequenceAnnotation,
        frame_records: Sequence[Tier1FrameRecord] | None = None,
    ) -> Path:
        """Persist sequence annotation and optional per-frame ground truth."""
        ...

    def load_sequence_annotation(
        self,
        clip_id: str,
    ) -> tuple[Tier4SequenceAnnotation, tuple[Tier1FrameRecord, ...]]:
        """Load sequence annotation and associated per-frame records by clip ID."""
        ...

    def has_annotation(self, clip_id: str) -> bool:
        """Check whether complete annotation artifacts exist for a given clip."""
        ...


class DatasetAdmissionPort(Protocol):
    """Abstract port for inspecting dataset candidates and recording admission proposals."""

    def get_candidate_clips(self) -> list[dict[str, Any]]:
        """Retrieve all clips currently marked candidate or pending admission."""
        ...

    def get_clip_metadata(self, clip_id: str) -> dict[str, Any] | None:
        """Retrieve metadata for a specific clip ID."""
        ...

    def record_admission_proposal(self, clip_id: str, proposal: dict[str, Any]) -> None:
        """Record formal admission proposal artifact for Senior Lead review."""
        ...
