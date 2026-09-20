"""Infrastructure repository implementation for Dataset C multi-tier annotations.

Persists Tiers 2, 3, 4 and Provenance to deterministic per-clip JSON,
and Tier 1 frame-level records to Apache Parquet format.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from asl_translator.application.ports.annotation import AnnotationRepositoryPort
from asl_translator.domain.temporal.annotation_models import (
    AnnotationProvenance,
    AnnotationRevision,
    SignEventQCStatus,
    Tier1FrameRecord,
    Tier2SignEvent,
    Tier3Transition,
    Tier4SequenceAnnotation,
    TransitionType,
)

DEFAULT_ANNOTATION_ROOT = Path("data/dataset_c/annotations")


class FileSystemAnnotationRepository(AnnotationRepositoryPort):
    """File-system based repository for saving and loading multi-tier annotations."""

    def __init__(self, root_dir: Path | str = DEFAULT_ANNOTATION_ROOT) -> None:
        self.root_dir = Path(root_dir)

    def _get_json_path(self, signer_id: str, session_id: str, clip_id: str) -> Path:
        return self.root_dir / signer_id / session_id / f"{clip_id}.json"

    def _get_parquet_path(self, signer_id: str, session_id: str, clip_id: str) -> Path:
        return self.root_dir / signer_id / session_id / f"{clip_id}_tier1.parquet"

    def _find_json_path_by_clip_id(self, clip_id: str) -> Path | None:
        matches = list(self.root_dir.glob(f"*/*/{clip_id}.json"))
        return matches[0] if matches else None

    def has_annotation(self, clip_id: str) -> bool:
        """Check whether complete annotation artifacts exist for a given clip."""
        return self._find_json_path_by_clip_id(clip_id) is not None

    def save_sequence_annotation(
        self,
        sequence_annotation: Tier4SequenceAnnotation,
        frame_records: Sequence[Tier1FrameRecord] | None = None,
    ) -> Path:
        """Persist sequence annotation to JSON and optional frame records to Parquet."""
        json_path = self._get_json_path(
            sequence_annotation.signer_id,
            sequence_annotation.session_id,
            sequence_annotation.clip_id,
        )
        json_path.parent.mkdir(parents=True, exist_ok=True)

        data = self._sequence_to_dict(sequence_annotation)
        json_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")

        if frame_records is not None:
            parquet_path = self._get_parquet_path(
                sequence_annotation.signer_id,
                sequence_annotation.session_id,
                sequence_annotation.clip_id,
            )
            self._save_frame_records_parquet(frame_records, parquet_path)

        return json_path

    def load_sequence_annotation(
        self,
        clip_id: str,
    ) -> tuple[Tier4SequenceAnnotation, tuple[Tier1FrameRecord, ...]]:
        """Load sequence annotation and associated per-frame records by clip ID."""
        json_path = self._find_json_path_by_clip_id(clip_id)
        if json_path is None or not json_path.exists():
            raise FileNotFoundError(
                f"Annotation record not found for clip_id '{clip_id}' in {self.root_dir}"
            )

        raw_dict = json.loads(json_path.read_text(encoding="utf-8"))
        seq = self._dict_to_sequence(raw_dict)

        parquet_path = json_path.with_name(f"{clip_id}_tier1.parquet")
        frame_records: tuple[Tier1FrameRecord, ...] = ()
        if parquet_path.exists():
            frame_records = self._load_frame_records_parquet(parquet_path)

        return seq, frame_records

    @staticmethod
    def _sequence_to_dict(seq: Tier4SequenceAnnotation) -> dict[str, Any]:
        """Convert sequence annotation to standard serializable dictionary."""
        data = asdict(seq)
        # Ensure enums serialize as string values
        for ev in data.get("sign_events", []):
            if isinstance(ev.get("qc_status"), SignEventQCStatus):
                ev["qc_status"] = ev["qc_status"].value
        for tr in data.get("transitions", []):
            if isinstance(tr.get("transition_type"), TransitionType):
                tr["transition_type"] = tr["transition_type"].value
        return data

    @staticmethod
    def _dict_to_sequence(d: dict[str, Any]) -> Tier4SequenceAnnotation:
        """Construct Tier4SequenceAnnotation domain entity from dictionary."""
        prov_dict = d["provenance"]
        revisions = tuple(AnnotationRevision(**rev) for rev in prov_dict.get("revisions", []))
        provenance = AnnotationProvenance(
            schema_version=prov_dict["schema_version"],
            created_at_utc=prov_dict["created_at_utc"],
            primary_annotator_id=prov_dict["primary_annotator_id"],
            audit_pass_stage=prov_dict["audit_pass_stage"],
            source_clip_id=prov_dict["source_clip_id"],
            source_clip_sha256=prov_dict["source_clip_sha256"],
            git_commit_sha=prov_dict["git_commit_sha"],
            revisions=revisions,
        )

        sign_events: list[Tier2SignEvent] = []
        for ev_data in d.get("sign_events", []):
            qc_val = ev_data.get("qc_status", "CANDIDATE")
            qc_status = SignEventQCStatus(qc_val) if isinstance(qc_val, str) else qc_val
            sign_events.append(
                Tier2SignEvent(
                    sign_id=ev_data["sign_id"],
                    clip_id=ev_data["clip_id"],
                    label=ev_data["label"],
                    start_frame=int(ev_data["start_frame"]),
                    end_frame=int(ev_data["end_frame"]),
                    start_timestamp_ms=float(ev_data["start_timestamp_ms"]),
                    end_timestamp_ms=float(ev_data["end_timestamp_ms"]),
                    hold_duration_ms=float(ev_data["hold_duration_ms"]),
                    qc_status=qc_status,
                    annotation_source=ev_data.get("annotation_source", "PRIMARY_HUMAN"),
                )
            )

        transitions: list[Tier3Transition] = []
        for tr_data in d.get("transitions", []):
            type_val = tr_data.get("transition_type", "INTER_SIGN")
            tr_type = TransitionType(type_val) if isinstance(type_val, str) else type_val
            transitions.append(
                Tier3Transition(
                    transition_id=tr_data["transition_id"],
                    clip_id=tr_data["clip_id"],
                    start_frame=int(tr_data["start_frame"]),
                    end_frame=int(tr_data["end_frame"]),
                    start_timestamp_ms=float(tr_data["start_timestamp_ms"]),
                    end_timestamp_ms=float(tr_data["end_timestamp_ms"]),
                    duration_ms=float(tr_data["duration_ms"]),
                    preceding_sign_id=tr_data.get("preceding_sign_id"),
                    succeeding_sign_id=tr_data.get("succeeding_sign_id"),
                    transition_type=tr_type,
                    preceding_label=tr_data.get("preceding_label"),
                    succeeding_label=tr_data.get("succeeding_label"),
                    transition_qc_state=tr_data.get("transition_qc_state", "VALID"),
                    review_metadata=tr_data.get("review_metadata"),
                )
            )

        return Tier4SequenceAnnotation(
            sequence_id=d["sequence_id"],
            clip_id=d["clip_id"],
            signer_id=d["signer_id"],
            session_id=d["session_id"],
            ordered_sign_ids=tuple(d["ordered_sign_ids"]),
            ordered_sign_labels=tuple(d["ordered_sign_labels"]),
            lexical_target=d["lexical_target"],
            total_frames=int(d["total_frames"]),
            total_duration_ms=float(d["total_duration_ms"]),
            nominal_fps=float(d["nominal_fps"]),
            video_sha256=d["video_sha256"],
            provenance=provenance,
            sign_events=tuple(sign_events),
            transitions=tuple(transitions),
        )

    @staticmethod
    def _save_frame_records_parquet(records: Sequence[Tier1FrameRecord], output_path: Path) -> None:
        """Write Tier 1 frame records to Apache Parquet format."""
        arrays = {
            "clip_id": [r.clip_id for r in records],
            "frame_index": [r.frame_index for r in records],
            "timestamp_ms": [r.timestamp_ms for r in records],
            "hand_detected": [r.hand_detected for r in records],
            "landmark_tracking_confidence": [r.landmark_tracking_confidence for r in records],
            "active_tier2_sign_id": [r.active_tier2_sign_id for r in records],
            "active_tier3_trans_id": [r.active_tier3_trans_id for r in records],
            "frame_class_label": [r.frame_class_label for r in records],
            "is_transition": [r.is_transition for r in records],
            "frame_qc_state": [r.frame_qc_state for r in records],
        }
        table = pa.Table.from_pydict(arrays)
        pq.write_table(table, output_path, compression="snappy")

    @staticmethod
    def _load_frame_records_parquet(parquet_path: Path) -> tuple[Tier1FrameRecord, ...]:
        """Read Tier 1 frame records from Apache Parquet format."""
        table = pq.read_table(parquet_path)
        data = table.to_pydict()
        records: list[Tier1FrameRecord] = []
        num_rows = table.num_rows

        for i in range(num_rows):
            records.append(
                Tier1FrameRecord(
                    clip_id=data["clip_id"][i],
                    frame_index=data["frame_index"][i],
                    timestamp_ms=float(data["timestamp_ms"][i]),
                    hand_detected=bool(data["hand_detected"][i]),
                    landmark_tracking_confidence=float(data["landmark_tracking_confidence"][i]),
                    active_tier2_sign_id=data["active_tier2_sign_id"][i],
                    active_tier3_trans_id=data["active_tier3_trans_id"][i],
                    frame_class_label=data["frame_class_label"][i],
                    is_transition=bool(data["is_transition"][i]),
                    frame_qc_state=data["frame_qc_state"][i],
                )
            )
        return tuple(records)
