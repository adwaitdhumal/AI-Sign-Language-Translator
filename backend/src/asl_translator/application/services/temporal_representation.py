"""Application services implementing temporal representation transformations.

Provides deterministic sequence-to-tensor transformations implementing TemporalRepresentationPort:
1. FeatureVectorTemporalRepresentation: Continuous geometric features [W, 111] (Schema 4.0.0).
2. LandmarkTemporalRepresentation: Raw 3D normalized landmark coordinates [W, 63].

Enforces strict signer sequestration, dimension preservation, and zero silent data fabrication.
"""

from __future__ import annotations

from asl_translator.application.ports.temporal_representation import TemporalRepresentationPort
from asl_translator.domain.temporal.errors import (
    IncompatibleRepresentationError,
    MalformedFeatureDimensionError,
    SignerSequestrationError,
    TemporalValidationError,
    UnresolvedMissingHandError,
)
from asl_translator.domain.temporal.models import (
    SignerSplitDefinition,
    TemporalModelInput,
    TemporalWindow,
)
from asl_translator.domain.temporal.validation import (
    SCHEMA_FEATURE_DIMENSIONS,
    validate_temporal_model_input,
)


class FeatureVectorTemporalRepresentation(TemporalRepresentationPort):
    """Transforms a TemporalWindow into a [W, D] feature-vector representation (Option E / V4).

    Extracts validated Stage 3 continuous geometric feature vectors across temporal steps.
    Default schema: '4.0.0' with D = 111.
    """

    def __init__(
        self,
        target_feature_schema: str = "4.0.0",
        expected_feature_dimension: int | None = None,
        split_def: SignerSplitDefinition | None = None,
    ) -> None:
        self.target_feature_schema = target_feature_schema
        self.expected_feature_dimension = (
            expected_feature_dimension
            if expected_feature_dimension is not None
            else SCHEMA_FEATURE_DIMENSIONS.get(target_feature_schema, 111)
        )
        self.split_def = split_def if split_def is not None else SignerSplitDefinition()

    def transform(self, window: TemporalWindow) -> TemporalModelInput:
        """Transform a temporal window into a dense [W, 111] feature matrix.

        Raises:
            SignerSequestrationError: If window belongs to a sealed signer.
            UnresolvedMissingHandError: If any frame has missing hands / missing feature vector.
            IncompatibleRepresentationError: If frame schema version does not match target.
            MalformedFeatureDimensionError: If feature vector dimension deviates from expected.
            TemporalValidationError: If window invariants fail.
        """
        if self.split_def.is_signer_sealed(window.metadata.signer_id):
            raise SignerSequestrationError(
                f"Window '{window.metadata.window_id}' belongs to sealed signer "
                f"'{window.metadata.signer_id}'. Temporal representation extraction "
                f"on sealed signers is strictly prohibited."
            )

        if len(window.frames) == 0:
            raise TemporalValidationError("Window contains zero frames.")

        if len(window.frames) != window.metadata.window_size:
            raise MalformedFeatureDimensionError(
                f"Window frame count ({len(window.frames)}) does not match "
                f"metadata window_size ({window.metadata.window_size})"
            )

        matrix: list[tuple[float, ...]] = []
        for idx, frame in enumerate(window.frames):
            if not frame.is_hand_detected or frame.feature_vector is None:
                raise UnresolvedMissingHandError(
                    f"Frame {frame.frame_index} (position {idx}) in window "
                    f"'{window.metadata.window_id}' has missing hand tracking. "
                    f"Temporal representations require dense features; unresolved missing "
                    f"hands are strictly rejected in M3."
                )

            if frame.feature_schema_version != self.target_feature_schema:
                raise IncompatibleRepresentationError(
                    f"Frame {frame.frame_index} in window '{window.metadata.window_id}' "
                    f"has schema '{frame.feature_schema_version}', incompatible with "
                    f"expected '{self.target_feature_schema}'"
                )

            if len(frame.feature_vector) != self.expected_feature_dimension:
                raise MalformedFeatureDimensionError(
                    f"Frame {frame.frame_index} in window '{window.metadata.window_id}' "
                    f"has feature dimension {len(frame.feature_vector)}, "
                    f"expected {self.expected_feature_dimension}"
                )

            matrix.append(tuple(frame.feature_vector))

        meta = window.metadata
        model_input = TemporalModelInput(
            features=tuple(matrix),
            window_id=meta.window_id,
            signer_id=meta.signer_id,
            session_id=meta.session_id,
            sequence_id=meta.sequence_id,
            start_frame=meta.start_frame,
            end_frame=meta.end_frame,
            start_timestamp_ns=meta.start_timestamp_ns,
            end_timestamp_ns=meta.end_timestamp_ns,
            window_size=meta.window_size,
            feature_dimension=self.expected_feature_dimension,
            representation_name="feature_vector_v4",
            feature_schema_version=self.target_feature_schema,
        )
        validate_temporal_model_input(model_input, split_def=self.split_def)
        return model_input


class LandmarkTemporalRepresentation(TemporalRepresentationPort):
    """Transforms a TemporalWindow into a [W, 63] raw landmark representation (Option A).

    Extracts 21 normalized 3D landmarks (x, y, z) across temporal steps (21 * 3 = 63).
    """

    EXPECTED_LANDMARK_COUNT = 21
    FEATURE_DIMENSION = 63

    def __init__(self, split_def: SignerSplitDefinition | None = None) -> None:
        self.split_def = split_def if split_def is not None else SignerSplitDefinition()

    def transform(self, window: TemporalWindow) -> TemporalModelInput:
        """Transform a temporal window into a dense [W, 63] landmark coordinate matrix.

        Raises:
            SignerSequestrationError: If window belongs to a sealed signer.
            UnresolvedMissingHandError: If any frame has missing hands / missing landmark data.
            MalformedFeatureDimensionError: If landmark count deviates from 21.
            TemporalValidationError: If window invariants fail.
        """
        if self.split_def.is_signer_sealed(window.metadata.signer_id):
            raise SignerSequestrationError(
                f"Window '{window.metadata.window_id}' belongs to sealed signer "
                f"'{window.metadata.signer_id}'. Temporal representation extraction "
                f"on sealed signers is strictly prohibited."
            )

        if len(window.frames) == 0:
            raise TemporalValidationError("Window contains zero frames.")

        if len(window.frames) != window.metadata.window_size:
            raise MalformedFeatureDimensionError(
                f"Window frame count ({len(window.frames)}) does not match "
                f"metadata window_size ({window.metadata.window_size})"
            )

        matrix: list[tuple[float, ...]] = []
        for idx, frame in enumerate(window.frames):
            if not frame.is_hand_detected or frame.hand is None:
                raise UnresolvedMissingHandError(
                    f"Frame {frame.frame_index} (position {idx}) in window "
                    f"'{window.metadata.window_id}' has missing hand tracking. "
                    f"Raw landmark representations require dense landmarks; unresolved "
                    f"missing hands are strictly rejected in M3."
                )

            landmarks = frame.hand.landmarks
            if len(landmarks) != self.EXPECTED_LANDMARK_COUNT:
                raise MalformedFeatureDimensionError(
                    f"Frame {frame.frame_index} in window '{window.metadata.window_id}' "
                    f"has {len(landmarks)} landmarks, expected {self.EXPECTED_LANDMARK_COUNT}"
                )

            coords: list[float] = []
            for lm in landmarks:
                coords.append(float(lm.x))
                coords.append(float(lm.y))
                coords.append(float(lm.z))

            matrix.append(tuple(coords))

        meta = window.metadata
        model_input = TemporalModelInput(
            features=tuple(matrix),
            window_id=meta.window_id,
            signer_id=meta.signer_id,
            session_id=meta.session_id,
            sequence_id=meta.sequence_id,
            start_frame=meta.start_frame,
            end_frame=meta.end_frame,
            start_timestamp_ns=meta.start_timestamp_ns,
            end_timestamp_ns=meta.end_timestamp_ns,
            window_size=meta.window_size,
            feature_dimension=self.FEATURE_DIMENSION,
            representation_name="raw_landmarks",
            feature_schema_version=None,
        )
        validate_temporal_model_input(model_input, split_def=self.split_def)
        return model_input
