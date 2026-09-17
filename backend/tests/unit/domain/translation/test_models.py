"""Unit tests for Stage 4 M5 domain models.

Verifies:
- TemporalPredictionPacket invariants, state-prediction consistency, monotonicity, immutability
- DecodedSign invariants, vocabulary, probabilities, duration_ms, immutability
- SignSequence chronological ordering, repeated sign preservation, total_duration_ms, immutability
- TranslationResult fields, validation_state, absence of generic confidence field
"""

from __future__ import annotations

import dataclasses
import pytest

from asl_translator.domain.temporal.models import (
    TemporalFrameState,
    TemporalSignPrediction,
)
from asl_translator.domain.translation.errors import (
    InvalidPacketError,
    InvalidSignError,
    InvalidSignSequenceError,
    InvalidStatePredictionError,
    MalformedTranslationResultError,
)
from asl_translator.domain.translation.models import (
    APPROVED_SIGN_VOCABULARY,
    DecodedSign,
    SignSequence,
    TemporalPredictionPacket,
    TranslationResult,
)


def _make_prediction(
    label: str = "A",
    signer_id: str = "A",
    end_frame: int = 10,
    end_timestamp_ns: int = 100_000_000,
    confidence: float = 0.95,
) -> TemporalSignPrediction:
    return TemporalSignPrediction(
        predicted_label=label,
        window_id="win_001",
        signer_id=signer_id,
        session_id="sess_001",
        sequence_id="seq_001",
        start_frame=max(0, end_frame - 11),
        end_frame=end_frame,
        start_timestamp_ns=max(0, end_timestamp_ns - 366_700_000),
        end_timestamp_ns=end_timestamp_ns,
        temporal_span_ms=366.7,
        confidence=confidence,
        probabilities={label: confidence},
    )


class TestTemporalPredictionPacket:
    """Tests for TemporalPredictionPacket."""

    def test_valid_construction(self) -> None:
        pred = _make_prediction(label="A", end_frame=10, end_timestamp_ns=300_000_000)
        packet = TemporalPredictionPacket(
            packet_id="pkt_001",
            frame_index=10,
            timestamp_ns=300_000_000,
            delta_time_ms=33.3,
            state=TemporalFrameState.VALID,
            prediction=pred,
        )
        assert packet.packet_id == "pkt_001"
        assert packet.frame_index == 10
        assert packet.timestamp_ns == 300_000_000
        assert packet.delta_time_ms == 33.3
        assert packet.state == TemporalFrameState.VALID
        assert packet.prediction is not None
        assert packet.prediction.predicted_label == "A"

    def test_immutability(self) -> None:
        pred = _make_prediction(label="A", end_frame=5, end_timestamp_ns=150_000_000)
        packet = TemporalPredictionPacket(
            packet_id="pkt_001",
            frame_index=5,
            timestamp_ns=150_000_000,
            delta_time_ms=33.3,
            state=TemporalFrameState.VALID,
            prediction=pred,
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            packet.frame_index = 6  # type: ignore[misc]

    def test_valid_state_requires_prediction(self) -> None:
        with pytest.raises(InvalidStatePredictionError, match="state VALID but prediction is None"):
            TemporalPredictionPacket(
                packet_id="pkt_err",
                frame_index=1,
                timestamp_ns=33_333_333,
                delta_time_ms=33.3,
                state=TemporalFrameState.VALID,
                prediction=None,
            )

    @pytest.mark.parametrize(
        "invalid_state",
        [
            TemporalFrameState.NO_HAND_DETECTED,
            TemporalFrameState.LOW_CONFIDENCE,
            TemporalFrameState.DROPPED,
        ],
    )
    def test_non_valid_states_must_not_have_prediction(
        self, invalid_state: TemporalFrameState
    ) -> None:
        pred = _make_prediction(label="B", end_frame=2, end_timestamp_ns=66_666_666)
        with pytest.raises(InvalidStatePredictionError, match="contains a non-None prediction"):
            TemporalPredictionPacket(
                packet_id="pkt_err",
                frame_index=2,
                timestamp_ns=66_666_666,
                delta_time_ms=33.3,
                state=invalid_state,
                prediction=pred,
            )

    def test_frame_index_mismatch_with_prediction(self) -> None:
        pred = _make_prediction(label="A", end_frame=10, end_timestamp_ns=300_000_000)
        with pytest.raises(InvalidPacketError, match="does not match prediction end_frame"):
            TemporalPredictionPacket(
                packet_id="pkt_mismatch",
                frame_index=11,  # packet frame 11 != pred end_frame 10
                timestamp_ns=300_000_000,
                delta_time_ms=33.3,
                state=TemporalFrameState.VALID,
                prediction=pred,
            )

    def test_negative_metadata_rejected(self) -> None:
        pred = _make_prediction(label="A", end_frame=0, end_timestamp_ns=0)
        with pytest.raises(InvalidPacketError, match="frame_index must be non-negative"):
            TemporalPredictionPacket(
                packet_id="pkt_neg",
                frame_index=-1,
                timestamp_ns=0,
                delta_time_ms=33.3,
                state=TemporalFrameState.VALID,
                prediction=pred,
            )

        with pytest.raises(InvalidPacketError, match="delta_time_ms must be non-negative"):
            TemporalPredictionPacket(
                packet_id="pkt_neg_delta",
                frame_index=0,
                timestamp_ns=0,
                delta_time_ms=-1.0,
                state=TemporalFrameState.VALID,
                prediction=pred,
            )

    def test_empty_packet_id_rejected(self) -> None:
        pred = _make_prediction(label="A", end_frame=0, end_timestamp_ns=0)
        with pytest.raises(InvalidPacketError, match="packet_id must be a non-empty string"):
            TemporalPredictionPacket(
                packet_id="   ",
                frame_index=0,
                timestamp_ns=0,
                delta_time_ms=0.0,
                state=TemporalFrameState.VALID,
                prediction=pred,
            )


class TestDecodedSign:
    """Tests for DecodedSign."""

    def test_valid_construction(self) -> None:
        sign = DecodedSign(
            sign_id="sign_001",
            label="A",
            start_timestamp_ns=100_000_000,
            end_timestamp_ns=200_000_000,
            start_frame=3,
            end_frame=6,
            mean_probability=0.92,
            min_probability=0.88,
            frame_count=4,
            model_version="temporal_mlp_v1",
            schema_version="4.0.0",
        )
        assert sign.sign_id == "sign_001"
        assert sign.label == "A"
        assert sign.duration_ms == 100.0
        assert sign.frame_count == 4

    def test_immutability(self) -> None:
        sign = DecodedSign(
            sign_id="sign_001",
            label="B",
            start_timestamp_ns=0,
            end_timestamp_ns=100_000_000,
            start_frame=0,
            end_frame=3,
            mean_probability=0.9,
            min_probability=0.8,
            frame_count=4,
            model_version="v1",
            schema_version="4.0.0",
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            sign.label = "C"  # type: ignore[misc]

    def test_unapproved_vocabulary_rejected(self) -> None:
        # J and Z excluded from static vocabulary
        for unapproved in ["J", "Z", "1", "INVALID", "@"]:
            with pytest.raises(InvalidSignError, match="not in approved vocabulary"):
                DecodedSign(
                    sign_id="s1",
                    label=unapproved,
                    start_timestamp_ns=0,
                    end_timestamp_ns=100_000_000,
                    start_frame=0,
                    end_frame=3,
                    mean_probability=0.9,
                    min_probability=0.8,
                    frame_count=4,
                    model_version="v1",
                    schema_version="4.0.0",
                )

    def test_approved_vocabulary_accepted(self) -> None:
        for approved in APPROVED_SIGN_VOCABULARY:
            sign = DecodedSign(
                sign_id=f"s_{approved}",
                label=approved,
                start_timestamp_ns=0,
                end_timestamp_ns=100_000_000,
                start_frame=0,
                end_frame=3,
                mean_probability=0.9,
                min_probability=0.8,
                frame_count=4,
                model_version="v1",
                schema_version="4.0.0",
            )
            assert sign.label == approved

    def test_negative_or_inverted_timestamps_rejected(self) -> None:
        with pytest.raises(InvalidSignError, match="start_timestamp_ns must be non-negative"):
            DecodedSign(
                sign_id="s1",
                label="A",
                start_timestamp_ns=-10,
                end_timestamp_ns=100,
                start_frame=0,
                end_frame=3,
                mean_probability=0.9,
                min_probability=0.8,
                frame_count=4,
                model_version="v1",
                schema_version="4.0.0",
            )

        with pytest.raises(InvalidSignError, match="must be >= start_timestamp_ns"):
            DecodedSign(
                sign_id="s1",
                label="A",
                start_timestamp_ns=200_000_000,
                end_timestamp_ns=100_000_000,
                start_frame=0,
                end_frame=3,
                mean_probability=0.9,
                min_probability=0.8,
                frame_count=4,
                model_version="v1",
                schema_version="4.0.0",
            )

    def test_frame_count_minimum(self) -> None:
        with pytest.raises(InvalidSignError, match="frame_count must be >= 1"):
            DecodedSign(
                sign_id="s1",
                label="A",
                start_timestamp_ns=0,
                end_timestamp_ns=100,
                start_frame=0,
                end_frame=3,
                mean_probability=0.9,
                min_probability=0.8,
                frame_count=0,
                model_version="v1",
                schema_version="4.0.0",
            )

    def test_probability_consistency(self) -> None:
        with pytest.raises(
            InvalidSignError, match="min_probability .* cannot exceed mean_probability"
        ):
            DecodedSign(
                sign_id="s1",
                label="A",
                start_timestamp_ns=0,
                end_timestamp_ns=100,
                start_frame=0,
                end_frame=3,
                mean_probability=0.5,
                min_probability=0.9,  # min > mean
                frame_count=4,
                model_version="v1",
                schema_version="4.0.0",
            )


class TestSignSequence:
    """Tests for SignSequence."""

    def _make_sign(
        self, label: str, start_f: int, end_f: int, start_t: int, end_t: int
    ) -> DecodedSign:
        return DecodedSign(
            sign_id=f"sign_{label}_{start_f}",
            label=label,
            start_timestamp_ns=start_t,
            end_timestamp_ns=end_t,
            start_frame=start_f,
            end_frame=end_f,
            mean_probability=0.95,
            min_probability=0.90,
            frame_count=end_f - start_f + 1,
            model_version="v1",
            schema_version="4.0.0",
        )

    def test_valid_sequence(self) -> None:
        s1 = self._make_sign("C", 0, 5, 0, 150_000_000)
        s2 = self._make_sign("A", 6, 10, 180_000_000, 300_000_000)
        s3 = self._make_sign("T", 11, 15, 330_000_000, 450_000_000)
        seq = SignSequence(
            sequence_id="seq_cat",
            signer_id="A",
            signs=(s1, s2, s3),
            is_final=True,
        )
        assert seq.token_sequence == ("C", "A", "T")
        assert seq.total_duration_ms == 450.0
        assert seq.is_final is True

    def test_empty_sequence(self) -> None:
        seq = SignSequence(
            sequence_id="seq_empty",
            signer_id="A",
            signs=(),
            is_final=False,
        )
        assert seq.token_sequence == ()
        assert seq.total_duration_ms == 0.0
        assert seq.is_final is False

    def test_repeated_signs_preserved(self) -> None:
        # Legitimate repeated letters (e.g. 'L' in 'HELLO') preserved with distinct timestamps
        s1 = self._make_sign("L", 0, 4, 0, 120_000_000)
        s2 = self._make_sign("L", 5, 9, 150_000_000, 270_000_000)
        seq = SignSequence(
            sequence_id="seq_ll",
            signer_id="A",
            signs=(s1, s2),
            is_final=True,
        )
        assert seq.token_sequence == ("L", "L")
        assert len(seq.signs) == 2

    def test_overlapping_timestamps_rejected(self) -> None:
        s1 = self._make_sign("A", 0, 5, 0, 200_000_000)
        s2 = self._make_sign("B", 6, 10, 150_000_000, 300_000_000)  # Overlaps s1 end (200ms)
        with pytest.raises(InvalidSignSequenceError, match="Overlapping sign timestamps"):
            SignSequence(
                sequence_id="seq_overlap",
                signer_id="A",
                signs=(s1, s2),
                is_final=True,
            )

    def test_overlapping_frames_rejected(self) -> None:
        s1 = self._make_sign("A", 0, 6, 0, 100_000_000)
        s2 = self._make_sign(
            "B", 5, 10, 120_000_000, 200_000_000
        )  # Frame 5 overlaps s1 end_frame 6
        with pytest.raises(InvalidSignSequenceError, match="Overlapping sign frames"):
            SignSequence(
                sequence_id="seq_overlap_f",
                signer_id="A",
                signs=(s1, s2),
                is_final=True,
            )


class TestTranslationResult:
    """Tests for TranslationResult."""

    def test_valid_construction(self) -> None:
        result = TranslationResult(
            translation_id="trans_001",
            sequence_id="seq_001",
            text="CAT",
            is_partial=False,
            engine_name="rule_based",
            latency_ms=0.45,
            validation_state="VALIDATED",
            metadata={"token_count": "3", "strategy": "lexicon_matched"},
        )
        assert result.translation_id == "trans_001"
        assert result.sequence_id == "seq_001"
        assert result.text == "CAT"
        assert result.is_partial is False
        assert result.engine_name == "rule_based"
        assert result.validation_state == "VALIDATED"
        assert result.latency_ms == 0.45
        assert isinstance(result.latency_ms, (int, float))
        assert result.metadata["strategy"] == "lexicon_matched"

    def test_exact_approved_contract_fields(self) -> None:
        """Verify exact approved v1.1.3 fields: exactly 8 fields, no more, no less."""
        import dataclasses

        fields = {f.name for f in dataclasses.fields(TranslationResult)}
        expected_fields = {
            "translation_id",
            "sequence_id",
            "text",
            "is_partial",
            "engine_name",
            "latency_ms",
            "validation_state",
            "metadata",
        }
        assert (
            fields == expected_fields
        ), f"Fields mismatch: {fields.symmetric_difference(expected_fields)}"

    def test_absence_of_prohibited_fields(self) -> None:
        """Verify explicit absence of generic confidence, source_sequence, and latency_summary."""
        result = TranslationResult(
            translation_id="trans_001",
            sequence_id="seq_001",
            text="HELLO",
            is_partial=False,
            engine_name="rule_based",
            latency_ms=0.5,
            validation_state="VALIDATED",
            metadata={"token_count": "5"},
        )
        # Prohibited field checks
        assert not hasattr(result, "confidence"), "Must NOT contain generic confidence field"
        assert not hasattr(result, "source_sequence"), "Must NOT contain source_sequence field"
        assert not hasattr(result, "latency_summary"), "Must NOT contain latency_summary field"
        # Type validations
        assert isinstance(result.sequence_id, str)
        assert isinstance(result.engine_name, str)
        assert isinstance(result.latency_ms, (int, float))
        assert not isinstance(result.latency_ms, dict)
        assert isinstance(result.metadata, dict)

    def test_invalid_validation_state_rejected(self) -> None:
        with pytest.raises(
            MalformedTranslationResultError, match="validation_state 'INVALID_STATE'"
        ):
            TranslationResult(
                translation_id="trans_001",
                sequence_id="seq_001",
                text="CAT",
                is_partial=False,
                engine_name="rule_based",
                latency_ms=0.5,
                validation_state="INVALID_STATE",
                metadata={},
            )

    def test_negative_latency_rejected(self) -> None:
        with pytest.raises(
            MalformedTranslationResultError, match="latency_ms must be non-negative"
        ):
            TranslationResult(
                translation_id="trans_001",
                sequence_id="seq_001",
                text="CAT",
                is_partial=False,
                engine_name="rule_based",
                latency_ms=-1.0,
                validation_state="VALIDATED",
                metadata={},
            )
