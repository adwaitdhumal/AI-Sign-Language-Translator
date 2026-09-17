"""Unit tests for Stage 4 M5 RuleBasedTranslationAdapter.

Verifies:
- TranslationPort interface conformance
- Deterministic fingerspelling sequence assembly
- Word reconstruction with SPACE token delimiter
- Lexicon matching (VALIDATED vs FALLBACK)
- Repeated-letter handling (e.g. 'HELLO')
- Partial vs final sequence behavior
- Provenance metadata and latency_ms population
- Absence of generic confidence score
"""

from __future__ import annotations

import pytest

from asl_translator.application.ports.translation import TranslationPort
from asl_translator.domain.translation.errors import (
    InvalidTranslationInputError,
)
from asl_translator.domain.translation.models import DecodedSign, SignSequence
from asl_translator.infrastructure.translation.rule_based_adapter import (
    RuleBasedTranslationAdapter,
)


def _make_sign(label: str, frame_offset: int) -> DecodedSign:
    start_f = frame_offset * 5
    end_f = start_f + 4
    start_t = start_f * 33_333_333
    end_t = end_f * 33_333_333
    return DecodedSign(
        sign_id=f"sign_{label}_{frame_offset}",
        label=label,
        start_timestamp_ns=start_t,
        end_timestamp_ns=end_t,
        start_frame=start_f,
        end_frame=end_f,
        mean_probability=0.95,
        min_probability=0.90,
        frame_count=5,
        model_version="temporal_mlp_v1",
        schema_version="4.0.0",
    )


class TestRuleBasedTranslationAdapter:
    """Test suite for RuleBasedTranslationAdapter."""

    def test_translation_port_protocol_conformance(self) -> None:
        adapter = RuleBasedTranslationAdapter()
        assert isinstance(adapter, TranslationPort)

    def test_translate_known_lexicon_word(self) -> None:
        adapter = RuleBasedTranslationAdapter()
        signs = tuple(_make_sign(letter, i) for i, letter in enumerate(["H", "E", "L", "P"]))
        seq = SignSequence(
            sequence_id="seq_help",
            signer_id="A",
            signs=signs,
            is_final=True,
        )

        res = adapter.translate(seq)
        assert res.text == "HELP"
        assert res.sequence_id == "seq_help"
        assert res.is_partial is False
        assert res.validation_state == "VALIDATED"
        assert res.engine_name == "rule_based"
        assert res.latency_ms >= 0.0
        assert res.metadata["strategy"] == "lexicon_matched"
        assert res.metadata["token_count"] == "4"
        assert res.metadata["word_count"] == "1"
        assert isinstance(res.latency_ms, (int, float))
        assert not hasattr(res, "source_sequence")
        assert not hasattr(res, "latency_summary")
        assert not hasattr(res, "confidence")

    def test_translate_repeated_letters(self) -> None:
        adapter = RuleBasedTranslationAdapter()
        # 'H', 'E', 'L', 'L', 'O' -> repeated 'L' preserved!
        signs = tuple(_make_sign(letter, i) for i, letter in enumerate(["H", "E", "L", "L", "O"]))
        seq = SignSequence(
            sequence_id="seq_hello",
            signer_id="A",
            signs=signs,
            is_final=True,
        )

        res = adapter.translate(seq)
        assert res.text == "HELLO"
        assert res.validation_state == "VALIDATED"

    def test_translate_unknown_word_fallback(self) -> None:
        adapter = RuleBasedTranslationAdapter()
        # "XYZ" is not in default lexicon -> direct character assembly fallback
        signs = tuple(_make_sign(letter, i) for i, letter in enumerate(["X", "Y"]))
        seq = SignSequence(
            sequence_id="seq_xy",
            signer_id="A",
            signs=signs,
            is_final=True,
        )

        res = adapter.translate(seq)
        assert res.text == "XY"
        assert res.validation_state == "FALLBACK"
        assert res.metadata["strategy"] == "direct_character_assembly"
        assert res.metadata["fallback_words"] == "1"

    def test_translate_multi_word_with_space(self) -> None:
        adapter = RuleBasedTranslationAdapter()
        # "CAT", "SPACE", "DOG" -> "CAT DOG"
        tokens = ["C", "A", "T", "SPACE", "D", "O", "G"]
        signs = tuple(_make_sign(token, i) for i, token in enumerate(tokens))
        seq = SignSequence(
            sequence_id="seq_cat_dog",
            signer_id="A",
            signs=signs,
            is_final=True,
        )

        res = adapter.translate(seq)
        assert res.text == "CAT DOG"
        assert res.validation_state == "VALIDATED"
        assert res.metadata["word_count"] == "2"

    def test_translate_empty_sequence(self) -> None:
        adapter = RuleBasedTranslationAdapter()
        seq = SignSequence(
            sequence_id="seq_empty",
            signer_id="A",
            signs=(),
            is_final=False,
        )

        res = adapter.translate(seq)
        assert res.text == ""
        assert res.is_partial is True
        assert res.validation_state == "VALIDATED"
        assert res.metadata["token_count"] == "0"

    def test_partial_sequence_flag(self) -> None:
        adapter = RuleBasedTranslationAdapter()
        signs = tuple(_make_sign(letter, i) for i, letter in enumerate(["C", "A"]))
        seq = SignSequence(
            sequence_id="seq_partial",
            signer_id="A",
            signs=signs,
            is_final=False,  # Streaming partial hypothesis
        )

        res = adapter.translate(seq)
        assert res.is_partial is True
        assert res.text == "CA"

    def test_custom_lexicon_injection(self) -> None:
        custom_lex = ["CUSTOM", "ASL"]
        adapter = RuleBasedTranslationAdapter(lexicon=custom_lex)
        assert "CUSTOM" in adapter.lexicon
        assert "HELLO" not in adapter.lexicon

        signs = tuple(
            _make_sign(letter, i) for i, letter in enumerate(["C", "U", "S", "T", "O", "M"])
        )
        seq = SignSequence(
            sequence_id="seq_custom",
            signer_id="A",
            signs=signs,
            is_final=True,
        )
        res = adapter.translate(seq)
        assert res.text == "CUSTOM"
        assert res.validation_state == "VALIDATED"

    def test_invalid_input_type_rejected(self) -> None:
        adapter = RuleBasedTranslationAdapter()
        with pytest.raises(InvalidTranslationInputError, match="Expected SignSequence instance"):
            adapter.translate("invalid_string")  # type: ignore[arg-type]

    def test_translation_result_contract_adherence(self) -> None:
        """Explicitly verify all 12 contract requirements from Section 8 of Senior Lead review."""
        import dataclasses

        adapter = RuleBasedTranslationAdapter()
        signs = tuple(_make_sign(letter, i) for i, letter in enumerate(["C", "A", "T"]))
        seq_final = SignSequence(
            sequence_id="seq_contract_final",
            signer_id="B",
            signs=signs,
            is_final=True,
        )
        res_final = adapter.translate(seq_final)

        # 1. TranslationResult has sequence_id
        assert hasattr(res_final, "sequence_id")
        # 2. TranslationResult has engine_name
        assert hasattr(res_final, "engine_name")
        # 3. TranslationResult has scalar latency_ms
        assert hasattr(res_final, "latency_ms")
        assert isinstance(res_final.latency_ms, (int, float))
        assert not isinstance(res_final.latency_ms, dict)
        # 4. TranslationResult has metadata exactly once
        field_names = [f.name for f in dataclasses.fields(res_final)]
        assert field_names.count("metadata") == 1
        assert isinstance(res_final.metadata, dict)
        # 5. TranslationResult has no source_sequence
        assert not hasattr(res_final, "source_sequence")
        # 6. TranslationResult has no latency_summary
        assert not hasattr(res_final, "latency_summary")
        # 7. TranslationResult has no generic confidence
        assert not hasattr(res_final, "confidence")
        # 8. RuleBasedTranslationAdapter populates sequence_id correctly
        assert res_final.sequence_id == "seq_contract_final"
        # 9. RuleBasedTranslationAdapter populates engine_name correctly
        assert res_final.engine_name == "rule_based"
        # 10. latency_ms is numeric
        assert res_final.latency_ms >= 0.0
        # 11. provenance remains preserved
        assert res_final.metadata["signer_id"] == "B"
        assert res_final.metadata["token_count"] == "3"
        # 12. partial/final semantics remain correct
        assert res_final.is_partial is False

        seq_partial = SignSequence(
            sequence_id="seq_contract_partial",
            signer_id="B",
            signs=signs[:2],
            is_final=False,
        )
        res_partial = adapter.translate(seq_partial)
        assert res_partial.is_partial is True
        assert res_partial.sequence_id == "seq_contract_partial"
        assert res_partial.text == "CA"
