"""Rule-based translation adapter for Stage 4 M5 deterministic baseline.

Implements TranslationPort for deterministic fingerspelling sequence assembly,
word reconstruction, and lexical dictionary verification.
Zero dependencies on external APIs, network connections, or LLMs.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from typing import Final

from asl_translator.application.ports.translation import TranslationPort
from asl_translator.domain.temporal.models import SignerSplitDefinition
from asl_translator.domain.translation.errors import (
    InvalidTranslationInputError,
    SignerSequestrationError,
    UnsupportedVocabularyError,
)
from asl_translator.domain.translation.models import (
    APPROVED_SIGN_VOCABULARY,
    SignSequence,
    TranslationResult,
)

# Standard baseline lexicon of common fingerspelled words
DEFAULT_LEXICON: Final[frozenset[str]] = frozenset(
    (
        "HELLO",
        "WORLD",
        "CAT",
        "DOG",
        "YES",
        "NO",
        "PLEASE",
        "THANK",
        "YOU",
        "NAME",
        "GOOD",
        "HELP",
        "ASL",
        "SIGN",
        "TEST",
        "DAY",
        "NIGHT",
        "FINE",
        "CAR",
        "BOOK",
    )
)


DEFAULT_ENGINE_NAME: Final[str] = "rule_based"


class RuleBasedTranslationAdapter(TranslationPort):
    """Deterministic rule-based translation adapter for fingerspelled ASL sequences."""

    def __init__(
        self,
        lexicon: Sequence[str] | frozenset[str] | None = None,
        engine_name: str = DEFAULT_ENGINE_NAME,
    ) -> None:
        if lexicon is None:
            self._lexicon = DEFAULT_LEXICON
        else:
            self._lexicon = frozenset(w.strip().upper() for w in lexicon if w.strip())
        self._engine_name = engine_name

    @property
    def engine_name(self) -> str:
        """Name of the translation engine."""
        return self._engine_name

    @property
    def lexicon(self) -> frozenset[str]:
        """Current recognized lexicon."""
        return self._lexicon

    def translate(self, sequence: SignSequence) -> TranslationResult:
        """Deterministically assemble and translate a SignSequence into text.

        Args:
            sequence: Validated immutable SignSequence.

        Returns:
            Immutable TranslationResult with explicit validation_state and metadata.

        Raises:
            SignerSequestrationError: If sequence belongs to a sequestered signer.
            InvalidTranslationInputError: If sequence input is invalid.
            UnsupportedVocabularyError: If signs contain unsupported tokens.
        """
        start_ns = time.perf_counter_ns()

        if not isinstance(sequence, SignSequence):
            raise InvalidTranslationInputError(
                f"Expected SignSequence instance, got {type(sequence).__name__}"
            )

        # Deterministic domain-level Signer D sequestration invariant check
        if SignerSplitDefinition().is_signer_sealed(sequence.signer_id):
            raise SignerSequestrationError(
                f"Cannot translate sequence for sequestered signer '{sequence.signer_id}'"
            )

        # Handle empty sign sequence
        if not sequence.signs:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            return TranslationResult(
                translation_id=f"trans_{uuid.uuid4().hex[:12]}",
                sequence_id=sequence.sequence_id,
                text="",
                is_partial=not sequence.is_final,
                engine_name=self._engine_name,
                latency_ms=max(0.0, elapsed_ms),
                validation_state="VALIDATED",
                metadata={
                    "strategy": "empty_sequence",
                    "token_count": "0",
                    "word_count": "0",
                    "signer_id": sequence.signer_id,
                },
            )

        # Validate tokens against approved vocabulary and assemble into words
        words: list[list[str]] = [[]]
        for sign in sequence.signs:
            token = sign.label
            if token not in APPROVED_SIGN_VOCABULARY:
                raise UnsupportedVocabularyError(
                    f"Sign token '{token}' not recognized in approved vocabulary"
                )

            if token == "SPACE":
                if words[-1]:  # Only add new word bucket if current word is not empty
                    words.append([])
            else:
                words[-1].append(token)

        # Remove trailing empty word if sequence ended with SPACE
        if words and not words[-1]:
            words.pop()

        # Reconstruct word strings
        word_strings = ["".join(w) for w in words if w]
        full_text = " ".join(word_strings)

        # Evaluate validation state against lexicon
        if not word_strings:
            validation_state = "VALIDATED"
            strategy = "space_only"
            matched_count = 0
            fallback_count = 0
        else:
            matched_count = sum(1 for w in word_strings if w in self._lexicon)
            fallback_count = len(word_strings) - matched_count

            if fallback_count == 0:
                validation_state = "VALIDATED"
                strategy = "lexicon_matched"
            else:
                validation_state = "FALLBACK"
                strategy = "direct_character_assembly"

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        return TranslationResult(
            translation_id=f"trans_{uuid.uuid4().hex[:12]}",
            sequence_id=sequence.sequence_id,
            text=full_text,
            is_partial=not sequence.is_final,
            engine_name=self._engine_name,
            latency_ms=max(0.0, elapsed_ms),
            validation_state=validation_state,
            metadata={
                "strategy": strategy,
                "token_count": str(len(sequence.signs)),
                "word_count": str(len(word_strings)),
                "matched_words": str(matched_count),
                "fallback_words": str(fallback_count),
                "signer_id": sequence.signer_id,
            },
        )


__all__ = ["DEFAULT_LEXICON", "RuleBasedTranslationAdapter"]
__all__ = ["DEFAULT_ENGINE_NAME", "DEFAULT_LEXICON", "RuleBasedTranslationAdapter"]
