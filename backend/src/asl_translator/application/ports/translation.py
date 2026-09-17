"""Port for sign-sequence to natural language text translation.

Decoupled from NLP/translation runtimes (rule-based, statistical, neural, or LLM).
Accepts an immutable SignSequence and returns a typed TranslationResult.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from asl_translator.domain.translation.models import SignSequence, TranslationResult


@runtime_checkable
class TranslationPort(Protocol):
    """Abstract port for sign-sequence to natural language text translation."""

    def translate(self, sequence: SignSequence) -> TranslationResult:
        """Translate a validated SignSequence into natural language text.

        Args:
            sequence: Validated immutable SignSequence.

        Returns:
            Typed TranslationResult containing translated text, validation state,
            latency, and engine metadata.

        Raises:
            TranslationError: If translation processing fails.
            SignerSequestrationError: If sequence belongs to a sealed signer.
            InvalidTranslationInputError: If sequence is malformed.
        """
        ...


__all__ = ["TranslationPort"]
