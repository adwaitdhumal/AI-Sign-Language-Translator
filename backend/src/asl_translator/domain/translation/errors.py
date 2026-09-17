"""Domain error hierarchy for Stage 4 M5 translation and sequence assembly.

Pure standard-library exception classes following hexagonal architecture.
"""

from __future__ import annotations

from asl_translator.domain.temporal.errors import SignerSequestrationError


class TranslationDomainError(Exception):
    """Base exception for all domain-level translation and sequence errors."""


class InvalidPacketError(TranslationDomainError):
    """Raised when a TemporalPredictionPacket violates structural or semantic rules."""


class InvalidPacketOrderingError(InvalidPacketError):
    """Raised when incoming packets violate monotonic frame or timestamp progression."""


class InvalidStatePredictionError(InvalidPacketError):
    """Raised when packet frame state is inconsistent with prediction payload."""


class InvalidSignError(TranslationDomainError):
    """Raised when a DecodedSign violates domain invariants or vocabulary rules."""


class InvalidSignSequenceError(TranslationDomainError):
    """Raised when a SignSequence violates temporal ordering, contains overlaps,
    or fails validation.
    """


class TranslationError(TranslationDomainError):
    """Base exception for translation processing errors."""


class InvalidTranslationInputError(TranslationError):
    """Raised when input provided to a translation port or adapter is invalid."""


class UnsupportedVocabularyError(TranslationError):
    """Raised when a sign token or character is outside the approved project vocabulary."""


class MalformedTranslationResultError(TranslationError):
    """Raised when a translation result violates domain output constraints."""


__all__ = [
    "TranslationDomainError",
    "InvalidPacketError",
    "InvalidPacketOrderingError",
    "InvalidStatePredictionError",
    "InvalidSignError",
    "InvalidSignSequenceError",
    "SignerSequestrationError",
    "TranslationError",
    "InvalidTranslationInputError",
    "UnsupportedVocabularyError",
    "MalformedTranslationResultError",
]
