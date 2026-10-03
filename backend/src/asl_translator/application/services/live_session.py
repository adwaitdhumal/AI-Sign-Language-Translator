"""Application-level live translation session service for Stage 5.1.

Coordinates feature extraction, sign classification, Stage 4 temporal decoding,
sign segmentation, and rule-based translation for an isolated, real-time client session.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from asl_translator.application.errors import InvalidSessionStateError
from asl_translator.application.ports.recognition import FeatureExtractorPort, SignClassifierPort
from asl_translator.application.ports.translation import TranslationPort
from asl_translator.domain.recognition.models import SignPrediction
from asl_translator.domain.temporal.models import (
    SignerSplitDefinition,
    TemporalFrameState,
    TemporalSignPrediction,
)
from asl_translator.domain.translation.decoder import (
    TemporalDecoder,
    TemporalDecoderConfig,
)
from asl_translator.domain.translation.errors import SignerSequestrationError
from asl_translator.domain.translation.models import (
    DecodedSign,
    SignSequence,
    TemporalPredictionPacket,
    TranslationResult,
)
from asl_translator.domain.translation.segmenter import (
    SignSegmenter,
    SignSegmenterConfig,
)
from asl_translator.domain.vision.models import NormalizedHand
from asl_translator.infrastructure.ml.geometric_feature_extractor import GeometricFeatureExtractor
from asl_translator.infrastructure.translation.rule_based_adapter import (
    RuleBasedTranslationAdapter,
)


@dataclass(frozen=True, slots=True)
class SessionFrameResult:
    """Structured result returned by LiveTranslationSession for each processed frame.

    Attributes:
        session_id: Unique identifier of the originating session.
        frame_index: Monotonic frame counter within this session.
        state: Segmenter state ('IDLE', 'ACTIVATING', 'SIGN_ACTIVE', 'TRANSITIONING').
        prediction: Frame-level sign prediction, or None if no hand detected.
        decoded_sign: Newly finalized sign emitted on boundary completion, or None.
        translated_text: Current cumulative natural language translated string.
        is_partial: True if the translation is an in-progress partial utterance.
        validation_state: Translation validation state ('VALIDATED', 'FALLBACK', 'UNVALIDATED').
        recent_signs: Tuple of sign labels accumulated in the current sequence.
    """

    session_id: str
    frame_index: int
    state: str
    prediction: SignPrediction | None
    decoded_sign: DecodedSign | None
    translated_text: str
    is_partial: bool
    validation_state: str
    recent_signs: tuple[str, ...]


class LiveTranslationSession:
    """Isolated, real-time translation session managing per-client temporal state."""

    def __init__(
        self,
        classifier: SignClassifierPort,
        feature_extractor: FeatureExtractorPort | None = None,
        translation_adapter: TranslationPort | None = None,
        decoder_config: TemporalDecoderConfig | None = None,
        segmenter_config: SignSegmenterConfig | None = None,
        session_id: str | None = None,
        signer_id: str | None = "LIVE_SIGNER",
    ) -> None:
        signer_id_clean = signer_id or "LIVE_SIGNER"
        if SignerSplitDefinition().is_signer_sealed(signer_id_clean):
            raise SignerSequestrationError(
                f"Cannot initialize live session for sequestered signer '{signer_id_clean}'"
            )

        self._session_id: str = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        self._signer_id: str = signer_id_clean
        self._classifier: SignClassifierPort = classifier
        self._feature_extractor: FeatureExtractorPort = (
            feature_extractor if feature_extractor is not None else GeometricFeatureExtractor()
        )
        self._decoder: TemporalDecoder = TemporalDecoder(config=decoder_config)
        self._segmenter: SignSegmenter = SignSegmenter(
            config=segmenter_config,
            decoder=self._decoder,
        )
        self._translation_adapter: TranslationPort = (
            translation_adapter
            if translation_adapter is not None
            else RuleBasedTranslationAdapter()
        )

        self._frame_counter: int = 0
        self._last_timestamp_ns: int | None = None
        self._accumulated_signs: list[DecodedSign] = []
        self._current_sequence_id: str = f"seq_{uuid.uuid4().hex[:12]}"
        self._is_closed: bool = False

        self._current_translation: TranslationResult = self._compute_empty_translation()

    @property
    def session_id(self) -> str:
        """Unique identifier of this session."""
        return self._session_id

    @property
    def signer_id(self) -> str:
        """Active signer identifier associated with this session."""
        return self._signer_id

    @property
    def is_closed(self) -> bool:
        """True if the session has been terminated."""
        return self._is_closed

    @property
    def current_translation(self) -> TranslationResult:
        """Current translation result of accumulated signs."""
        return self._current_translation

    @property
    def accumulated_signs(self) -> tuple[DecodedSign, ...]:
        """Immutable tuple of decoded signs accumulated in current utterance."""
        return tuple(self._accumulated_signs)

    def _compute_empty_translation(self) -> TranslationResult:
        empty_seq = SignSequence(
            sequence_id=self._current_sequence_id,
            signer_id=self._signer_id,
            signs=(),
            is_final=False,
        )
        return self._translation_adapter.translate(empty_seq)

    def process_landmarks(
        self,
        hands: Sequence[NormalizedHand] | None,
        client_timestamp_ms: int | None = None,
    ) -> SessionFrameResult:
        """Process a frame of normalized hand landmarks through the full real-time pipeline.

        Args:
            hands: Detected normalized hands in this frame, or None/empty if absent.
            client_timestamp_ms: Client-side monotonic timestamp in milliseconds.

        Returns:
            SessionFrameResult containing frame state, prediction, and translation.

        Raises:
            InvalidSessionStateError: If the session has already been closed.
        """
        if self._is_closed:
            raise InvalidSessionStateError(f"Session '{self._session_id}' is closed.")

        self._frame_counter += 1

        # Monotonic timestamp generation in nanoseconds
        t_ns = (
            client_timestamp_ms * 1_000_000
            if client_timestamp_ms is not None
            else time.time_ns()
        )

        if self._last_timestamp_ns is not None and t_ns <= self._last_timestamp_ns:
            t_ns = self._last_timestamp_ns + 1_000_000

        delta_ms = (
            0.0
            if self._last_timestamp_ns is None
            else max(0.0, (t_ns - self._last_timestamp_ns) / 1_000_000.0)
        )
        self._last_timestamp_ns = t_ns

        # 1. Feature extraction & classification
        pred: SignPrediction | None = None
        temporal_pred: TemporalSignPrediction | None = None

        if hands and len(hands) > 0:
            features = self._feature_extractor.extract_features(hands[0])
            pred = self._classifier.classify(features)

            if pred.is_confident:
                frame_state = TemporalFrameState.VALID
                temporal_pred = TemporalSignPrediction(
                    predicted_label=pred.label,
                    window_id=f"win_{self._session_id}_{self._frame_counter}",
                    signer_id=self._signer_id,
                    session_id=self._session_id,
                    sequence_id=self._current_sequence_id,
                    start_frame=self._frame_counter,
                    end_frame=self._frame_counter,
                    start_timestamp_ns=t_ns,
                    end_timestamp_ns=t_ns,
                    temporal_span_ms=delta_ms,
                    feature_schema_version="4.0.0",
                    confidence=pred.confidence,
                    probabilities=pred.top_probabilities,
                )
            else:
                frame_state = TemporalFrameState.LOW_CONFIDENCE
        else:
            frame_state = TemporalFrameState.NO_HAND_DETECTED

        # 2. Build temporal prediction packet
        packet = TemporalPredictionPacket(
            packet_id=f"pkt_{self._session_id}_{self._frame_counter}",
            frame_index=self._frame_counter,
            timestamp_ns=t_ns,
            delta_time_ms=delta_ms,
            state=frame_state,
            prediction=temporal_pred,
        )

        # 3. Temporal stabilization
        stabilized_frame = self._decoder.decode(packet)

        # 4. Sign segmentation
        decoded_sign = self._segmenter.process_frame(stabilized_frame)

        # 5. Translation update on sign boundary completion
        if decoded_sign is not None:
            self._accumulated_signs.append(decoded_sign)
            sign_seq = SignSequence(
                sequence_id=self._current_sequence_id,
                signer_id=self._signer_id,
                signs=tuple(self._accumulated_signs),
                is_final=False,
            )
            self._current_translation = self._translation_adapter.translate(sign_seq)

        return SessionFrameResult(
            session_id=self._session_id,
            frame_index=self._frame_counter,
            state=self._segmenter.state.value,
            prediction=pred,
            decoded_sign=decoded_sign,
            translated_text=self._current_translation.text,
            is_partial=self._current_translation.is_partial,
            validation_state=self._current_translation.validation_state,
            recent_signs=tuple(s.label for s in self._accumulated_signs),
        )

    def reset(self) -> None:
        """Reset all temporal, segmentation, and accumulated sequence state for this session."""
        self._decoder.reset()
        self._segmenter.reset()
        self._accumulated_signs.clear()
        self._current_sequence_id = f"seq_{uuid.uuid4().hex[:12]}"
        self._frame_counter = 0
        self._last_timestamp_ns = None
        self._current_translation = self._compute_empty_translation()

    def close(self) -> None:
        """Terminate the session and release internal state buffers."""
        self._is_closed = True
        self.reset()


__all__ = [
    "LiveTranslationSession",
    "SessionFrameResult",
]
