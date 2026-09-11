"""Application layer: use-case orchestration and ports.

`ports/` defines abstract interfaces the domain/application layer
depends on (e.g. FrameSource, HandLandmarkExtractor, SignRecognizer,
TranslationEngine, SpeechSynthesizer). `services/` composes domain
logic and ports into concrete use cases. No FastAPI/React/MediaPipe
imports here - only abstractions and orchestration.
"""
