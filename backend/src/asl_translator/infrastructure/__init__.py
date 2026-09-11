"""Infrastructure layer: concrete adapters implementing application ports.

Subpackages map 1:1 to external concerns (vision, ml, speech,
persistence). This is the only layer allowed to import third-party
libraries like MediaPipe, OpenCV, or a TTS SDK.
"""
