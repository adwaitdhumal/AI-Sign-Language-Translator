"""WebSocket endpoints.

vision_benchmark.py (Stage 2) is intentionally minimal - see its
module docstring. Recognition/translation/speech streaming protocols
are later-stage work.
"""

from asl_translator.api.websocket.vision_benchmark import router as vision_benchmark_router

__all__ = ["vision_benchmark_router"]
