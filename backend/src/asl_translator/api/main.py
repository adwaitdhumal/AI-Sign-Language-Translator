"""FastAPI application factory.

Stage 1 added app wiring, configuration, CORS, and the health route.
Stage 2 adds the minimal vision-benchmark WebSocket endpoint (Part 8) -
still no recognition, translation, or speech functionality; see
docs/PROJECT_MASTER.md for the staged roadmap.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from asl_translator.api.routes.health import router as health_router
from asl_translator.api.websocket.live import router as live_router
from asl_translator.api.websocket.recognition import router as recognition_router
from asl_translator.api.websocket.vision_benchmark import router as vision_benchmark_router
from asl_translator.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application startup/shutdown hook."""
    yield


def create_app() -> FastAPI:
    """Build and configure the FastAPI application instance.

    Using a factory (rather than a module-level `app = FastAPI()`)
    keeps configuration explicit and makes the app easy to construct
    fresh in tests with overridden settings.
    """

    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS is restricted to configured origins - never a wildcard by
    # default, per the project's security requirements.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router)
    app.include_router(vision_benchmark_router)
    app.include_router(recognition_router)
    app.include_router(live_router)

    return app


app = create_app()
