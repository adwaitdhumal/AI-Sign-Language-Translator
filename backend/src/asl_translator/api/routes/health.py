"""Health check route.

Stage 1 contains no recognition/ML/camera functionality, so this is
intentionally the only route: a real, working vertical slice proving
the FastAPI app boots, is configured, and is testable end-to-end.
"""

from typing import Annotated

from fastapi import APIRouter, Depends

from asl_translator import __version__
from asl_translator.api.schemas.health import HealthResponse
from asl_translator.config import Settings, get_settings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def get_health(
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    """Report that the API process is up and how it is configured."""

    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.environment,
        version=__version__,
    )
