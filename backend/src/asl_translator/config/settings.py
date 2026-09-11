"""Application settings.

Uses pydantic-settings (the package Pydantic v2 split BaseSettings
into - it is no longer part of core `pydantic`). Values are read from
environment variables and, for local development, from a `.env` file
at the backend project root. See `.env.example` for the documented
variable list.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, validated application configuration.

    Every field has a safe local-development default so the app can
    boot without a `.env` file. Production deployments should override
    all of these via real environment variables (Stage 6 concern).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "ASL Translator API"
    environment: str = "development"
    debug: bool = True

    # CORS: comma-separated origins in the environment, e.g.
    # ASL_CORS_ORIGINS="http://localhost:5173,https://example.com"
    # Defaults to the local Vite dev server only - never "*" by default,
    # per the project's security rules (restrict CORS appropriately).
    cors_origins: list[str] | str = ["http://localhost:5173"]

    @field_validator("cors_origins", mode="after")
    @classmethod
    def _parse_cors_origins(cls, value: list[str] | str) -> list[str]:
        if isinstance(value, str):
            value = value.strip()
            if value.startswith("[") and value.endswith("]"):
                try:
                    import json

                    parsed = json.loads(value)
                    if isinstance(parsed, list):
                        return [str(item) for item in parsed]
                except Exception:
                    pass
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    host: str = "127.0.0.1"
    port: int = 8000

    # --- Stage 2: hand landmark detection ---
    # Never hard-coded elsewhere in the codebase - this is the single
    # place the model path is configured, per Stage 2's requirements.
    # No default file ships with the repo; the operator must download
    # a Hand Landmarker model bundle and point this at it (see
    # README.md's Stage 2 section for the exact download step).
    hand_landmarker_model_path: Path = Path("models/hand_landmarker.task")
    hand_landmarker_max_num_hands: int = 2
    hand_landmarker_min_detection_confidence: float = 0.5
    hand_landmarker_min_presence_confidence: float = 0.5
    hand_landmarker_min_tracking_confidence: float = 0.5


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance.

    Reading environment variables on every request would be wasteful;
    this mirrors the pattern FastAPI's own settings documentation
    recommends (a cached singleton behind a dependency-injectable
    getter).
    """

    return Settings()
