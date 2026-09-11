"""Response schema for the health check endpoint."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Shape of the `/health` endpoint response."""

    status: str = Field(examples=["ok"])
    app_name: str = Field(examples=["ASL Translator API"])
    environment: str = Field(examples=["development"])
    version: str = Field(examples=["0.1.0"])
