"""Integration tests for the /health endpoint.

This is Stage 1's real, working vertical slice: an actual FastAPI
process, configured through Settings, tested end-to-end through
FastAPI's TestClient (no mocks of our own code).
"""

import pytest
from fastapi.testclient import TestClient

from asl_translator.api.main import create_app


@pytest.fixture
def client() -> TestClient:
    """A TestClient wrapping a freshly constructed app instance."""

    return TestClient(create_app())


def test_health_returns_200(client: TestClient) -> None:
    """The endpoint responds successfully."""

    response = client.get("/health")
    assert response.status_code == 200


def test_health_reports_ok_status(client: TestClient) -> None:
    """The response body reports status 'ok'."""

    response = client.get("/health")
    body = response.json()
    assert body["status"] == "ok"


def test_health_reports_configured_app_name(client: TestClient) -> None:
    """The response reflects the configured app name, not a hardcoded string."""

    response = client.get("/health")
    body = response.json()
    assert body["app_name"] == "ASL Translator API"


def test_health_response_matches_schema(client: TestClient) -> None:
    """All required HealthResponse fields are present in the body."""

    response = client.get("/health")
    body = response.json()
    assert set(body.keys()) == {"status", "app_name", "environment", "version"}


def test_unknown_route_returns_404(client: TestClient) -> None:
    """A nonexistent route fails cleanly rather than crashing the app.

    This is the Stage 1 edge-case/invalid-input coverage the project's
    testing rules require - even though there is only one real route,
    a request to an undefined one must be handled gracefully.
    """

    response = client.get("/this-route-does-not-exist")
    assert response.status_code == 404
