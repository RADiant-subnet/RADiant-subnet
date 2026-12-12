"""Unit tests for interactive FastAPI documentation endpoints (`/docs`, `/redoc`, `/openapi.json`)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api import server


def test_swagger_ui_redoc_and_openapi_enabled() -> None:
    server.reset_rate_limiter()
    client = TestClient(server.app)

    docs_resp = client.get("/docs")
    assert docs_resp.status_code == 200
    assert "text/html" in docs_resp.headers.get("content-type", "")
    assert "swagger-ui" in docs_resp.text.lower()

    redoc_resp = client.get("/redoc")
    assert redoc_resp.status_code == 200
    assert "text/html" in redoc_resp.headers.get("content-type", "")
    assert "redoc" in redoc_resp.text.lower()

    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    spec = openapi_resp.json()
    assert spec["info"]["title"] == "RADiant API"
    assert "/health" in spec["paths"]
