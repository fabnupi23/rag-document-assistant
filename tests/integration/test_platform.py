from __future__ import annotations

import httpx
from pydantic import SecretStr

from tests.integration.test_documents import upload
from tests.support.pdf_factory import HANDBOOK


async def test_health_reports_components(client):
    await upload(client, HANDBOOK)
    response = await client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["llm"] == "fake"
    assert body["indexed_chunks"] >= 3


async def test_health_is_503_without_database(client, app, restore_state):
    class BrokenEngine:
        def connect(self):
            raise ConnectionRefusedError("db down")

    app.state.engine = BrokenEngine()
    response = await client.get("/health")
    assert response.status_code == 503
    assert response.json()["database"] == "unavailable"
    assert "db down" not in response.text


async def test_health_is_degraded_when_ollama_models_are_missing(client, app):
    class MissingModel:
        async def check(self):
            return {"llm": "model_missing", "embeddings": "ok"}

    saved = app.state.llm_health
    app.state.llm_health = MissingModel()
    try:
        body = (await client.get("/health")).json()
    finally:
        app.state.llm_health = saved
    assert body["status"] == "degraded"
    assert body["llm"] == "model_missing"


async def test_request_id_and_security_headers(client):
    response = await client.get("/health", headers={"X-Request-ID": "trace-42"})
    assert response.headers["X-Request-ID"] == "trace-42"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    generated = await client.get("/health", headers={"X-Request-ID": "x" * 100})
    assert len(generated.headers["X-Request-ID"]) == 32


async def test_api_key_is_enforced_when_configured(client, app):
    settings = app.state.settings
    settings.api_key = SecretStr("a-very-long-test-api-key")
    try:
        missing = await client.get("/api/v1/documents")
        wrong = await client.get("/api/v1/documents", headers={"X-API-Key": "nope"})
        right = await client.get(
            "/api/v1/documents", headers={"X-API-Key": "a-very-long-test-api-key"}
        )
        health = await client.get("/health")
    finally:
        settings.api_key = None
    assert missing.status_code == 401
    assert wrong.status_code == 401
    assert right.status_code == 200
    assert health.status_code == 200  # health stays public for orchestrators


async def test_unexpected_errors_are_not_leaked(app):
    async def explode():
        raise RuntimeError("secret internals: postgres://user:pw@db")

    app.add_api_route("/__boom", explode)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        response = await c.get("/__boom")
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error", "code": "internal_error"}


async def test_openapi_documents_the_api(client):
    spec = (await client.get("/openapi.json")).json()
    for path in ("/api/v1/documents", "/api/v1/search", "/api/v1/chat", "/api/v1/conversations"):
        assert path in spec["paths"]
