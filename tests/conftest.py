"""Shared fixtures: a migrated test database, an isolated vector index and an app instance.

The test database URL comes from RAG_TEST_DATABASE_URL (environment or .env) and its name must
end in ``_test`` because its schema is dropped and recreated on every run.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest
from dotenv import dotenv_values
from fastapi import FastAPI
from sqlalchemy import text

from rag_assistant.core.config import Settings
from rag_assistant.llm.factory import Providers
from rag_assistant.llm.fake import ExtractiveChatModel, FakeHealth, HashingEmbedder
from rag_assistant.main import create_app

ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_DIM = 256


def _test_database_url() -> str:
    url = os.environ.get("RAG_TEST_DATABASE_URL") or dotenv_values(ROOT / ".env").get(
        "RAG_TEST_DATABASE_URL"
    )
    if not url:
        pytest.exit("RAG_TEST_DATABASE_URL is not set (see .env.example)", returncode=2)
    if not url.rsplit("/", 1)[-1].split("?")[0].endswith("_test"):
        pytest.exit("Refusing to run: the test database name must end in '_test'", returncode=2)
    return url


@pytest.fixture(scope="session")
def database_url() -> str:
    return _test_database_url()


@pytest.fixture(scope="session")
def migrated(database_url: str) -> None:
    env = {**os.environ, "RAG_DATABASE_URL": database_url}
    for args in (["downgrade", "base"], ["upgrade", "head"]):
        subprocess.run(  # noqa: S603 - fixed argv, no user input
            [sys.executable, "-m", "alembic", *args],
            cwd=ROOT,
            env=env,
            check=True,
            capture_output=True,
        )


@pytest.fixture(scope="session")
def settings(database_url: str, tmp_path_factory: pytest.TempPathFactory) -> Settings:
    return Settings(
        _env_file=None,
        database_url=database_url,
        environment="test",
        data_dir=tmp_path_factory.mktemp("rag-data"),
        llm_provider="fake",
        embedding_dim=EMBEDDING_DIM,
        chunk_size=400,
        chunk_overlap=60,
        min_similarity=0.2,
        log_json=False,
        log_level="WARNING",
    )


@pytest.fixture(scope="session")
def chat_model() -> ExtractiveChatModel:
    return ExtractiveChatModel()


@pytest.fixture(scope="session")
async def app(
    settings: Settings, migrated: None, chat_model: ExtractiveChatModel
) -> AsyncIterator[FastAPI]:
    providers = Providers(
        embedder=HashingEmbedder(EMBEDDING_DIM), chat_model=chat_model, health=FakeHealth()
    )
    application = create_app(settings, providers)
    async with application.router.lifespan_context(application):
        yield application


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        yield c


@pytest.fixture(autouse=True)
async def _clean_state(request: pytest.FixtureRequest) -> AsyncIterator[None]:
    if "app" not in request.fixturenames:
        yield
        return
    application: FastAPI = request.getfixturevalue("app")
    async with application.state.engine.begin() as conn:
        await conn.execute(text("TRUNCATE documents, chunks, conversations, messages CASCADE"))
    await application.state.store.clear()
    request.getfixturevalue("chat_model").calls.clear()
    yield


@pytest.fixture
def restore_state(app: FastAPI) -> Iterator[None]:
    """Restores app.state attributes a test swaps out (Starlette's State is not
    monkeypatch-friendly)."""
    saved = {name: getattr(app.state, name) for name in ("chat_model", "embedder", "engine")}
    yield
    for name, value in saved.items():
        setattr(app.state, name, value)
