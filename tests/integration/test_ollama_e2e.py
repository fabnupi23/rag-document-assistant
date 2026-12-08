"""End-to-end test against a real local Ollama server (opt-in).

Run with: RAG_RUN_OLLAMA_TESTS=1 pytest -m ollama
Requires the configured models (llama3.2:3b, nomic-embed-text) to be pulled.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI

from rag_assistant.core.config import Settings
from rag_assistant.main import create_app
from tests.support.pdf_factory import HANDBOOK, PRODUCT_MANUAL, make_pdf

pytestmark = [
    pytest.mark.ollama,
    pytest.mark.skipif(
        os.environ.get("RAG_RUN_OLLAMA_TESTS") != "1",
        reason="set RAG_RUN_OLLAMA_TESTS=1 to run against a local Ollama server",
    ),
]


@pytest.fixture
async def ollama_client(
    settings: Settings, migrated: None, tmp_path
) -> AsyncIterator[httpx.AsyncClient]:
    real = settings.model_copy(
        update={
            "llm_provider": "ollama",
            "embedding_dim": 768,
            "chunk_size": 1000,
            "chunk_overlap": 150,
            "min_similarity": 0.5,
            "data_dir": tmp_path,
        }
    )
    application: FastAPI = create_app(real)
    async with application.router.lifespan_context(application):
        async with application.state.engine.begin() as conn:
            from sqlalchemy import text

            await conn.execute(text("TRUNCATE documents, chunks, conversations, messages CASCADE"))
        transport = httpx.ASGITransport(app=application)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver", timeout=300
        ) as client:
            yield client


async def test_real_models_answer_with_correct_citation(ollama_client):
    health = (await ollama_client.get("/health")).json()
    assert health["llm"] == "ok", health
    assert health["embeddings"] == "ok", health

    for name, pages in (("handbook.pdf", HANDBOOK), ("inverter-manual.pdf", PRODUCT_MANUAL)):
        response = await ollama_client.post(
            "/api/v1/documents", files={"file": (name, make_pdf(pages), "application/pdf")}
        )
        assert response.status_code == 201, response.text

    answer = (
        await ollama_client.post(
            "/api/v1/chat", json={"question": "How many vacation days do employees get per year?"}
        )
    ).json()
    print("\nQ: How many vacation days do employees get per year?\nA:", answer["answer"])
    assert answer["grounded"] is True
    assert "25" in answer["answer"]
    top = answer["sources"][0]
    assert (top["filename"], top["page"]) == ("handbook.pdf", 1)

    follow_up = (
        await ollama_client.post(
            "/api/v1/chat",
            json={
                "question": "Until when can unused ones be carried over?",
                "conversation_id": answer["conversation_id"],
            },
        )
    ).json()
    print("Q: Until when can unused ones be carried over?\nA:", follow_up["answer"])
    assert "march" in follow_up["answer"].lower()

    off_topic = (
        await ollama_client.post("/api/v1/chat", json={"question": "Who won the 1998 World Cup?"})
    ).json()
    print("Q: Who won the 1998 World Cup?\nA:", off_topic["answer"])
    assert off_topic["grounded"] is False
