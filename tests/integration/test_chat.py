from __future__ import annotations

from typing import Any

import httpx

from rag_assistant.core.errors import LLMUnavailableError
from rag_assistant.llm.prompts import NO_CONTEXT_ANSWER
from tests.integration.test_documents import upload
from tests.support.pdf_factory import HANDBOOK, PRODUCT_MANUAL


async def _seed(client: httpx.AsyncClient) -> tuple[dict[str, Any], dict[str, Any]]:
    handbook = (await upload(client, HANDBOOK, "handbook.pdf")).json()
    manual = (await upload(client, PRODUCT_MANUAL, "inverter-manual.pdf")).json()
    return handbook, manual


class TestSearch:
    async def test_ranks_the_relevant_passage_first(self, client):
        handbook, _ = await _seed(client)
        response = await client.post("/api/v1/search", json={"query": "how many vacation days"})
        results = response.json()["results"]
        assert results
        top = results[0]
        assert top["document_id"] == handbook["id"]
        assert top["page"] == 1
        assert "25 vacation days" in top["text"]
        assert [r["number"] for r in results] == list(range(1, len(results) + 1))
        similarities = [r["similarity"] for r in results]
        assert similarities == sorted(similarities, reverse=True)

    async def test_restricts_to_selected_documents(self, client):
        _, manual = await _seed(client)
        response = await client.post(
            "/api/v1/search",
            json={"query": "vacation days", "document_ids": [manual["id"]], "top_k": 10},
        )
        assert {r["document_id"] for r in response.json()["results"]} <= {manual["id"]}

    async def test_unrelated_query_returns_nothing(self, client):
        await _seed(client)
        response = await client.post("/api/v1/search", json={"query": "zebra migration patterns"})
        assert response.json()["results"] == []

    async def test_validates_input(self, client):
        assert (await client.post("/api/v1/search", json={"query": "   "})).status_code == 422
        assert (
            await client.post("/api/v1/search", json={"query": "x", "top_k": 50})
        ).status_code == 422


class TestChat:
    async def test_answers_with_cited_sources(self, client, chat_model):
        await _seed(client)
        response = await client.post(
            "/api/v1/chat", json={"question": "What is error code E17 on the inverter?"}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["grounded"] is True
        assert "[1]" in body["answer"]
        cited = [s for s in body["sources"] if s["cited"]]
        assert len(cited) == 1
        assert cited[0]["filename"] == "inverter-manual.pdf"
        assert cited[0]["page"] == 2

        # The model received the system prompt plus numbered, attributed context.
        prompt = chat_model.calls[-1][-1].content
        assert "(inverter-manual.pdf, page 2)" in prompt
        assert prompt.endswith("Question: What is error code E17 on the inverter?")

    async def test_does_not_call_the_model_without_relevant_context(self, client, chat_model):
        await _seed(client)
        response = await client.post("/api/v1/chat", json={"question": "zebra migration patterns"})
        body = response.json()
        assert body == {**body, "grounded": False, "answer": NO_CONTEXT_ANSWER, "sources": []}
        assert chat_model.calls == []

    async def test_conversation_memory_is_sent_to_the_model(self, client, chat_model):
        await _seed(client)
        first = (
            await client.post("/api/v1/chat", json={"question": "vacation days per year"})
        ).json()
        second = await client.post(
            "/api/v1/chat",
            json={
                "question": "can unused vacation days be carried over",
                "conversation_id": first["conversation_id"],
            },
        )
        assert second.json()["conversation_id"] == first["conversation_id"]
        roles = [m.role for m in chat_model.calls[-1]]
        assert roles == ["system", "user", "assistant", "user"]
        assert chat_model.calls[-1][1].content == "vacation days per year"
        assert chat_model.calls[-1][2].content == first["answer"]

    async def test_conversation_history_endpoints(self, client):
        await _seed(client)
        answer = (
            await client.post("/api/v1/chat", json={"question": "remote work allowance"})
        ).json()
        conversation_id = answer["conversation_id"]

        listing = (await client.get("/api/v1/conversations")).json()
        assert listing["total"] == 1
        assert listing["items"][0]["title"] == "remote work allowance"

        detail = (await client.get(f"/api/v1/conversations/{conversation_id}")).json()
        assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
        assert detail["messages"][1]["sources"] == answer["sources"]

        assert (await client.delete(f"/api/v1/conversations/{conversation_id}")).status_code == 204
        assert (await client.get(f"/api/v1/conversations/{conversation_id}")).status_code == 404
        assert (await client.delete(f"/api/v1/conversations/{conversation_id}")).status_code == 404

    async def test_sources_survive_document_deletion(self, client):
        handbook, _ = await _seed(client)
        answer = (await client.post("/api/v1/chat", json={"question": "vacation days"})).json()
        await client.delete(f"/api/v1/documents/{handbook['id']}")
        detail = (await client.get(f"/api/v1/conversations/{answer['conversation_id']}")).json()
        assert detail["messages"][1]["sources"]

    async def test_unknown_conversation(self, client):
        response = await client.post(
            "/api/v1/chat",
            json={"question": "x", "conversation_id": "00000000-0000-0000-0000-000000000000"},
        )
        assert response.status_code == 404

    async def test_llm_outage_returns_503_and_saves_nothing(self, client, app, restore_state):
        await _seed(client)

        class DownModel:
            async def complete(self, messages):
                raise LLMUnavailableError("Language model service is unavailable")

        app.state.chat_model = DownModel()
        response = await client.post("/api/v1/chat", json={"question": "vacation days"})
        assert response.status_code == 503
        assert response.json()["code"] == "llm_unavailable"
        assert (await client.get("/api/v1/conversations")).json()["total"] == 0
