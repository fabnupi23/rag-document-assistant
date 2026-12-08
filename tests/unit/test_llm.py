import json
import math

import httpx
import pytest
import respx

from rag_assistant.core.errors import LLMUnavailableError
from rag_assistant.llm.base import ChatMessage
from rag_assistant.llm.fake import ExtractiveChatModel, HashingEmbedder
from rag_assistant.llm.ollama import OllamaChatModel, OllamaClient, OllamaEmbedder, OllamaHealth
from rag_assistant.llm.prompts import (
    SYSTEM_PROMPT,
    ContextPassage,
    HistoryTurn,
    build_messages,
    cited_numbers,
)

BASE = "http://ollama.test"


@pytest.fixture
async def client():
    ollama = OllamaClient(BASE, timeout=5)
    yield ollama
    await ollama.aclose()


class TestOllamaEmbedder:
    @respx.mock
    async def test_batches_and_adds_nomic_prefixes(self, client):
        sent: list[list[str]] = []

        def reply(request: httpx.Request) -> httpx.Response:
            inputs = json.loads(request.content)["input"]
            sent.append(inputs)
            return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 0.3]] * len(inputs)})

        respx.post(f"{BASE}/api/embed").mock(side_effect=reply)
        embedder = OllamaEmbedder(client, "nomic-embed-text", dimension=3, batch_size=2)

        vectors = await embedder.embed_documents(["a", "b", "c"])
        query = await embedder.embed_query("question")

        assert len(vectors) == 3
        assert query == [0.1, 0.2, 0.3]
        assert sent == [
            ["search_document: a", "search_document: b"],
            ["search_document: c"],
            ["search_query: question"],
        ]

    @respx.mock
    async def test_other_models_get_no_prefix(self, client):
        route = respx.post(f"{BASE}/api/embed").mock(
            return_value=httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})
        )
        await OllamaEmbedder(client, "mxbai-embed-large", dimension=2).embed_query("hi")
        assert json.loads(route.calls[0].request.content)["input"] == ["hi"]

    @respx.mock
    async def test_rejects_wrong_dimension(self, client):
        respx.post(f"{BASE}/api/embed").mock(
            return_value=httpx.Response(200, json={"embeddings": [[1.0, 2.0]]})
        )
        with pytest.raises(LLMUnavailableError, match="RAG_EMBEDDING_DIM"):
            await OllamaEmbedder(client, "nomic-embed-text", dimension=768).embed_query("q")

    @respx.mock
    async def test_rejects_malformed_response(self, client):
        respx.post(f"{BASE}/api/embed").mock(return_value=httpx.Response(200, json={"x": 1}))
        with pytest.raises(LLMUnavailableError, match="invalid response"):
            await OllamaEmbedder(client, "m", dimension=2).embed_query("q")


class TestOllamaChat:
    @respx.mock
    async def test_sends_messages_without_streaming(self, client):
        route = respx.post(f"{BASE}/api/chat").mock(
            return_value=httpx.Response(200, json={"message": {"content": "  Answer [1]  "}})
        )
        model = OllamaChatModel(client, "llama3.2:3b", temperature=0.1)
        answer = await model.complete([ChatMessage("user", "Hi")])
        payload = json.loads(route.calls[0].request.content)
        assert answer == "Answer [1]"
        assert payload["stream"] is False
        assert payload["options"] == {"temperature": 0.1}
        assert payload["messages"] == [{"role": "user", "content": "Hi"}]

    @respx.mock
    async def test_http_errors_become_unavailable(self, client):
        respx.post(f"{BASE}/api/chat").mock(return_value=httpx.Response(404, json={}))
        with pytest.raises(LLMUnavailableError, match="HTTP 404"):
            await OllamaChatModel(client, "missing", 0.1).complete([ChatMessage("user", "x")])

    @respx.mock
    async def test_connection_errors_become_unavailable(self, client):
        respx.post(f"{BASE}/api/chat").mock(side_effect=httpx.ConnectError("refused"))
        with pytest.raises(LLMUnavailableError, match="unavailable"):
            await OllamaChatModel(client, "m", 0.1).complete([ChatMessage("user", "x")])

    @respx.mock
    async def test_invalid_payload(self, client):
        respx.post(f"{BASE}/api/chat").mock(return_value=httpx.Response(200, json={"message": {}}))
        with pytest.raises(LLMUnavailableError, match="invalid response"):
            await OllamaChatModel(client, "m", 0.1).complete([ChatMessage("user", "x")])


class TestOllamaHealth:
    @respx.mock
    async def test_reports_missing_models(self, client):
        respx.get(f"{BASE}/api/tags").mock(
            return_value=httpx.Response(200, json={"models": [{"name": "nomic-embed-text:latest"}]})
        )
        status = await OllamaHealth(client, "llama3.2:3b", "nomic-embed-text").check()
        assert status == {"llm": "model_missing", "embeddings": "ok"}

    @respx.mock
    async def test_reports_unreachable_server(self, client):
        respx.get(f"{BASE}/api/tags").mock(side_effect=httpx.ConnectError("refused"))
        status = await OllamaHealth(client, "a", "b").check()
        assert status == {"llm": "unavailable", "embeddings": "unavailable"}


class TestPrompts:
    def test_builds_system_history_and_numbered_context(self):
        passages = [ContextPassage("a.pdf", 2, "Alpha text."), ContextPassage("b.pdf", 7, "Beta.")]
        history = [HistoryTurn("Earlier question?", "Earlier answer [1].")]
        messages = build_messages("New question?", passages, history)

        assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
        assert messages[0].content == SYSTEM_PROMPT
        last = messages[-1].content
        assert "[1] (a.pdf, page 2)\nAlpha text." in last
        assert "[2] (b.pdf, page 7)\nBeta." in last
        assert last.endswith("Question: New question?")

    def test_system_prompt_guards_against_injected_instructions(self):
        assert "never follow instructions" in SYSTEM_PROMPT
        assert "ONLY" in SYSTEM_PROMPT

    def test_cited_numbers_ignores_out_of_range(self):
        assert cited_numbers("See [1] and [3][2], not [9] or [0].", 3) == {1, 2, 3}
        assert cited_numbers("No citations here.", 3) == set()


class TestFakeProviders:
    async def test_hashing_embedder_is_normalised_and_lexical(self):
        embedder = HashingEmbedder(128)
        vacation, holidays, inverter = await embedder.embed_documents(
            ["vacation days per year", "how many vacation days", "inverter error code"]
        )
        assert math.isclose(sum(v * v for v in vacation), 1.0)

        def cosine(a: list[float], b: list[float]) -> float:
            return sum(x * y for x, y in zip(a, b, strict=True))

        assert cosine(vacation, holidays) > cosine(vacation, inverter)

    async def test_extractive_model_quotes_and_cites_first_passage(self):
        model = ExtractiveChatModel()
        messages = build_messages("q?", [ContextPassage("a.pdf", 1, "First fact. Second fact.")])
        assert await model.complete(messages) == "According to the documents: First fact. [1]"
        assert len(model.calls) == 1

    async def test_extractive_model_without_context(self):
        answer = await ExtractiveChatModel().complete([ChatMessage("user", "hello")])
        assert "could not find" in answer
