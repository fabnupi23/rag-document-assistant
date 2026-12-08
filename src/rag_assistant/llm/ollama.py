"""Ollama adapter (https://github.com/ollama/ollama/blob/main/docs/api.md)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import httpx

from rag_assistant.core.errors import LLMUnavailableError
from rag_assistant.llm.base import ChatMessage

logger = logging.getLogger(__name__)


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        timeout: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._http = httpx.AsyncClient(
            base_url=base_url, timeout=httpx.Timeout(timeout, connect=5.0), transport=transport
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._http.post(path, json=payload)
            response.raise_for_status()
            body: dict[str, Any] = response.json()
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "ollama_http_error",
                extra={"path": path, "status": exc.response.status_code},
            )
            raise LLMUnavailableError(
                f"Language model request failed (HTTP {exc.response.status_code})"
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("ollama_unreachable", extra={"path": path, "error": type(exc).__name__})
            raise LLMUnavailableError("Language model service is unavailable") from exc
        return body

    async def embed(self, model: str, inputs: Sequence[str]) -> list[list[float]]:
        body = await self._post("/api/embed", {"model": model, "input": list(inputs)})
        embeddings = body.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(inputs):
            raise LLMUnavailableError("Embedding service returned an invalid response")
        return [[float(value) for value in vector] for vector in embeddings]

    async def chat(self, model: str, messages: Sequence[ChatMessage], temperature: float) -> str:
        body = await self._post(
            "/api/chat",
            {
                "model": model,
                "messages": [{"role": m.role, "content": m.content} for m in messages],
                "stream": False,
                "options": {"temperature": temperature},
            },
        )
        content = body.get("message", {}).get("content")
        if not isinstance(content, str):
            raise LLMUnavailableError("Language model returned an invalid response")
        return content.strip()

    async def available_models(self) -> set[str]:
        try:
            response = await self._http.get("/api/tags", timeout=5.0)
            response.raise_for_status()
            models = response.json().get("models", [])
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMUnavailableError("Language model service is unavailable") from exc
        names: set[str] = set()
        for entry in models:
            name = str(entry.get("name", ""))
            names.add(name)
            names.add(name.removesuffix(":latest"))
        return names


class OllamaEmbedder:
    """Embeds with an Ollama model, adding the task prefixes nomic-style models expect."""

    def __init__(
        self, client: OllamaClient, model: str, dimension: int, batch_size: int = 32
    ) -> None:
        self._client = client
        self._model = model
        self.dimension = dimension
        self._batch_size = batch_size
        uses_prefixes = "nomic" in model
        self._document_prefix = "search_document: " if uses_prefixes else ""
        self._query_prefix = "search_query: " if uses_prefixes else ""

    def _check(self, vectors: list[list[float]]) -> list[list[float]]:
        for vector in vectors:
            if len(vector) != self.dimension:
                raise LLMUnavailableError(
                    f"Embedding model returned {len(vector)} dimensions, "
                    f"expected {self.dimension} (check RAG_EMBEDDING_DIM)"
                )
        return vectors

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = [self._document_prefix + t for t in texts[start : start + self._batch_size]]
            vectors.extend(await self._client.embed(self._model, batch))
        return self._check(vectors)

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._client.embed(self._model, [self._query_prefix + text])
        return self._check(vectors)[0]


class OllamaChatModel:
    def __init__(self, client: OllamaClient, model: str, temperature: float) -> None:
        self._client = client
        self._model = model
        self._temperature = temperature

    async def complete(self, messages: Sequence[ChatMessage]) -> str:
        return await self._client.chat(self._model, messages, self._temperature)


class OllamaHealth:
    def __init__(self, client: OllamaClient, llm_model: str, embedding_model: str) -> None:
        self._client = client
        self._required = {"llm": llm_model, "embeddings": embedding_model}

    async def check(self) -> dict[str, str]:
        try:
            available = await self._client.available_models()
        except LLMUnavailableError:
            return dict.fromkeys(self._required, "unavailable")
        return {
            component: "ok" if model in available else "model_missing"
            for component, model in self._required.items()
        }
