"""Builds the configured language-model providers."""

from __future__ import annotations

from dataclasses import dataclass, field

from rag_assistant.core.config import Settings
from rag_assistant.llm.base import ChatModel, Embedder, LLMHealth
from rag_assistant.llm.fake import ExtractiveChatModel, FakeHealth, HashingEmbedder
from rag_assistant.llm.ollama import OllamaChatModel, OllamaClient, OllamaEmbedder, OllamaHealth


@dataclass
class Providers:
    embedder: Embedder
    chat_model: ChatModel
    health: LLMHealth
    _client: OllamaClient | None = field(default=None, repr=False)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()


def build_providers(settings: Settings) -> Providers:
    if settings.llm_provider == "fake":
        return Providers(
            embedder=HashingEmbedder(settings.embedding_dim),
            chat_model=ExtractiveChatModel(),
            health=FakeHealth(),
        )
    client = OllamaClient(settings.ollama_base_url, settings.llm_timeout_seconds)
    return Providers(
        embedder=OllamaEmbedder(client, settings.embedding_model, settings.embedding_dim),
        chat_model=OllamaChatModel(client, settings.llm_model, settings.llm_temperature),
        health=OllamaHealth(client, settings.llm_model, settings.embedding_model),
        _client=client,
    )
