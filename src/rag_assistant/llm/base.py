"""Provider-agnostic interfaces for embeddings and chat completion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


class Embedder(Protocol):
    dimension: int

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embeds passages that will be stored and searched."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Embeds a search query."""
        ...


class ChatModel(Protocol):
    async def complete(self, messages: Sequence[ChatMessage]) -> str: ...


class LLMHealth(Protocol):
    async def check(self) -> dict[str, str]:
        """Returns a status per component, e.g. ``{"llm": "ok", "embeddings": "ok"}``."""
        ...
