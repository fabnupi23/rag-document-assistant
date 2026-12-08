"""Deterministic, dependency-free providers for tests, CI and offline demos.

``HashingEmbedder`` is a real (lexical) embedding: texts sharing words get similar vectors, so
retrieval behaves meaningfully without a model. ``ExtractiveChatModel`` answers by quoting the
first sentence of the best passage and citing it, which exercises the citation pipeline.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

from rag_assistant.llm.base import ChatMessage

_TOKEN = re.compile(r"[a-z0-9áéíóúñü]+")
_PASSAGE = re.compile(r"^\[(\d+)\][^\n]*\n(.+?)(?=\n\[\d+\]|\n</context>|\Z)", re.M | re.S)
_FIRST_SENTENCE = re.compile(r"^(.+?[.!?])(\s|$)", re.S)


class HashingEmbedder:
    def __init__(self, dimension: int = 256) -> None:
        self.dimension = dimension

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            vector[bucket] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class ExtractiveChatModel:
    def __init__(self) -> None:
        self.calls: list[list[ChatMessage]] = []

    async def complete(self, messages: Sequence[ChatMessage]) -> str:
        self.calls.append(list(messages))
        prompt = messages[-1].content
        match = _PASSAGE.search(prompt)
        if not match:
            return "I could not find the answer in the provided documents."
        passage = match.group(2).strip()
        sentence = _FIRST_SENTENCE.match(passage)
        quote = (sentence.group(1) if sentence else passage[:200]).strip()
        return f"According to the documents: {quote} [{match.group(1)}]"


class FakeHealth:
    async def check(self) -> dict[str, str]:
        return {"llm": "fake", "embeddings": "fake"}
