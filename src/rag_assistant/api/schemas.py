"""Request and response models of the HTTP API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
DocumentIds = Annotated[list[uuid.UUID], Field(max_length=50)]


class ErrorResponse(BaseModel):
    detail: str
    code: str


class Page[T](BaseModel):
    items: list[T]
    total: int
    limit: int
    offset: int


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    sha256: str
    size_bytes: int
    page_count: int
    chunk_count: int
    created_at: datetime


class ChunkRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ordinal: int
    page: int
    text: str


class SourceRead(BaseModel):
    number: int = Field(description="Number used for inline citations such as [1]")
    document_id: uuid.UUID
    filename: str
    page: int
    chunk_id: uuid.UUID
    text: str
    similarity: float = Field(description="Cosine similarity between question and passage")
    cited: bool = Field(default=False, description="Whether the answer cites this passage")


class SearchRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"query": "What is the refund policy?", "top_k": 5}]}
    )

    query: Question
    top_k: int | None = Field(default=None, ge=1, le=20)
    document_ids: DocumentIds | None = None


class SearchResponse(BaseModel):
    results: list[SourceRead]


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"question": "How many vacation days do I get?"}]}
    )

    question: Question
    conversation_id: uuid.UUID | None = Field(
        default=None, description="Continue an existing conversation; omit to start a new one"
    )
    document_ids: DocumentIds | None = Field(
        default=None, description="Restrict retrieval to these documents"
    )


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    message_id: uuid.UUID
    answer: str
    grounded: bool = Field(description="False when no relevant passage was found")
    sources: list[SourceRead]


class MessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    role: Literal["user", "assistant"]
    content: str
    sources: list[SourceRead]
    created_at: datetime


class ConversationSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationRead(ConversationSummary):
    messages: list[MessageRead]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    database: Literal["ok", "unavailable"]
    llm: str
    embeddings: str
    indexed_chunks: int | None
    version: str
