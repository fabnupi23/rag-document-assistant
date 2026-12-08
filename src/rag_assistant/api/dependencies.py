"""FastAPI dependency wiring. Long-lived components live on ``app.state``."""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request, Security
from fastapi.security import APIKeyHeader
from sqlalchemy.ext.asyncio import AsyncSession

from rag_assistant.core.config import Settings
from rag_assistant.core.errors import AuthenticationError
from rag_assistant.llm.base import ChatModel, Embedder
from rag_assistant.services.chat import ChatService, ConversationService, RetrievalService
from rag_assistant.services.documents import DocumentService
from rag_assistant.vectorstore.lance import LanceVectorStore

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.session_factory() as session:
        yield session


def get_store(request: Request) -> LanceVectorStore:
    store: LanceVectorStore = request.app.state.store
    return store


def get_embedder(request: Request) -> Embedder:
    embedder: Embedder = request.app.state.embedder
    return embedder


def get_chat_model(request: Request) -> ChatModel:
    chat_model: ChatModel = request.app.state.chat_model
    return chat_model


SettingsDep = Annotated[Settings, Depends(get_settings)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]
StoreDep = Annotated[LanceVectorStore, Depends(get_store)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
ChatModelDep = Annotated[ChatModel, Depends(get_chat_model)]


async def require_api_key(
    settings: SettingsDep, provided: Annotated[str | None, Security(api_key_header)]
) -> None:
    """Enforced only when RAG_API_KEY is configured (constant-time comparison)."""
    if settings.api_key is None:
        return
    expected = settings.api_key.get_secret_value()
    if provided is None or not secrets.compare_digest(provided.encode(), expected.encode()):
        raise AuthenticationError("Missing or invalid API key")


def get_document_service(
    session: SessionDep, store: StoreDep, embedder: EmbedderDep, settings: SettingsDep
) -> DocumentService:
    return DocumentService(session, store, embedder, settings)


def get_retrieval_service(
    session: SessionDep, store: StoreDep, embedder: EmbedderDep, settings: SettingsDep
) -> RetrievalService:
    return RetrievalService(session, store, embedder, settings)


def get_chat_service(
    session: SessionDep,
    retrieval: Annotated[RetrievalService, Depends(get_retrieval_service)],
    chat_model: ChatModelDep,
    settings: SettingsDep,
) -> ChatService:
    return ChatService(session, retrieval, chat_model, settings)


def get_conversation_service(session: SessionDep) -> ConversationService:
    return ConversationService(session)


DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
RetrievalServiceDep = Annotated[RetrievalService, Depends(get_retrieval_service)]
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
ConversationServiceDep = Annotated[ConversationService, Depends(get_conversation_service)]
