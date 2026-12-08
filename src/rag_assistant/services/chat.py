"""Retrieval (semantic search) and grounded question answering with conversation memory."""

from __future__ import annotations

import itertools
import logging
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from rag_assistant.core.config import Settings
from rag_assistant.core.errors import NotFoundError
from rag_assistant.domain.models import Chunk, Conversation, Document, Message, Role
from rag_assistant.llm.base import ChatModel, Embedder
from rag_assistant.llm.prompts import (
    NO_CONTEXT_ANSWER,
    ContextPassage,
    HistoryTurn,
    build_messages,
    cited_numbers,
)
from rag_assistant.vectorstore.lance import LanceVectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Source:
    """A retrieved passage, as returned to clients and stored with answers."""

    number: int
    document_id: str
    filename: str
    page: int
    chunk_id: str
    text: str
    similarity: float
    cited: bool = False


@dataclass(frozen=True, slots=True)
class Answer:
    conversation_id: uuid.UUID
    message_id: uuid.UUID
    answer: str
    sources: list[Source]
    grounded: bool


class RetrievalService:
    def __init__(
        self,
        session: AsyncSession,
        store: LanceVectorStore,
        embedder: Embedder,
        settings: Settings,
    ) -> None:
        self.session = session
        self.store = store
        self.embedder = embedder
        self.settings = settings

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[Source]:
        limit = top_k or self.settings.top_k
        vector = await self.embedder.embed_query(query)
        hits = await self.store.search(vector, limit, document_ids)
        relevant = [hit for hit in hits if hit.similarity >= self.settings.min_similarity]
        if not relevant:
            return []

        rows = await self.session.execute(
            select(Chunk, Document.filename)
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.id.in_([hit.chunk_id for hit in relevant]))
        )
        by_id = {chunk.id: (chunk, filename) for chunk, filename in rows}
        sources: list[Source] = []
        for hit in relevant:
            found = by_id.get(hit.chunk_id)
            if found is None:  # vector left behind by a deleted document
                continue
            chunk, filename = found
            sources.append(
                Source(
                    number=len(sources) + 1,
                    document_id=str(chunk.document_id),
                    filename=filename,
                    page=chunk.page,
                    chunk_id=str(chunk.id),
                    text=chunk.text,
                    similarity=round(hit.similarity, 4),
                )
            )
        return sources


class ChatService:
    def __init__(
        self,
        session: AsyncSession,
        retrieval: RetrievalService,
        chat_model: ChatModel,
        settings: Settings,
    ) -> None:
        self.session = session
        self.retrieval = retrieval
        self.chat_model = chat_model
        self.settings = settings

    async def _conversation(self, conversation_id: uuid.UUID | None, question: str) -> Conversation:
        if conversation_id is None:
            conversation = Conversation(id=uuid.uuid4(), title=question[:200])
            self.session.add(conversation)
            return conversation
        existing = await self.session.get(Conversation, conversation_id)
        if existing is None:
            raise NotFoundError("Conversation not found")
        return existing

    async def _history(self, conversation_id: uuid.UUID) -> list[HistoryTurn]:
        if self.settings.history_turns == 0:
            return []
        rows = await self.session.scalars(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc())
            .limit(self.settings.history_turns * 2)
        )
        messages = list(reversed(rows.all()))
        turns: list[HistoryTurn] = []
        for question, answer in itertools.pairwise(messages):
            if question.role is Role.USER and answer.role is Role.ASSISTANT:
                turns.append(HistoryTurn(question=question.content, answer=answer.content))
        return turns

    async def ask(
        self,
        question: str,
        conversation_id: uuid.UUID | None = None,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> Answer:
        conversation = await self._conversation(conversation_id, question)
        history = [] if conversation_id is None else await self._history(conversation.id)
        sources = await self.retrieval.search(question, document_ids=document_ids)

        if sources:
            passages = [ContextPassage(s.filename, s.page, s.text) for s in sources]
            answer_text = await self.chat_model.complete(
                build_messages(question, passages, history)
            )
            cited = cited_numbers(answer_text, len(sources))
            sources = [
                Source(**{**asdict(source), "cited": source.number in cited}) for source in sources
            ]
        else:
            # Nothing relevant was retrieved: answering anyway would invite hallucination.
            answer_text = NO_CONTEXT_ANSWER

        now = datetime.now(UTC)
        self.session.add(
            Message(
                conversation_id=conversation.id, role=Role.USER, content=question, created_at=now
            )
        )
        assistant = Message(
            id=uuid.uuid4(),
            conversation_id=conversation.id,
            role=Role.ASSISTANT,
            content=answer_text,
            sources=[asdict(source) for source in sources],
            # Strictly after the question, so history ordering is deterministic.
            created_at=now + timedelta(microseconds=1),
        )
        self.session.add(assistant)
        conversation.updated_at = now
        await self.session.commit()
        logger.info(
            "question_answered",
            extra={
                "conversation_id": str(conversation.id),
                "sources": len(sources),
                "grounded": bool(sources),
            },
        )
        return Answer(
            conversation_id=conversation.id,
            message_id=assistant.id,
            answer=answer_text,
            sources=sources,
            grounded=bool(sources),
        )


class ConversationService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def list(self, limit: int, offset: int) -> tuple[Sequence[Conversation], int]:
        total = await self.session.scalar(select(func.count()).select_from(Conversation)) or 0
        rows = await self.session.scalars(
            select(Conversation)
            .order_by(Conversation.updated_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return rows.all(), total

    async def get(self, conversation_id: uuid.UUID) -> Conversation:
        conversation = await self.session.scalar(
            select(Conversation)
            .where(Conversation.id == conversation_id)
            .options(selectinload(Conversation.messages))
        )
        if conversation is None:
            raise NotFoundError("Conversation not found")
        return conversation

    async def delete(self, conversation_id: uuid.UUID) -> None:
        conversation = await self.session.get(Conversation, conversation_id)
        if conversation is None:
            raise NotFoundError("Conversation not found")
        await self.session.delete(conversation)
        await self.session.commit()
