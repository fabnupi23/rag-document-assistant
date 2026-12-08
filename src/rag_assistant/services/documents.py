"""Document ingestion (validate → extract → chunk → embed → index) and management."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from collections.abc import Sequence
from pathlib import PurePath

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_assistant.core.config import Settings
from rag_assistant.core.errors import ConflictError, NotFoundError, PayloadTooLargeError
from rag_assistant.domain.models import Chunk, Document
from rag_assistant.ingestion.chunking import chunk_pages
from rag_assistant.ingestion.pdf import extract_pages
from rag_assistant.llm.base import Embedder
from rag_assistant.vectorstore.lance import LanceVectorStore, VectorRecord

logger = logging.getLogger(__name__)


def display_name(filename: str | None) -> str:
    """Keeps only the base name and strips control characters; never used as a path."""
    base = PurePath((filename or "").replace("\\", "/")).name
    cleaned = "".join(ch for ch in base if ch.isprintable()).strip()
    return cleaned[:255] or "document.pdf"


class DocumentService:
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

    async def ingest(self, filename: str | None, content: bytes) -> Document:
        if len(content) > self.settings.max_upload_bytes:
            raise PayloadTooLargeError(
                f"File exceeds the {self.settings.max_upload_mb} MB upload limit"
            )
        digest = hashlib.sha256(content).hexdigest()
        existing = await self.session.scalar(select(Document).where(Document.sha256 == digest))
        if existing is not None:
            raise ConflictError(f"This document was already uploaded (id {existing.id})")

        # PDF parsing is CPU-bound: keep it off the event loop.
        pages = await asyncio.to_thread(extract_pages, content, self.settings.max_pages)
        text_chunks = chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
        vectors = await self.embedder.embed_documents([c.text for c in text_chunks])

        document = Document(
            id=uuid.uuid4(),
            filename=display_name(filename),
            sha256=digest,
            size_bytes=len(content),
            page_count=len(pages),
            chunk_count=len(text_chunks),
        )
        chunks = [
            Chunk(id=uuid.uuid4(), ordinal=c.ordinal, page=c.page, text=c.text) for c in text_chunks
        ]
        document.chunks = chunks
        self.session.add(document)
        await self.session.flush()

        await self.store.add(
            [
                VectorRecord(chunk_id=chunk.id, document_id=document.id, vector=vector)
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
        )
        try:
            await self.session.commit()
        except Exception:
            # Keep the index consistent with the database.
            await self.store.delete_document(document.id)
            raise
        logger.info(
            "document_ingested",
            extra={
                "document_id": str(document.id),
                "pages": document.page_count,
                "chunks": document.chunk_count,
            },
        )
        return document

    async def list(self, limit: int, offset: int) -> tuple[Sequence[Document], int]:
        total = await self.session.scalar(select(func.count()).select_from(Document)) or 0
        rows = await self.session.scalars(
            select(Document).order_by(Document.created_at.desc()).limit(limit).offset(offset)
        )
        return rows.all(), total

    async def get(self, document_id: uuid.UUID) -> Document:
        document = await self.session.get(Document, document_id)
        if document is None:
            raise NotFoundError("Document not found")
        return document

    async def chunks(
        self, document_id: uuid.UUID, limit: int, offset: int
    ) -> tuple[Sequence[Chunk], int]:
        document = await self.get(document_id)
        rows = await self.session.scalars(
            select(Chunk)
            .where(Chunk.document_id == document_id)
            .order_by(Chunk.ordinal)
            .limit(limit)
            .offset(offset)
        )
        return rows.all(), document.chunk_count

    async def delete(self, document_id: uuid.UUID) -> None:
        document = await self.get(document_id)
        await self.session.delete(document)
        await self.session.commit()
        # Retrieval ignores vectors whose chunk no longer exists, so a failure here only
        # leaves unused index entries behind.
        try:
            await self.store.delete_document(document_id)
        except Exception:
            logger.exception("vector_delete_failed", extra={"document_id": str(document_id)})
        logger.info("document_deleted", extra={"document_id": str(document_id)})
