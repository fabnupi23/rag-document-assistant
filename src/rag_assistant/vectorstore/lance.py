"""Embedded vector index backed by LanceDB (files on disk, no server process)."""

from __future__ import annotations

import asyncio
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lancedb
import pyarrow as pa

from rag_assistant.core.errors import VectorStoreError

TABLE_NAME = "chunks"


@dataclass(frozen=True, slots=True)
class VectorRecord:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    vector: list[float]


@dataclass(frozen=True, slots=True)
class VectorHit:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    similarity: float  # cosine similarity in [-1, 1]


def _uuid_list(values: Sequence[uuid.UUID]) -> str:
    # Values are uuid.UUID instances, so their string form cannot inject into the filter.
    return ", ".join(f"'{uuid.UUID(str(value))}'" for value in values)


class LanceVectorStore:
    """LanceDB is synchronous, so calls run in worker threads; writes are serialised."""

    def __init__(self, path: Path, dimension: int) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.dimension = dimension
        self._write_lock = threading.Lock()
        schema = pa.schema(
            [
                pa.field("chunk_id", pa.string()),
                pa.field("document_id", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), dimension)),
            ]
        )
        self._db = lancedb.connect(str(path))
        try:
            self._table = self._db.create_table(TABLE_NAME, schema=schema, exist_ok=True)
        except ValueError:
            # The table exists with a different schema: report a clear, actionable error.
            self._table = self._db.open_table(TABLE_NAME)
        existing = self._table.schema.field("vector").type.list_size
        if existing != dimension:
            raise VectorStoreError(
                f"Vector index has {existing} dimensions but the embedding model produces "
                f"{dimension}. Delete {path} and re-ingest documents after changing models."
            )

    def _add(self, records: Sequence[VectorRecord]) -> None:
        rows = [
            {"chunk_id": str(r.chunk_id), "document_id": str(r.document_id), "vector": r.vector}
            for r in records
        ]
        with self._write_lock:
            self._table.add(rows)

    def _search(
        self, vector: Sequence[float], limit: int, document_ids: Sequence[uuid.UUID] | None
    ) -> list[VectorHit]:
        # search() is typed as the generic builder; for a vector it is a vector query.
        builder: Any = self._table.search(list(vector))
        query = builder.distance_type("cosine")
        if document_ids:
            query = query.where(f"document_id IN ({_uuid_list(document_ids)})", prefilter=True)
        rows: list[dict[str, Any]] = (
            query.select(["chunk_id", "document_id", "_distance"]).limit(limit).to_list()
        )
        return [
            VectorHit(
                chunk_id=uuid.UUID(row["chunk_id"]),
                document_id=uuid.UUID(row["document_id"]),
                similarity=1.0 - float(row["_distance"]),
            )
            for row in rows
        ]

    def _delete(self, condition: str) -> None:
        with self._write_lock:
            self._table.delete(condition)

    async def add(self, records: Sequence[VectorRecord]) -> None:
        if records:
            await asyncio.to_thread(self._add, records)

    async def search(
        self,
        vector: Sequence[float],
        limit: int,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[VectorHit]:
        if len(vector) != self.dimension:
            raise VectorStoreError("Query vector has the wrong dimension")
        return await asyncio.to_thread(self._search, vector, limit, document_ids)

    async def delete_document(self, document_id: uuid.UUID) -> None:
        await asyncio.to_thread(self._delete, f"document_id IN ({_uuid_list([document_id])})")

    async def clear(self) -> None:
        await asyncio.to_thread(self._delete, "chunk_id IS NOT NULL")

    async def count(self) -> int:
        return int(await asyncio.to_thread(self._table.count_rows))
