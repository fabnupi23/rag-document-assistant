"""/api/v1: documents, semantic search, chat and conversation history."""

from __future__ import annotations

import uuid
from dataclasses import asdict
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Query, UploadFile, status

from rag_assistant.api.dependencies import (
    ChatServiceDep,
    ConversationServiceDep,
    DocumentServiceDep,
    RetrievalServiceDep,
    SettingsDep,
    require_api_key,
)
from rag_assistant.api.schemas import (
    ChatRequest,
    ChatResponse,
    ChunkRead,
    ConversationRead,
    ConversationSummary,
    DocumentRead,
    ErrorResponse,
    Page,
    SearchRequest,
    SearchResponse,
    SourceRead,
)
from rag_assistant.core.errors import PayloadTooLargeError

_ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
    404: {"model": ErrorResponse, "description": "Not found"},
}
_LLM_ERRORS: dict[int | str, dict[str, Any]] = {
    503: {"model": ErrorResponse, "description": "Language model unavailable"},
}

router = APIRouter(dependencies=[Depends(require_api_key)], responses=_ERRORS)
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]


# ---------------------------------------------------------------- documents
@router.post(
    "/documents",
    response_model=DocumentRead,
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
    summary="Upload and index a PDF",
    responses={
        409: {"model": ErrorResponse, "description": "Same file already uploaded"},
        413: {"model": ErrorResponse, "description": "File too large"},
        415: {"model": ErrorResponse, "description": "Not a PDF"},
        422: {"model": ErrorResponse, "description": "Corrupt, encrypted or text-less PDF"},
        **_LLM_ERRORS,
    },
)
async def upload_document(
    file: Annotated[UploadFile, File(description="PDF document")],
    service: DocumentServiceDep,
    settings: SettingsDep,
) -> DocumentRead:
    # Read at most limit + 1 bytes so oversized uploads are rejected without buffering them.
    content = await file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise PayloadTooLargeError(f"File exceeds the {settings.max_upload_mb} MB upload limit")
    document = await service.ingest(file.filename, content)
    return DocumentRead.model_validate(document)


@router.get("/documents", response_model=Page[DocumentRead], tags=["Documents"])
async def list_documents(
    service: DocumentServiceDep, limit: Limit = 20, offset: Offset = 0
) -> Page[DocumentRead]:
    documents, total = await service.list(limit, offset)
    return Page(
        items=[DocumentRead.model_validate(d) for d in documents],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/documents/{document_id}", response_model=DocumentRead, tags=["Documents"])
async def get_document(document_id: uuid.UUID, service: DocumentServiceDep) -> DocumentRead:
    return DocumentRead.model_validate(await service.get(document_id))


@router.get(
    "/documents/{document_id}/chunks",
    response_model=Page[ChunkRead],
    tags=["Documents"],
    summary="Inspect how a document was chunked",
)
async def list_chunks(
    document_id: uuid.UUID, service: DocumentServiceDep, limit: Limit = 20, offset: Offset = 0
) -> Page[ChunkRead]:
    chunks, total = await service.chunks(document_id, limit, offset)
    return Page(
        items=[ChunkRead.model_validate(c) for c in chunks], total=total, limit=limit, offset=offset
    )


@router.delete(
    "/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Documents"]
)
async def delete_document(document_id: uuid.UUID, service: DocumentServiceDep) -> None:
    await service.delete(document_id)


# ------------------------------------------------------------------- search
@router.post(
    "/search",
    response_model=SearchResponse,
    tags=["Search"],
    summary="Semantic search over indexed passages",
    responses=_LLM_ERRORS,
)
async def search(body: SearchRequest, service: RetrievalServiceDep) -> SearchResponse:
    sources = await service.search(body.query, body.top_k, body.document_ids)
    return SearchResponse(results=[SourceRead.model_validate(asdict(s)) for s in sources])


# --------------------------------------------------------------------- chat
@router.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Ask a question; the answer cites the passages it used",
    responses=_LLM_ERRORS,
)
async def chat(body: ChatRequest, service: ChatServiceDep) -> ChatResponse:
    answer = await service.ask(body.question, body.conversation_id, body.document_ids)
    return ChatResponse(
        conversation_id=answer.conversation_id,
        message_id=answer.message_id,
        answer=answer.answer,
        grounded=answer.grounded,
        sources=[SourceRead.model_validate(asdict(s)) for s in answer.sources],
    )


@router.get("/conversations", response_model=Page[ConversationSummary], tags=["Conversations"])
async def list_conversations(
    service: ConversationServiceDep, limit: Limit = 20, offset: Offset = 0
) -> Page[ConversationSummary]:
    conversations, total = await service.list(limit, offset)
    return Page(
        items=[ConversationSummary.model_validate(c) for c in conversations],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/conversations/{conversation_id}", response_model=ConversationRead, tags=["Conversations"]
)
async def get_conversation(
    conversation_id: uuid.UUID, service: ConversationServiceDep
) -> ConversationRead:
    return ConversationRead.model_validate(await service.get(conversation_id))


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["Conversations"],
)
async def delete_conversation(conversation_id: uuid.UUID, service: ConversationServiceDep) -> None:
    await service.delete(conversation_id)
