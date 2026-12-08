# API reference

The interactive OpenAPI documentation is served at `/docs` (Swagger UI) and `/redoc`.
The raw schema is at `/openapi.json`. This page summarises the contract.

- Base path: `/api/v1`. `/health` sits outside it.
- Authentication: when `RAG_API_KEY` is set, every `/api/v1` request must send the header
  `X-API-Key: <key>`. Otherwise the request fails with `401`.
- Every response carries an `X-Request-ID` header. A client may send its own value of up to
  64 printable characters; otherwise the server generates one. Log lines include it.

## Errors

Every error has the same JSON shape:

```json
{ "detail": "This document was already uploaded (id 3f0c…)", "code": "conflict" }
```

| Status | `code` | When |
|--------|--------|------|
| 401 | `authentication_failed` | Missing or wrong `X-API-Key` |
| 404 | `not_found` | Unknown document or conversation id |
| 409 | `conflict` | A PDF with identical bytes (same SHA-256) was already uploaded |
| 413 | `payload_too_large` | Upload larger than `RAG_MAX_UPLOAD_MB` |
| 415 | `unsupported_media_type` | The file is not a PDF (checked by its magic bytes, not its name) |
| 422 | `validation_failed` | Corrupt, password-protected or text-less PDF, or too many pages |
| 422 | — | Request body validation (standard FastAPI `detail` list) |
| 503 | `llm_unavailable` | Ollama is unreachable or the model is not pulled |

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness and component status (no auth) |
| `POST` | `/api/v1/documents` | Upload and index a PDF (`multipart/form-data`, field `file`) |
| `GET` | `/api/v1/documents` | List documents (`limit` 1–100, `offset`) |
| `GET` | `/api/v1/documents/{id}` | Document metadata |
| `GET` | `/api/v1/documents/{id}/chunks` | Inspect the chunks a document was split into |
| `DELETE` | `/api/v1/documents/{id}` | Delete a document, its chunks and its vectors |
| `POST` | `/api/v1/search` | Semantic search, without generation |
| `POST` | `/api/v1/chat` | Ask a question and get a cited answer |
| `GET` | `/api/v1/conversations` | List conversations, most recent first |
| `GET` | `/api/v1/conversations/{id}` | A conversation with all its messages and sources |
| `DELETE` | `/api/v1/conversations/{id}` | Delete a conversation |

### `GET /health`

The endpoint returns `200` with `status` set to `ok` or `degraded`. `degraded` means a
model is missing or Ollama is unreachable. It returns `503` with `status: "unavailable"`
when the database is down.

```json
{
  "status": "ok",
  "database": "ok",
  "llm": "ok",
  "embeddings": "ok",
  "indexed_chunks": 5,
  "version": "1.0.0"
}
```

`llm` and `embeddings` take one of these values: `ok`, `model_missing`, `unavailable`,
or `fake` (offline provider).

### `POST /api/v1/documents`

```bash
curl -F "file=@examples/employee-handbook.pdf" http://localhost:8000/api/v1/documents
```

```json
{
  "id": "6b1d…",
  "filename": "employee-handbook.pdf",
  "sha256": "…",
  "size_bytes": 1676,
  "page_count": 3,
  "chunk_count": 3,
  "created_at": "2026-12-08T10:15:02.114Z"
}
```

The request returns `201` once the document is fully indexed and searchable.

### `POST /api/v1/search`

```json
{ "query": "What does error E17 mean?", "top_k": 3, "document_ids": null }
```

| Field | Type | Notes |
|-------|------|-------|
| `query` | string, 1–2000 chars | Required |
| `top_k` | int 1–20 | Defaults to `RAG_TOP_K` |
| `document_ids` | list of UUIDs (max 50) | Restricts the search to these documents |

The response lists passages sorted by similarity. Passages below `RAG_MIN_SIMILARITY` are
excluded:

```json
{
  "results": [
    {
      "number": 1,
      "document_id": "…",
      "filename": "inverter-x200-manual.pdf",
      "page": 2,
      "chunk_id": "…",
      "text": "Error codes. E17 indicates grid overvoltage…",
      "similarity": 0.6594,
      "cited": false
    }
  ]
}
```

### `POST /api/v1/chat`

```json
{ "question": "What does error E17 mean?", "conversation_id": null, "document_ids": null }
```

- Omit `conversation_id` to start a new conversation.
- Pass the returned `conversation_id` to ask follow-up questions. The previous
  `RAG_HISTORY_TURNS` turns are sent to the model.

The response below is real output from `llama3.2:3b` on the sample manual:

```json
{
  "conversation_id": "…",
  "message_id": "…",
  "answer": "According to [1], error code E17 indicates grid overvoltage. The inverter reconnects automatically when the grid voltage returns to normal.",
  "grounded": true,
  "sources": [
    { "number": 1, "filename": "inverter-x200-manual.pdf", "page": 2, "similarity": 0.6594, "cited": true, "…": "…" }
  ]
}
```

When no passage is relevant enough, the service does not call the model. It returns
`grounded: false`, an empty `sources` list and a fixed *"I could not find…"* answer.

### Conversations

`GET /api/v1/conversations/{id}` returns `title`, the first question truncated to
200 characters, and `messages` in chronological order. Each assistant message keeps the
sources snapshot it was answered from.
