# RAG Document Assistant

[![CI](https://github.com/fabnupi23/rag-document-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/fabnupi23/rag-document-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![LLM](https://img.shields.io/badge/LLM-Ollama%20(local)-black)
![License](https://img.shields.io/badge/license-MIT-green)

**RAG Document Assistant lets you upload PDFs and ask questions about them in natural
language. Answers come from a local LLM and cite the document and page they are based on.**

The project implements the full retrieval-augmented generation (RAG) pipeline:

- PDF extraction, chunking, embeddings, vector search, grounded prompting, citations and
  conversation memory;
- a FastAPI back end and a Streamlit chat UI;
- inference that runs entirely on your machine through [Ollama](https://ollama.com).
  No API keys, no per-token cost, and no document leaves the host.

---

## Table of contents

1. [Objectives](#objectives)
2. [Features](#features)
3. [Architecture](#architecture)
4. [Technology stack](#technology-stack)
5. [Getting started](#getting-started)
6. [Configuration](#configuration)
7. [API overview](#api-overview)
8. [Demo](#demo)
9. [Database design](#database-design)
10. [Security](#security)
11. [Testing and quality](#testing-and-quality)
12. [Project structure](#project-structure)
13. [Limitations and roadmap](#limitations-and-roadmap)
14. [License](#license)

## Objectives

- Build a RAG system whose answers can be **verified**: every claim points to a numbered
  passage, and every passage to a file and page.
- **Refuse rather than invent.** When nothing relevant is retrieved, the model is not
  called at all.
- Run **locally and at no cost** on an ordinary laptop, using a 3B-parameter model.
- Keep the components replaceable behind small interfaces: extraction, chunking, embedder,
  vector store and chat model. A deterministic offline provider makes the whole pipeline
  testable in CI.

## Features

- **PDF ingestion:**
  - text extraction per page, with hyphenation repair and whitespace normalisation;
  - recursive, page-scoped chunking with overlap;
  - duplicate detection by SHA-256;
  - limits on size and page count;
  - clear errors for scanned, encrypted or corrupt files.
- **Semantic search** with cosine similarity over a LanceDB index, filterable by document.
- **Grounded chat:**
  - answers cite their passages inline as `[1]`, `[2]`;
  - the API reports which sources were actually cited;
  - follow-up questions use the conversation history.
- **Conversation history** stored in PostgreSQL. Each answer keeps a snapshot of its
  sources.
- **Streamlit UI** with:
  - upload, a document list (with delete and a per-document filter) and new conversations;
  - expandable sources under every answer.
- **CLI:**
  - `rag-assistant check` verifies that Ollama and its models are reachable;
  - `rag-assistant ingest *.pdf` indexes files in bulk.
- **Operations:**
  - a `/health` endpoint with per-component status;
  - structured JSON logs with request ids;
  - Alembic migrations;
  - Docker Compose for the full stack.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] -->|HTTP| API[FastAPI<br/>/api/v1]
    API --> DS[DocumentService]
    API --> CS[ChatService]
    CS --> RS[RetrievalService]
    DS --> PDF[pypdf · normaliser · chunker]
    DS & RS --> EMB[Embedder<br/>nomic-embed-text]
    CS --> LLM[Chat model<br/>llama3.2:3b]
    EMB & LLM --> OL[(Ollama, local)]
    DS & RS --> VEC[(LanceDB<br/>vectors)]
    DS & RS & CS --> PG[(PostgreSQL<br/>documents · chunks · chats)]
```

How a question is answered:

1. The question is embedded.
2. The top-k passages are retrieved from LanceDB.
3. Passages below the similarity threshold are dropped. If none remain, the service returns
   *"I could not find…"* without calling the LLM.
4. The model receives a system prompt, the recent conversation turns and the numbered
   passages, each tagged with its file and page.
5. `[n]` markers in the answer are mapped back to their sources.

Diagrams of the ingestion sequence, the design rationale and the calibration of the
threshold are in [docs/architecture.md](docs/architecture.md).

## Technology stack

| Concern | Choice |
|---------|--------|
| API | Python 3.12, FastAPI, Pydantic v2, Uvicorn |
| LLM and embeddings | Ollama: `llama3.2:3b` (chat) and `nomic-embed-text` (768-d embeddings) |
| Vector store | LanceDB (embedded, on disk), cosine distance |
| Database | PostgreSQL 17, SQLAlchemy 2 (async, asyncpg), Alembic |
| PDF | pypdf |
| UI | Streamlit |
| Quality | pytest, pytest-asyncio, respx, Streamlit `AppTest`, coverage, ruff, mypy (strict), pip-audit, pre-commit |
| Delivery | Docker (multi-stage, non-root), Docker Compose, GitHub Actions |

## Getting started

### Prerequisites

- Python 3.12+
- PostgreSQL 15+
- [Ollama](https://ollama.com/download)

```bash
ollama pull llama3.2:3b        # ~2.0 GB
ollama pull nomic-embed-text   # ~0.3 GB
```

### Local setup

```bash
git clone https://github.com/fabnupi23/rag-document-assistant.git
cd rag-document-assistant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,ui]"

cp .env.example .env       # then set RAG_DATABASE_URL to your database
alembic upgrade head
rag-assistant check        # → llm ok, embeddings ok

uvicorn rag_assistant.main:create_app --factory --reload   # API on :8000, docs at /docs
streamlit run ui/streamlit_app.py                          # UI on :8501
```

To index the bundled sample documents from the command line:

```bash
rag-assistant ingest examples/*.pdf
```

### Docker Compose

```bash
cp .env.example .env    # set POSTGRES_PASSWORD
docker compose up -d --build
docker compose exec ollama ollama pull llama3.2:3b
docker compose exec ollama ollama pull nomic-embed-text
```

The UI is then at <http://localhost:8501> and the API at <http://localhost:8000/docs>. To
try the stack without downloading models, set `RAG_LLM_PROVIDER=fake`. CI does this.

## Configuration

All settings are environment variables with the prefix `RAG_`. The full list, with
placeholders, is in [.env.example](.env.example).

| Variable | Default | Purpose |
|----------|---------|---------|
| `RAG_DATABASE_URL` | — | PostgreSQL URL with the `postgresql+asyncpg://` driver |
| `RAG_DATA_DIR` | `./data` | Location of the LanceDB index |
| `RAG_LLM_PROVIDER` | `ollama` | `ollama`, or `fake` (offline and deterministic) |
| `RAG_LLM_MODEL` / `RAG_EMBEDDING_MODEL` | `llama3.2:3b` / `nomic-embed-text` | Any Ollama models |
| `RAG_EMBEDDING_DIM` | `768` | Must match the embedding model. Checked at startup and on every embedding call. |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `1000` / `150` | Characters per chunk / overlap between chunks |
| `RAG_TOP_K` | `5` | Passages retrieved per question |
| `RAG_MIN_SIMILARITY` | `0.5` (`0.2` with the `fake` provider) | Relevance threshold (see the [calibration](docs/architecture.md#similarity-threshold-calibration)) |
| `RAG_HISTORY_TURNS` | `3` | Previous question/answer pairs sent with a follow-up |
| `RAG_MAX_UPLOAD_MB` / `RAG_MAX_PAGES` | `20` / `500` | Ingestion limits |
| `RAG_API_KEY` | empty | When set (16+ characters), `/api/v1` requires the `X-API-Key` header |

If you switch the embedding model, delete `RAG_DATA_DIR` and re-ingest. The service refuses
to mix vectors of different dimensions.

## API overview

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Component status: database, LLM, embeddings, index size |
| `POST` | `/api/v1/documents` | Upload and index a PDF |
| `GET` | `/api/v1/documents` · `/{id}` · `/{id}/chunks` | List documents, get metadata, inspect chunks |
| `DELETE` | `/api/v1/documents/{id}` | Delete a document and its vectors |
| `POST` | `/api/v1/search` | Semantic search without generation |
| `POST` | `/api/v1/chat` | Ask a question and get a cited answer |
| `GET` / `DELETE` | `/api/v1/conversations` · `/{id}` | Conversation history |

The full request and response reference, including error codes, is in
[docs/api.md](docs/api.md). The interactive docs are served at `/docs`.

## Demo

The output below was recorded from a real local run, using `llama3.2:3b` and
`nomic-embed-text` on the two sample PDFs in [`examples/`](examples). Ids are shortened.

```text
$ rag-assistant check
llm         ok
embeddings  ok

$ rag-assistant ingest examples/*.pdf
OK      employee-handbook.pdf: 3 pages, 3 chunks (id …)
OK      inverter-x200-manual.pdf: 2 pages, 2 chunks (id …)
```

```text
POST /api/v1/chat  {"question": "What does error E17 mean?"}
→ "According to [1], error code E17 indicates grid overvoltage. The inverter reconnects
   automatically when the grid voltage returns to normal."
  sources: [1] inverter-x200-manual.pdf, page 2 (similarity 0.659, cited)

POST /api/v1/chat  {"question": "¿Cuánto es la ayuda mensual de internet para el teletrabajo?"}
→ "La ayuda mensual de internet para el teletrabajo es de 40 euros. [1]"
  sources: [1] employee-handbook.pdf, page 2 (similarity 0.542, cited)

POST /api/v1/chat  {"question": "How many vacation days do employees get?"}
→ "...employees receive 25 vacation days per calendar year. [1]"
POST /api/v1/chat  {"question": "Until when can unused days be carried over?", "conversation_id": "…"}
→ "...until March 31 of the following year. [1]"          ← follow-up resolved from history

POST /api/v1/chat  {"question": "What is the capital of France?"}
→ "I could not find information about this in the uploaded documents. Try rephrasing…"
  grounded: false, sources: []                              ← the LLM was not called
```

The Spanish question is answered from an English document, and the answer comes back in
Spanish, because the system prompt tells the model to reply in the question's language.

## Database design

```mermaid
erDiagram
    documents ||--|{ chunks : "split into"
    conversations ||--|{ messages : contains
    documents {
        uuid id PK
        varchar filename
        varchar sha256 UK
        int page_count
        int chunk_count
    }
    chunks {
        uuid id PK "= vector id in LanceDB"
        uuid document_id FK "ON DELETE CASCADE"
        int ordinal
        int page
        text text
    }
    conversations {
        uuid id PK
        varchar title
        timestamptz updated_at
    }
    messages {
        uuid id PK
        uuid conversation_id FK "ON DELETE CASCADE"
        enum role
        text content
        json sources
    }
```

PostgreSQL is the source of truth. LanceDB stores only `(chunk_id, document_id, vector)`,
and search hits are joined back to PostgreSQL. The schema is managed with Alembic. Every
test session runs a full downgrade and upgrade on the test database.

## Security

The main controls are:

- an optional API key, compared in constant time;
- upload limits enforced while reading;
- detection of PDFs by their magic bytes;
- refusal of encrypted PDFs;
- sanitised filenames;
- a system prompt that treats retrieved text as untrusted data, as a prompt-injection
  mitigation;
- no question or document text in logs;
- security headers;
- non-root containers;
- `pip-audit` in CI.

The threat model, the full list of controls and what is out of scope are in
[docs/security.md](docs/security.md).

## Testing and quality

```bash
pytest                       # needs RAG_TEST_DATABASE_URL (database name must end in "_test")
ruff check . && ruff format --check .
mypy src tests ui
pip-audit
```

- **81 tests pass, with 96.91% line and branch coverage** (the CI gate is 90%).
- Unit tests cover:
  - PDF extraction edge cases (encrypted, corrupt, empty, scanned, too many pages);
  - chunking invariants;
  - prompts and citation parsing;
  - the Ollama client, against a mocked HTTP API (respx);
  - the vector store;
  - configuration validation;
  - the Streamlit UI, through `AppTest`.
- Integration tests run against a real PostgreSQL database and LanceDB index, with the
  deterministic `fake` provider. They cover:
  - upload → search → chat → follow-up → delete;
  - grounding refusal;
  - duplicate and limit errors;
  - API-key enforcement;
  - health degradation.
- An **opt-in end-to-end test against real Ollama models** is enabled with
  `RAG_RUN_OLLAMA_TESTS=1 pytest -m ollama`. It passed locally, taking 82 s on a CPU-only
  laptop.
- CI (GitHub Actions) runs:
  - lint, format, type checks and the dependency audit;
  - the test suite against a PostgreSQL 17 service;
  - a Docker smoke test that builds the images, starts the stack, uploads a sample PDF,
    asks a question and checks that the answer is grounded and cited.

## Project structure

```text
src/rag_assistant/
├── api/            # FastAPI routers, schemas, dependencies
├── core/           # settings, errors, logging
├── db/             # engine and session factory
├── domain/         # SQLAlchemy models
├── ingestion/      # PDF extraction and chunking
├── llm/            # provider protocols, Ollama client, fake providers, prompts
├── services/       # documents, retrieval, chat, conversations
├── vectorstore/    # LanceDB adapter
├── cli.py          # rag-assistant check | ingest
└── main.py         # application factory
ui/                 # Streamlit front end and its Dockerfile
migrations/         # Alembic
tests/              # unit/, integration/, support/ (PDF factory)
examples/           # sample PDFs (generated by scripts/make_sample_pdfs.py)
docs/               # architecture, API and security documentation
```

## Limitations and roadmap

**Current limitations:**

- **Ingestion is synchronous:**
  - an upload returns once the document is indexed;
  - fine for typical documents, but large PDFs would need a job queue.
- **No OCR.** Scanned PDFs are rejected with a clear message.
- **The relevance threshold was calibrated on a small sample:**
  - cross-lingual questions score close to off-topic ones (0.51 against at most 0.48);
  - tune `RAG_MIN_SIMILARITY` for your corpus.
- **Small local models are imperfect.** A 3B model can paraphrase loosely or skip
  citations; the `cited` flags make this visible.
- **Single-tenant, with no rate limiting.**

**Roadmap:**

- background ingestion with progress reporting;
- hybrid search (BM25 + vectors) and a cross-encoder reranker;
- streaming answers;
- OCR via Tesseract;
- multi-user ownership through an external identity provider;
- an evaluation harness (retrieval recall and answer faithfulness).

## License

[MIT](LICENSE) © 2026 Fabián Núñez
