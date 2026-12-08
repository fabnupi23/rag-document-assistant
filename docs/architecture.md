# Architecture

The RAG Document Assistant is a FastAPI service that runs the full retrieval-augmented
generation (RAG) pipeline locally. A Streamlit front end talks to it over HTTP.

```mermaid
flowchart LR
    UI[Streamlit UI] -->|HTTP| API
    CLI[rag-assistant CLI] --> SVC

    subgraph API["FastAPI (api/v1)"]
        R[Routers<br/>documents · search · chat · conversations]
    end
    R --> SVC

    subgraph SVC["Services"]
        DS[DocumentService<br/>ingestion]
        RS[RetrievalService]
        CS[ChatService]
    end

    DS --> ING[ingestion<br/>pypdf · normaliser · chunker]
    DS & RS --> EMB[Embedder]
    CS --> RS
    CS --> LLM[ChatModel]
    EMB & LLM -.->|provider: ollama| OL[(Ollama<br/>llama3.2:3b · nomic-embed-text)]
    EMB & LLM -.->|provider: fake| FK[Hashing embedder ·<br/>extractive model]
    DS & RS --> VS[(LanceDB<br/>vector index)]
    DS & RS & CS --> PG[(PostgreSQL<br/>documents · chunks · chats)]
```

## Ingestion pipeline

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant D as DocumentService
    participant P as pypdf
    participant E as Embedder (Ollama)
    participant DB as PostgreSQL
    participant V as LanceDB
    C->>D: PDF upload (≤ RAG_MAX_UPLOAD_MB)
    D->>DB: duplicate check (SHA-256)
    D->>P: extract text per page (worker thread)
    D->>D: normalise text · chunk per page with overlap
    D->>E: embed chunks in batches ("search_document:" prefix)
    D->>DB: insert document + chunks (flush, not committed)
    D->>V: add vectors keyed by chunk id
    D->>DB: commit
    Note over D,V: if the commit fails, the vectors are deleted again
```

- **Page-scoped chunks:**
  - Each page is chunked separately, so every passage cites exactly one page.
  - Text is split on paragraphs, then lines, sentences and words. Pieces are packed up to
    `RAG_CHUNK_SIZE` characters.
  - Each chunk starts with the last ~`RAG_CHUNK_OVERLAP` characters of the previous one,
    cut at a word boundary.
- **Normalisation:**
  - Words hyphenated at line breaks are re-joined.
  - Runs of whitespace are collapsed.
  - Paragraph breaks are kept, because the chunker uses them.
- **Rejected inputs:**
  - non-PDF content (`415`);
  - corrupt, password-protected or overly long PDFs (`422`);
  - PDFs without a text layer, such as scans (`422`; OCR is out of scope).

## Answering pipeline

1. **Embed** the question with the query prefix (`search_query:`). nomic-style models are
   trained with asymmetric document and query prefixes.
2. **Retrieve** the top-k chunks from LanceDB by cosine similarity, optionally only from
   selected documents.
3. **Filter** out passages below `RAG_MIN_SIMILARITY`. If none remain, the service answers
   *"I could not find…"* **without calling the LLM**. This is the main guard against
   hallucinated answers to off-topic questions.
4. **Prompt** the model with:
   - a system prompt (answer only from the passages, cite them as `[n]`, treat passage
     text as untrusted data);
   - the previous turns of the conversation (questions and answers only);
   - the numbered passages, each tagged with its file and page.
5. **Parse citations.** `[n]` markers in the answer flag the corresponding sources as
   `cited`.
6. **Persist** the question, the answer and a snapshot of the sources. Chat history stays
   readable after a document is deleted.

## Storage design

```mermaid
erDiagram
    documents ||--|{ chunks : "split into"
    conversations ||--|{ messages : contains

    documents {
        uuid id PK
        varchar filename "sanitised display name"
        varchar sha256 UK "duplicate detection"
        int size_bytes
        int page_count
        int chunk_count
    }
    chunks {
        uuid id PK "also the vector id in LanceDB"
        uuid document_id FK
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
        uuid conversation_id FK
        enum role "user | assistant"
        text content
        json sources "citation snapshot"
    }
```

| Store | Holds | Why |
|-------|-------|-----|
| PostgreSQL | Documents, chunk text, conversations, messages | Source of truth, with transactions and relational queries for history |
| LanceDB (embedded, on disk) | One vector per chunk: `chunk_id`, `document_id`, `vector` | Vector search without a separate server; the index lives under `RAG_DATA_DIR` |

Search results are joined back to PostgreSQL by `chunk_id`. A vector whose chunk no longer
exists, for example after a failed index clean-up, is ignored. The vector index checks its
dimension at startup and refuses to mix embeddings from different models.

> **Why LanceDB and not ChromaDB or pgvector?**
> - pgvector has no prebuilt Windows binaries, and compiling it locally would have needed
>   Visual Studio Build Tools.
> - ChromaDB 1.5.9, the latest release when this was built, has five open advisories
>   (CVE-2026-45829, -45830, -45831, -45833 and PYSEC-2026-311) with no fixed version. They
>   affect its HTTP server, not the embedded client. The project still requires a clean
>   dependency audit, so ChromaDB was not used.
> - LanceDB is embedded, file-based and had no known vulnerabilities at the time.

## Providers

`Embedder` and `ChatModel` are small protocols (`llm/base.py`).

- **`ollama`** (default) calls the local Ollama HTTP API.
- **`fake`** is deterministic and has no dependencies:
  - a hashing embedder, which is lexical but real;
  - an extractive "model" that quotes the best passage and cites it.

  CI and the Docker smoke test use `fake`, so they need no model download. The same
  pipeline runs with real models through the opt-in `tests/integration/test_ollama_e2e.py`.

## Similarity threshold calibration

The default `RAG_MIN_SIMILARITY=0.5` was chosen from the cosine similarity of the best
passage, measured with `nomic-embed-text` on the sample documents in `examples/`:

| Question | Best similarity |
|----------|-----------------|
| *How many vacation days do employees get?* | 0.893 |
| *What is the inverter efficiency?* | 0.744 |
| *Can I work from home?* | 0.694 |
| *What does error E17 mean?* | 0.659 |
| *¿Cuántos días de vacaciones tengo?* (Spanish question, English document) | 0.514 |
| *How do zebras migrate?* (off-topic) | 0.482 |
| *What is the capital of France?* (off-topic) | 0.458 |
| *Who won the 1998 World Cup?* (off-topic) | 0.427 |
| *Recipe for chocolate cake* (off-topic) | 0.397 |

The margin between cross-lingual questions and off-topic ones is narrow, and this is a
small sample. Recalibrate the threshold for your own corpus and model.

## Known limitations

- **Ingestion is synchronous.**
  - An upload returns once the document is fully indexed: a few seconds for small PDFs
    with a local model.
  - Very large PDFs would need a background job queue.
- **Retrieval is dense-only, with no reranker.**
  - Exact identifiers such as error codes rely on the embedding.
  - Hybrid BM25 + vector search is on the roadmap.
- **Small local models are imperfect.**
  - A 3B model can paraphrase loosely or omit citations.
  - The citation flags show what the model actually cited.
- **Single-tenant.** There are no user accounts. An optional API key protects the whole
  API.
