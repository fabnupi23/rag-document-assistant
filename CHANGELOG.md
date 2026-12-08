# Changelog

All notable changes to this project are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-08

### Added

- **PDF ingestion:**
  - per-page text extraction with normalisation;
  - recursive, page-scoped chunking with overlap;
  - SHA-256 duplicate detection;
  - limits on upload size and page count.
- **Embeddings and vector search:**
  - Ollama embeddings (`nomic-embed-text`);
  - a LanceDB vector index with cosine similarity and filtering by document.
- **Grounded chat:**
  - generation with `llama3.2:3b`;
  - inline `[n]` citations and cited-source flags;
  - a relevance threshold that skips the LLM when nothing relevant is found;
  - follow-up questions that use the conversation history.
- **REST API (`/api/v1`)** for documents, chunks, search, chat and conversations, plus
  `/health`.
- **Streamlit chat UI** with upload, a document filter and expandable sources.
- **CLI:** `rag-assistant check` and `rag-assistant ingest`.
- **Offline `fake` provider:** a hashing embedder and an extractive model, for tests and CI.
- **Persistence:** PostgreSQL through SQLAlchemy 2 (async), with Alembic migrations.
- **Packaging and CI:**
  - Docker images (API and UI) and a Docker Compose stack;
  - a GitHub Actions pipeline with lint, type checks, audit, tests and a Docker smoke test.
