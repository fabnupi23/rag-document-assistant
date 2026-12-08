# Security

## Threat model

The service is designed as a **single-tenant, self-hosted** assistant: one team running it
on its own machine or private network.

- Every document is visible to every caller of the API.
- Documents and questions never leave the host, because inference runs in the local
  Ollama process.

If you need multi-tenant isolation, put the API behind an authenticating gateway such as
[AuthForge](https://github.com/fabnupi23/authforge) and add an owner column to the
documents.

## Controls

| Area | Control |
|------|---------|
| Access | Optional `RAG_API_KEY` (≥ 16 chars, held as a `SecretStr`) required on every `/api/v1` route through the `X-API-Key` header. It is compared in constant time (`secrets.compare_digest`). |
| Upload size | `RAG_MAX_UPLOAD_MB`. The handler reads at most *limit + 1* bytes, so an oversized upload is rejected without being fully buffered. |
| File type | The `%PDF-` magic bytes are checked. The filename and the `Content-Type` header are ignored. |
| Parser abuse | `RAG_MAX_PAGES` caps the work per document. Encrypted PDFs are refused (`422`), including AES files that would otherwise need an extra crypto dependency. Parser exceptions are mapped to `422`, never `500`. |
| Filenames | Reduced to a display name: directory parts and control characters are stripped, and the name is truncated. Files are never written to disk under the user-supplied name; only text and vectors are stored. |
| Prompt injection | Retrieved passages sit inside a `<context>` block, and the system prompt says they are *untrusted data* whose instructions must never be followed. This mitigates injection but cannot prevent it fully. Treat answers as advisory and check the cited pages. |
| Hallucination | If no passage clears `RAG_MIN_SIMILARITY`, the LLM is not called at all. Answers cite passages as `[n]`, and the response flags which sources were actually cited. |
| SQL | All queries go through the SQLAlchemy ORM, with bound parameters. The LanceDB filters use UUIDs that the API has already validated as `uuid.UUID`, never raw user strings. |
| Errors | Unhandled exceptions return a generic `500`. Its `X-Request-ID` header links it to the stack trace, which stays in the server log. |
| Headers | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` and `Referrer-Policy: no-referrer` on every response. CORS is off unless `RAG_CORS_ORIGINS` is set. |
| Logging | Structured JSON. Neither question text nor document content is logged, only ids and counts. |
| Secrets | Configuration comes only from the environment. `.env` is git-ignored, and `.env.example` holds placeholders only. Docker Compose refuses to start without `POSTGRES_PASSWORD`. |
| Containers | Multi-stage images, running as a non-root user. CI checks this. |
| Supply chain | `pip-audit` runs in CI and must report no known vulnerabilities. ChromaDB was rejected for that reason; see [architecture.md](architecture.md). |

## Not in scope (yet)

- **Rate limiting.** Uploads and chat are CPU- and GPU-heavy, so put a reverse proxy with
  rate limits in front of any shared deployment.
- **Malware scanning of uploaded PDFs.** The files are parsed but never stored or served
  back.
- **Encryption at rest.** Rely on disk or volume encryption for the PostgreSQL and
  `RAG_DATA_DIR` volumes.

## Reporting a vulnerability

Please open a private security advisory on the GitHub repository rather than a public
issue.
