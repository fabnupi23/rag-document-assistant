"""Command-line helpers.

``rag-assistant check``           verify Ollama is reachable and the models are pulled
``rag-assistant ingest FILE...``  index PDFs without going through the HTTP API
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from rag_assistant.core.config import get_settings
from rag_assistant.core.errors import AppError
from rag_assistant.db.session import build_engine, build_session_factory
from rag_assistant.llm.factory import build_providers
from rag_assistant.services.documents import DocumentService
from rag_assistant.vectorstore.lance import LanceVectorStore


async def _check() -> int:
    settings = get_settings()
    providers = build_providers(settings)
    try:
        status = await providers.health.check()
    finally:
        await providers.aclose()
    for component, value in status.items():
        print(f"{component:<11} {value}")
    if any(value not in {"ok", "fake"} for value in status.values()):
        print(
            f"\nPull the models with:\n  ollama pull {settings.llm_model}\n"
            f"  ollama pull {settings.embedding_model}"
        )
        return 1
    return 0


async def _ingest(paths: list[Path]) -> int:
    settings = get_settings()
    providers = build_providers(settings)
    engine = build_engine(settings)
    store = LanceVectorStore(settings.vector_dir, settings.embedding_dim)
    failures = 0
    try:
        session_factory = build_session_factory(engine)
        for path in paths:
            async with session_factory() as session:
                service = DocumentService(session, store, providers.embedder, settings)
                try:
                    document = await service.ingest(path.name, path.read_bytes())
                except (AppError, OSError) as exc:
                    failures += 1
                    print(f"FAILED  {path}: {getattr(exc, 'message', exc)}")
                    continue
                print(
                    f"OK      {path.name}: {document.page_count} pages, "
                    f"{document.chunk_count} chunks (id {document.id})"
                )
    finally:
        await providers.aclose()
        await engine.dispose()
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-assistant")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Verify the LLM provider and models")
    ingest = commands.add_parser("ingest", help="Index one or more PDF files")
    ingest.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.command == "check":
        return asyncio.run(_check())
    return asyncio.run(_ingest(args.paths))


if __name__ == "__main__":
    sys.exit(main())
