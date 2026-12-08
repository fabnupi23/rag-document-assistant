"""Splits page text into overlapping chunks that respect natural boundaries.

Text is split recursively on paragraph, line, sentence and word boundaries until every piece
fits ``size``; pieces are then packed greedily into chunks, and each new chunk starts with the
tail (about ``overlap`` characters, cut at a word boundary) of the previous one so that
sentences spanning a boundary remain retrievable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag_assistant.ingestion.pdf import PageText

_SEPARATORS = (
    re.compile(r"\n\s*\n"),  # paragraphs
    re.compile(r"\n"),  # lines
    re.compile(r"(?<=[.!?])\s+"),  # sentences
    re.compile(r"\s+"),  # words
)
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class TextChunk:
    ordinal: int
    page: int
    text: str


def _split(text: str, size: int, level: int = 0) -> list[str]:
    if len(text) <= size:
        return [text]
    if level == len(_SEPARATORS):
        # A single "word" longer than the chunk size: hard split.
        return [text[i : i + size] for i in range(0, len(text), size)]
    parts = [part.strip() for part in _SEPARATORS[level].split(text) if part.strip()]
    if len(parts) <= 1:
        return _split(text, size, level + 1)
    pieces: list[str] = []
    for part in parts:
        pieces.extend(_split(part, size, level + 1))
    return pieces


def _tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 else tail


def split_text(text: str, size: int, overlap: int) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    pieces = [_WHITESPACE.sub(" ", piece) for piece in _split(text.strip(), size)]
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + 1 + len(piece) <= size:
            current = f"{current} {piece}"
        else:
            chunks.append(current)
            tail = _tail(current, overlap)
            current = f"{tail} {piece}" if tail and len(tail) + 1 + len(piece) <= size else piece
    if current:
        chunks.append(current)
    return chunks


def chunk_pages(pages: list[PageText], size: int, overlap: int) -> list[TextChunk]:
    """Chunks each page separately so every chunk cites exactly one page."""
    chunks: list[TextChunk] = []
    for page in pages:
        for text in split_text(page.text, size, overlap):
            chunks.append(TextChunk(ordinal=len(chunks), page=page.number, text=text))
    return chunks
