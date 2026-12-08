"""PDF validation and per-page text extraction."""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf.errors import DependencyError, PdfReadError

from rag_assistant.core.errors import UnsupportedMediaTypeError, ValidationFailedError

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"

# "exam-\nple" -> "example": undo hyphenation at line breaks.
_HYPHENATED_BREAK = re.compile(r"(\w)-\n(\w)")
_INLINE_WHITESPACE = re.compile(r"[ \t\f\v\u00a0]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")


@dataclass(frozen=True, slots=True)
class PageText:
    number: int  # 1-based, as printed in citations
    text: str


def normalize_text(text: str) -> str:
    """Cleans extracted text while keeping paragraph breaks (used by the chunker)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = _HYPHENATED_BREAK.sub(r"\1\2", text)
    text = _INLINE_WHITESPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _MANY_NEWLINES.sub("\n\n", text).strip()


def extract_pages(content: bytes, max_pages: int) -> list[PageText]:
    """Returns the non-empty pages of a PDF.

    Raises 415 for non-PDF content and 422 for PDFs that are corrupt, encrypted, too long or
    have no extractable text (e.g. scanned images, which would need OCR).
    """
    if not content.startswith(PDF_MAGIC):
        raise UnsupportedMediaTypeError("Only PDF files are supported")
    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            try:
                decrypted = bool(reader.decrypt(""))
            except DependencyError:
                # AES-encrypted files need optional crypto support; treat them as protected.
                decrypted = False
            if not decrypted:
                raise ValidationFailedError("Password-protected PDFs are not supported")
        if len(reader.pages) > max_pages:
            raise ValidationFailedError(f"PDF has more than {max_pages} pages")
        pages = [
            PageText(number=index, text=normalize_text(page.extract_text() or ""))
            for index, page in enumerate(reader.pages, start=1)
        ]
    except ValidationFailedError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        logger.info("pdf_parse_failed", extra={"error": type(exc).__name__})
        raise ValidationFailedError("The file is not a valid PDF") from exc

    pages = [page for page in pages if page.text]
    if not pages:
        raise ValidationFailedError(
            "No extractable text found (scanned PDFs need OCR, which is not supported)"
        )
    return pages
