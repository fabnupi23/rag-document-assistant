import itertools
from typing import ClassVar

import pytest

from rag_assistant.core.errors import UnsupportedMediaTypeError, ValidationFailedError
from rag_assistant.ingestion.chunking import chunk_pages, split_text
from rag_assistant.ingestion.pdf import PageText, extract_pages, normalize_text
from rag_assistant.services.documents import display_name
from tests.support.pdf_factory import HANDBOOK, make_pdf


class TestNormalizeText:
    def test_rejoins_hyphenated_words_and_collapses_spaces(self):
        raw = "Photo-\nvoltaic   panels\t produce\r\n\r\n\r\n\r\nenergy\x00."
        assert normalize_text(raw) == "Photovoltaic panels produce\n\nenergy."

    def test_keeps_paragraph_breaks(self):
        assert normalize_text("  a  \n\n  b ") == "a\n\nb"


class TestExtractPages:
    def test_extracts_text_per_page_with_numbers(self):
        pages = extract_pages(make_pdf(HANDBOOK), max_pages=10)
        assert [p.number for p in pages] == [1, 2, 3]
        assert "25 vacation days" in pages[0].text
        assert "full-disk encryption" in pages[2].text

    def test_skips_blank_pages(self):
        pages = extract_pages(make_pdf(["First page text.", "", "Third page text."]), 10)
        assert [p.number for p in pages] == [1, 3]

    def test_rejects_non_pdf_content(self):
        with pytest.raises(UnsupportedMediaTypeError):
            extract_pages(b"MZ\x90\x00 not a pdf", 10)

    def test_rejects_corrupt_pdf(self):
        with pytest.raises(ValidationFailedError, match="not a valid PDF"):
            extract_pages(b"%PDF-1.7\n this is garbage", 10)

    def test_rejects_pdf_without_text(self):
        with pytest.raises(ValidationFailedError, match="OCR"):
            extract_pages(make_pdf(["", ""]), 10)

    def test_enforces_page_limit(self):
        with pytest.raises(ValidationFailedError, match="more than 2 pages"):
            extract_pages(make_pdf(["a.", "b.", "c."]), 2)

    def test_rejects_encrypted_pdf(self):
        from io import BytesIO

        from pypdf import PdfReader, PdfWriter

        writer = PdfWriter()
        writer.append(PdfReader(BytesIO(make_pdf(["Secret text."]))))
        writer.encrypt(user_password="hunter2-password", algorithm="RC4-128")
        buffer = BytesIO()
        writer.write(buffer)
        with pytest.raises(ValidationFailedError, match="Password-protected"):
            extract_pages(buffer.getvalue(), 10)

    def test_rejects_aes_encrypted_pdf_without_crashing(self, monkeypatch):
        from pypdf.errors import DependencyError

        class AesProtected:
            is_encrypted = True
            pages: ClassVar[list[object]] = []

            def __init__(self, _stream):
                pass

            def decrypt(self, _password):
                raise DependencyError("cryptography>=3.1 is required for AES algorithm")

        monkeypatch.setattr("rag_assistant.ingestion.pdf.PdfReader", AesProtected)
        with pytest.raises(ValidationFailedError, match="Password-protected"):
            extract_pages(b"%PDF-1.7 aes", 10)


class TestSplitText:
    def test_short_text_is_a_single_chunk(self):
        assert split_text("Just one sentence.", 100, 10) == ["Just one sentence."]

    def test_chunks_respect_size_and_sentence_boundaries(self):
        text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(40))
        chunks = split_text(text, 200, 40)
        assert len(chunks) > 1
        assert all(len(c) <= 200 for c in chunks)
        assert all(c.endswith(".") for c in chunks)

    def test_consecutive_chunks_overlap(self):
        text = " ".join(f"Fact {i} is important." for i in range(60))
        chunks = split_text(text, 150, 50)
        for previous, current in itertools.pairwise(chunks):
            first_words = " ".join(current.split()[:3])
            assert first_words in previous

    def test_without_overlap_text_is_not_duplicated(self):
        text = " ".join(f"word{i}" for i in range(500))
        chunks = split_text(text, 120, 0)
        assert " ".join(chunks).split() == text.split()

    def test_hard_splits_overlong_tokens(self):
        chunks = split_text("x" * 450, 200, 0)
        assert [len(c) for c in chunks] == [200, 200, 50]

    def test_rejects_overlap_not_smaller_than_size(self):
        with pytest.raises(ValueError, match="overlap"):
            split_text("text", 100, 100)


def test_chunk_pages_tracks_page_numbers_and_ordinals():
    pages = [PageText(1, "Alpha. " * 60), PageText(4, "Beta. " * 10)]
    chunks = chunk_pages(pages, 200, 20)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert {c.page for c in chunks} == {1, 4}
    assert chunks[-1].page == 4


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("report.pdf", "report.pdf"),
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\me\\Informe año.pdf", "Informe año.pdf"),
        ("evil\u202e\x07.pdf", "evil.pdf"),
        ("", "document.pdf"),
        (None, "document.pdf"),
    ],
)
def test_display_name_is_sanitised(raw, expected):
    assert display_name(raw) == expected
