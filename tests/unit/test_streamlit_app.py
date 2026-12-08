"""Runs the Streamlit script headlessly (AppTest) against a mocked API."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

SCRIPT = str(Path(__file__).resolve().parents[2] / "ui" / "streamlit_app.py")
API = "http://localhost:8000"
DOCUMENT = {
    "id": "11111111-1111-1111-1111-111111111111",
    "filename": "handbook.pdf",
    "sha256": "0" * 64,
    "size_bytes": 1000,
    "page_count": 3,
    "chunk_count": 3,
    "created_at": "2026-12-08T10:00:00Z",
}
SOURCE = {
    "number": 1,
    "document_id": DOCUMENT["id"],
    "filename": "handbook.pdf",
    "page": 1,
    "chunk_id": "22222222-2222-2222-2222-222222222222",
    "text": "Every employee receives 25 vacation days per year.",
    "similarity": 0.89,
    "cited": True,
}


@pytest.fixture
def api():
    with respx.mock(base_url=API, assert_all_called=False) as mock:
        mock.get("/health").respond(json={"status": "ok", "llm": "ok", "indexed_chunks": 3})
        mock.get("/api/v1/documents").respond(
            json={"items": [DOCUMENT], "total": 1, "limit": 100, "offset": 0}
        )
        yield mock


def test_renders_status_and_documents(api):
    app = AppTest.from_file(SCRIPT, default_timeout=30).run()
    assert not app.exception
    sidebar = " ".join(m.value for m in app.sidebar.markdown)
    assert "indexed chunks:** 3" in sidebar
    assert any("handbook.pdf (3 p.)" in m.value for m in app.sidebar.markdown)


def test_chat_shows_answer_and_cited_sources(api):
    chat = api.post("/api/v1/chat").respond(
        json={
            "conversation_id": "33333333-3333-3333-3333-333333333333",
            "message_id": "44444444-4444-4444-4444-444444444444",
            "answer": "Employees get 25 vacation days [1].",
            "grounded": True,
            "sources": [SOURCE],
        }
    )
    app = AppTest.from_file(SCRIPT, default_timeout=30).run()
    app.chat_input[0].set_value("How many vacation days?").run()

    assert not app.exception
    assert chat.called
    rendered = " ".join(m.value for m in app.markdown)
    assert "Employees get 25 vacation days [1]." in rendered
    assert "handbook.pdf, page 1" in rendered
    assert app.session_state.conversation_id == "33333333-3333-3333-3333-333333333333"


def test_shows_api_errors(api):
    api.post("/api/v1/chat").respond(
        503, json={"detail": "Language model service is unavailable", "code": "llm_unavailable"}
    )
    app = AppTest.from_file(SCRIPT, default_timeout=30).run()
    app.chat_input[0].set_value("Anything").run()
    assert [e.value for e in app.error] == ["Language model service is unavailable"]


def test_stops_when_api_is_unreachable():
    with respx.mock(base_url=API) as mock:
        mock.get("/health").mock(side_effect=httpx.ConnectError("refused"))
        app = AppTest.from_file(SCRIPT, default_timeout=30).run()
    assert "Cannot reach the API" in app.error[0].value
