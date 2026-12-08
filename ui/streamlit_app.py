"""Streamlit front end for the RAG Document Assistant API.

Run with: ``streamlit run ui/streamlit_app.py`` (the API must be running).
Configuration: RAG_API_URL (default http://localhost:8000) and optional RAG_API_KEY.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("RAG_API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.environ.get("RAG_API_KEY", "")
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}
TIMEOUT = httpx.Timeout(300.0, connect=5.0)  # local LLMs can take a while to answer


def api(method: str, path: str, **kwargs: Any) -> httpx.Response:
    return httpx.request(method, f"{API_URL}{path}", headers=HEADERS, timeout=TIMEOUT, **kwargs)


def error_message(response: httpx.Response) -> str:
    try:
        return str(response.json().get("detail", response.text))
    except ValueError:
        return response.text


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    cited = [s for s in sources if s.get("cited")] or sources
    with st.expander(f"Sources ({len(cited)})"):
        for source in cited:
            st.markdown(
                f"**[{source['number']}] {source['filename']}, page {source['page']}** "
                f"· similarity {source['similarity']:.2f}"
            )
            st.caption(source["text"][:600] + ("…" if len(source["text"]) > 600 else ""))


st.set_page_config(page_title="RAG Document Assistant", page_icon="📄", layout="wide")
st.title("📄 RAG Document Assistant")
st.caption("Ask questions about your PDFs. Answers cite the document and page they come from.")

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None
    st.session_state.messages = []

# ------------------------------------------------------------------- sidebar
with st.sidebar:
    try:
        health = api("GET", "/health").json()
        st.markdown(
            f"**API:** {health['status']} · **LLM:** {health['llm']} · "
            f"**indexed chunks:** {health['indexed_chunks']}"
        )
    except httpx.HTTPError:
        st.error(f"Cannot reach the API at {API_URL}")
        st.stop()

    st.subheader("Upload a PDF")
    upload = st.file_uploader("PDF document", type=["pdf"], label_visibility="collapsed")
    if upload is not None and st.button("Index document", type="primary"):
        with st.spinner("Extracting, chunking and embedding…"):
            response = api(
                "POST", "/api/v1/documents", files={"file": (upload.name, upload.getvalue())}
            )
        if response.status_code == 201:
            body = response.json()
            st.success(
                f"Indexed {body['filename']}: {body['page_count']} pages, "
                f"{body['chunk_count']} chunks"
            )
        else:
            st.error(error_message(response))

    st.subheader("Documents")
    documents = api("GET", "/api/v1/documents", params={"limit": 100}).json()["items"]
    names = {d["id"]: d["filename"] for d in documents}
    selected = st.multiselect(
        "Search only in",
        options=list(names),
        format_func=lambda doc_id: names[doc_id],
        placeholder="All documents",
    )
    for document in documents:
        col_name, col_delete = st.columns([5, 1])
        col_name.write(f"{document['filename']} ({document['page_count']} p.)")
        if col_delete.button("🗑", key=f"delete-{document['id']}", help="Delete document"):
            api("DELETE", f"/api/v1/documents/{document['id']}")
            st.rerun()

    if st.button("New conversation"):
        st.session_state.conversation_id = None
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------- chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources", []))

if question := st.chat_input("Ask something about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Searching and generating an answer…"):
        response = api(
            "POST",
            "/api/v1/chat",
            json={
                "question": question,
                "conversation_id": st.session_state.conversation_id,
                "document_ids": selected or None,
            },
        )
        if response.status_code == 200:
            body = response.json()
            st.session_state.conversation_id = body["conversation_id"]
            st.markdown(body["answer"])
            render_sources(body["sources"])
            st.session_state.messages.append(
                {"role": "assistant", "content": body["answer"], "sources": body["sources"]}
            )
        else:
            st.error(error_message(response))
