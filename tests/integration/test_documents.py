from __future__ import annotations

import httpx

from tests.support.pdf_factory import HANDBOOK, PRODUCT_MANUAL, make_pdf


async def upload(
    client: httpx.AsyncClient, pages: list[str], filename: str = "handbook.pdf"
) -> httpx.Response:
    return await client.post(
        "/api/v1/documents",
        files={"file": (filename, make_pdf(pages), "application/pdf")},
    )


async def test_upload_indexes_document(client, app):
    response = await upload(client, HANDBOOK, "Employee Handbook.pdf")
    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "Employee Handbook.pdf"
    assert body["page_count"] == 3
    assert body["chunk_count"] >= 3
    assert len(body["sha256"]) == 64
    assert await app.state.store.count() == body["chunk_count"]


async def test_duplicate_upload_is_rejected(client):
    first = await upload(client, HANDBOOK)
    second = await upload(client, HANDBOOK, "copy.pdf")
    assert second.status_code == 409
    assert first.json()["id"] in second.json()["detail"]


async def test_rejects_non_pdf_and_bad_pdfs(client):
    not_pdf = await client.post(
        "/api/v1/documents", files={"file": ("notes.pdf", b"MZ executable", "application/pdf")}
    )
    assert not_pdf.status_code == 415
    assert not_pdf.json()["code"] == "unsupported_media_type"

    corrupt = await client.post(
        "/api/v1/documents", files={"file": ("x.pdf", b"%PDF-1.4 garbage", "application/pdf")}
    )
    assert corrupt.status_code == 422

    scanned = await upload(client, ["", ""], "scan.pdf")
    assert scanned.status_code == 422
    assert "OCR" in scanned.json()["detail"]

    missing = await client.post("/api/v1/documents")
    assert missing.status_code == 422


async def test_rejects_oversized_upload(client, app):
    settings = app.state.settings
    original = settings.max_upload_mb
    settings.max_upload_mb = 1
    try:
        big = b"%PDF-1.4\n" + b"0" * (1024 * 1024 + 10)
        response = await client.post(
            "/api/v1/documents", files={"file": ("big.pdf", big, "application/pdf")}
        )
    finally:
        settings.max_upload_mb = original
    assert response.status_code == 413
    assert response.json()["code"] == "payload_too_large"


async def test_list_get_and_inspect_chunks(client):
    handbook = (await upload(client, HANDBOOK)).json()
    await upload(client, PRODUCT_MANUAL, "manual.pdf")

    listing = (await client.get("/api/v1/documents?limit=1")).json()
    assert listing["total"] == 2
    assert len(listing["items"]) == 1
    assert listing["items"][0]["filename"] == "manual.pdf"  # newest first

    fetched = await client.get(f"/api/v1/documents/{handbook['id']}")
    assert fetched.json()["filename"] == "handbook.pdf"

    chunks = (await client.get(f"/api/v1/documents/{handbook['id']}/chunks?limit=100")).json()
    assert chunks["total"] == handbook["chunk_count"]
    assert [c["ordinal"] for c in chunks["items"]] == list(range(handbook["chunk_count"]))
    assert {c["page"] for c in chunks["items"]} == {1, 2, 3}


async def test_delete_removes_rows_and_vectors(client, app):
    document = (await upload(client, HANDBOOK)).json()
    other = (await upload(client, PRODUCT_MANUAL, "manual.pdf")).json()

    assert (await client.delete(f"/api/v1/documents/{document['id']}")).status_code == 204
    assert (await client.get(f"/api/v1/documents/{document['id']}")).status_code == 404
    assert await app.state.store.count() == other["chunk_count"]
    assert (await client.delete(f"/api/v1/documents/{document['id']}")).status_code == 404


async def test_unknown_and_malformed_ids(client):
    assert (
        await client.get("/api/v1/documents/00000000-0000-0000-0000-000000000000")
    ).status_code == 404
    assert (await client.get("/api/v1/documents/not-a-uuid")).status_code == 422
