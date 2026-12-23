import pytest
from fastapi.testclient import TestClient

from contract_rag import api

PDF = b"%PDF-1.4\n...fake but starts like a PDF"


class FakeStore:
    collection = "c"

    def documents(self):
        return {"b-contract": 7, "a-contract": 3}

    def count(self):
        return 10


@pytest.fixture
def client(monkeypatch, tmp_path):
    sent = []

    async def fake_send(event):
        sent.append(event)
        return ["evt-1"]

    monkeypatch.setattr(api, "get_store", lambda: FakeStore())
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(api.inngest_client, "send", fake_send)
    c = TestClient(api.app)
    c.sent, c.dir = sent, tmp_path
    return c


def test_upload_saves_pdf_and_queues_ingestion(client):
    r = client.post("/ingest", files={"file": ("Acme Supply Agreement.pdf", PDF, "application/pdf")})
    assert r.status_code == 202 and r.json()["doc_id"] == "Acme Supply Agreement"
    assert (client.dir / "Acme Supply Agreement.pdf").read_bytes() == PDF
    assert client.sent[0].data == {"pdf-path": str(client.dir / "Acme Supply Agreement.pdf"), "doc-id": "Acme Supply Agreement"}


def test_upload_rejects_non_pdf_bytes_even_with_pdf_name(client):
    r = client.post("/ingest", files={"file": ("evil.pdf", b"<html>", "application/pdf")})
    assert r.status_code == 415 and not client.sent


def test_upload_rejects_too_large(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_MB", 0)
    r = client.post("/ingest", files={"file": ("a.pdf", PDF, "application/pdf")})
    assert r.status_code == 413


def test_doc_id_cannot_escape_the_upload_folder():
    assert api.safe_doc_id("../../etc/passwd.pdf") == "passwd"
    assert api.safe_doc_id("..pdf") == "contract"
    assert "/" not in api.safe_doc_id("a/b\\c<>.pdf")


def test_documents_sorted_with_counts(client):
    assert client.get("/documents").json() == [{"doc_id": "a-contract", "chunks": 3}, {"doc_id": "b-contract", "chunks": 7}]


def test_query_rejects_huge_doc_filter(client):
    r = client.post("/query", json={"question": "What is the notice period?", "doc_ids": ["x"] * 201})
    assert r.status_code == 422


def test_ui_is_served_without_shadowing_the_api(client):
    page = client.get("/")
    assert page.status_code == 200 and "Content-Security-Policy" in page.text
    for asset in ("style.css", "app.js", "text.mjs", "fonts/source-serif.woff2"):
        assert client.get(f"/{asset}").status_code == 200
    assert "javascript" in client.get("/text.mjs").headers["content-type"]  # browsers refuse modules with another type
    assert client.get("/documents").headers["content-type"] == "application/json"
