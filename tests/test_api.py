import asyncio
from types import SimpleNamespace

import inngest
import pytest
from fastapi.testclient import TestClient

from contract_rag import api

PDF = b"%PDF-1.4\n...fake but starts like a PDF"


class FakeStore:
    collection = "c"

    def __init__(self):
        self.docs = {"b-contract": 7, "a-contract": 3}

    def documents(self):
        return self.docs

    def count(self, doc_id=None):
        return self.docs.get(doc_id, 0) if doc_id else sum(self.docs.values())

    def delete_document(self, doc_id):
        self.docs.pop(doc_id, None)


@pytest.fixture
def client(monkeypatch, tmp_path):
    sent = []

    async def fake_send(event):
        sent.append(event)
        return ["evt-1"]

    store = FakeStore()
    monkeypatch.setattr(api, "get_store", lambda: store)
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


def test_delete_removes_the_index_entries_and_the_saved_pdf(client):
    (client.dir / "a-contract.pdf").write_bytes(PDF)
    (client.dir / "b-contract.pdf").write_bytes(PDF)
    assert client.delete("/documents/a-contract").status_code == 204
    assert client.get("/documents").json() == [{"doc_id": "b-contract", "chunks": 7}]
    assert [f.name for f in client.dir.iterdir()] == ["b-contract.pdf"]
    assert client.delete("/documents/a-contract").status_code == 404  # already gone


def test_delete_works_without_a_saved_pdf(client):  # contracts loaded from the command line have none
    assert client.delete("/documents/b-contract").status_code == 204


def test_delete_cannot_reach_outside_the_upload_folder(client):
    outside = client.dir.parent / "secret.pdf"
    outside.write_bytes(PDF)
    for path in ("/documents/..%2Fsecret", "/documents/../secret", "/documents/%2E%2E%2Fsecret"):
        assert client.delete(path).status_code in (404, 405)
    assert outside.exists()


def test_delete_removes_only_the_exact_name(client):  # real names contain dots: "EX-10.1_…" is not "EX-10"
    for name in ("X_EX-10", "X_EX-10.1_Affiliate Agreement"):
        (client.dir / f"{name}.pdf").write_bytes(PDF)
    assert client.delete("/documents/X_EX-10.1_Affiliate%20Agreement").status_code == 204
    assert [f.name for f in client.dir.iterdir()] == ["X_EX-10.pdf"]


def test_deleting_a_contract_stops_its_queued_ingestion(client):
    """The PDF is gone, so the job must fail for good instead of retrying (or indexing it again)."""
    ctx = SimpleNamespace(event=SimpleNamespace(data={"pdf-path": str(client.dir / "gone.pdf"), "doc-id": "gone"}))
    with pytest.raises(inngest.NonRetriableError):
        asyncio.run(api.rag_ingest_pdf._handler(ctx))


def test_deleting_a_contract_mid_ingestion_does_not_bring_it_back(client, monkeypatch):
    pdf = client.dir / "new.pdf"
    pdf.write_bytes(PDF)
    store = api.get_store()

    async def run(_, step):
        return step()

    def deleted_while_embedding(store, batch):
        assert client.delete("/documents/new").status_code == 204
        store.docs["new"] = len(batch)  # the batch still lands afterwards

    monkeypatch.setattr(api, "load_chunks", lambda *a: [SimpleNamespace(doc_id="new")])
    monkeypatch.setattr(api, "is_unchanged", lambda *a: False)
    monkeypatch.setattr(api, "index_chunks", deleted_while_embedding)
    ctx = SimpleNamespace(event=SimpleNamespace(data={"pdf-path": str(pdf), "doc-id": "new"}), step=SimpleNamespace(run=run))
    asyncio.run(api.rag_ingest_pdf._handler(ctx))
    assert store.count("new") == 0
