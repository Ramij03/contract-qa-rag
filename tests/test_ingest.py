import pymupdf
import pytest
from qdrant_client import QdrantClient, models

from contract_rag import ingest
from contract_rag.embedding import sparse_query
from contract_rag.store import DENSE, SPARSE, ContractStore

CLAUSE = "The Supplier shall deliver the Products in accordance with the terms set out herein. " * 12


def make_pdf(path, clauses):
    doc = pymupdf.open()
    for title, body in clauses:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 540, 770), f"{title}\n\n{body}", fontsize=10)
    doc.save(path)
    return path


@pytest.fixture
def store():
    return ContractStore(client=QdrantClient(":memory:"))


@pytest.fixture
def embed_calls(monkeypatch):
    calls = []

    def fake_embed(texts):
        calls.append(len(texts))
        return [[1.0] + [0.0] * 767 for _ in texts]

    monkeypatch.setattr(ingest, "embed_documents", fake_embed)
    monkeypatch.setattr(ingest, "too_long", lambda text: False)  # don't load the real model in unit tests
    return calls


@pytest.fixture
def pdf(tmp_path):
    return make_pdf(tmp_path / "acme.pdf", [
        ("1. DEFINITIONS", CLAUSE),
        ("2. LIMITATION OF LIABILITY", "Neither party is liable for lost profits. " + CLAUSE),
        ("3. TERMINATION", "Either party may terminate on 30 days notice. " + CLAUSE),
    ])


def test_ingest_stores_chunks_with_both_vectors_and_metadata(store, embed_calls, pdf):
    r = ingest.ingest_pdf(pdf, store=store)
    assert not r.skipped_unchanged and r.chunks == store.count("acme") > 0

    point = store.client.scroll(store.collection, limit=1, with_vectors=True)[0][0]
    assert set(point.vector) == {DENSE, SPARSE}
    assert {"doc_id", "section_title", "page_start", "text", "parent_text", "content_hash"} <= set(point.payload)


def test_reingest_unchanged_skips_embedding(store, embed_calls, pdf):
    ingest.ingest_pdf(pdf, store=store)
    calls_before = len(embed_calls)
    r = ingest.ingest_pdf(pdf, store=store)
    assert r.skipped_unchanged and len(embed_calls) == calls_before  # no API quota spent


def test_shorter_new_version_leaves_no_stale_chunks(store, embed_calls, pdf, tmp_path):
    ingest.ingest_pdf(pdf, store=store)
    before = store.count("acme")
    (tmp_path / "v2").mkdir()
    smaller = make_pdf(tmp_path / "v2" / "acme.pdf", [("1. DEFINITIONS", CLAUSE)])  # same doc_id, fewer clauses
    ingest.ingest_pdf(smaller, store=store)
    assert 0 < store.count("acme") < before


def test_delete_only_touches_one_contract(store, embed_calls, pdf, tmp_path):
    other = make_pdf(tmp_path / "beta.pdf", [("1. TERM", CLAUSE)])
    ingest.ingest_pdf(pdf, store=store)
    ingest.ingest_pdf(other, store=store)
    store.delete_document("acme")
    assert store.count("acme") == 0 and store.count("beta") > 0


def test_upsert_rejects_mismatched_lengths(store, pdf):
    chunks = ingest.load_chunks(pdf)
    with pytest.raises(ValueError):
        store.upsert(chunks, [[0.0] * 768], [])


def test_bm25_search_finds_the_clause(store, embed_calls, pdf):
    ingest.ingest_pdf(pdf, store=store)
    q = sparse_query("lost profits liability")
    hits = store.client.query_points(
        store.collection,
        query=models.SparseVector(indices=q.indices.tolist(), values=q.values.tolist()),
        using=SPARSE, limit=1, with_payload=True,
    ).points
    assert hits[0].payload["section_title"].startswith("2. LIMITATION OF LIABILITY")
