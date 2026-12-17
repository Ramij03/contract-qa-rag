from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient

from contract_rag import ingest, retrieval
from contract_rag.store import ContractStore
from test_ingest import CLAUSE, make_pdf

TOPICS = ["terminat", "liab", "confidential", "supplier", "swallow"]  # every test clause mentions "Supplier"


def fake_dense(text: str) -> list[float]:
    """Toy 'meaning' vector: one dimension per topic word, plus a tiny constant so it's never all zeros."""
    t = text.lower()
    return [1.0 if w in t else 0.0 for w in TOPICS] + [0.01] + [0.0] * (768 - len(TOPICS) - 1)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest, "embed_documents", lambda texts: [fake_dense(t) for t in texts])
    monkeypatch.setattr(retrieval, "embed_query", fake_dense)
    monkeypatch.setattr(ingest, "too_long", lambda text: False)
    s = ContractStore(client=QdrantClient(":memory:"))
    ingest.ingest_pdf(make_pdf(tmp_path / "acme.pdf", [
        ("1. DEFINITIONS", CLAUSE),
        ("2. LIMITATION OF LIABILITY", "Neither party is liable for lost profits. " + CLAUSE),
        ("3. TERMINATION", "Either party may terminate on 30 days notice. " + CLAUSE),
    ]), store=s)
    ingest.ingest_pdf(make_pdf(tmp_path / "beta.pdf", [
        ("1. TERMINATION", "Beta may terminate for convenience. " + CLAUSE),
    ]), store=s)
    return s


def test_hybrid_search_ranks_matching_clause_first(store):
    hits = retrieval.hybrid_search(store, "When can a party terminate?", doc_ids=["acme"])
    assert hits[0].payload["section_title"].startswith("3. TERMINATION")
    assert {h.payload["doc_id"] for h in hits} == {"acme"}  # filter applied to both searches


def test_bm25_side_finds_exact_words_dense_misses(store):
    # "lost profits" has no topic dimension in fake_dense, so only BM25 can find it; fusion must keep it
    hits = retrieval.hybrid_search(store, "lost profits")
    assert hits[0].payload["section_title"].startswith("2. LIMITATION")


def _point(parent, text_len=100, title="t"):
    return SimpleNamespace(id=parent, payload={
        "parent_id": parent, "parent_text": "x" * text_len, "text": "chunk", "doc_id": "d", "doc_title": "D",
        "section_id": parent, "section_title": title, "parent_page_start": 1, "parent_page_end": 2,
    })


def test_to_sources_orders_dedupes_and_budgets():
    pts = [_point("a"), _point("b"), _point("a"), _point("c", text_len=900)]
    srcs = retrieval.to_sources(pts, [0.5, 3.0, 2.0, 1.0], k=4, max_chars=1000)
    assert [s.section_id for s in srcs] == ["b", "a"]  # by score; 2nd "a" chunk merged; "c" over budget
    assert srcs[1].score == 2.0  # a section keeps its best chunk's score


def test_default_is_hybrid_without_reranker(store, monkeypatch):
    def boom(q, texts):
        raise AssertionError("reranker must not run by default")
    monkeypatch.setattr(retrieval, "rerank", boom)
    r = retrieval.retrieve("When can a party terminate?", doc_ids=["acme"], store=store)
    assert not r.reranked and "rerank" not in r.timings_ms
    top = r.sources[0]
    assert top.section_title.startswith("3. TERMINATION") and "30 days notice" in top.text
    assert top.page_start == 3  # parent pages, for citations
    assert 0 < top.similarity <= 1


def test_reranker_switch_reorders(store, monkeypatch):
    # fake reranker that prefers the definitions clause, to prove its order is the one used
    monkeypatch.setattr(retrieval, "rerank", lambda q, texts: [5.0 if "DEFINITIONS" in t else -1.0 for t in texts])
    r = retrieval.retrieve("When can a party terminate?", doc_ids=["acme"], store=store, use_rerank=True)
    assert r.reranked and "rerank" in r.timings_ms
    assert r.sources[0].section_title.startswith("1. DEFINITIONS")


def test_abstains_on_low_rerank_score(store, monkeypatch):
    monkeypatch.setattr(retrieval, "rerank", lambda q, texts: [-8.0] * len(texts))
    r = retrieval.retrieve("What is the airspeed of a swallow?", store=store, use_rerank=True)
    assert r.abstain


def test_abstains_on_low_similarity_without_reranker(store, monkeypatch):
    monkeypatch.setattr(retrieval, "SIMILARITY_ABSTAIN_BELOW", 0.5)
    # fake_dense gives an off-topic question only the constant dimension: low cosine to every clause
    weak = retrieval.retrieve("What is the airspeed of a swallow?", store=store)
    strong = retrieval.retrieve("terminate", doc_ids=["acme"], store=store)
    assert weak.abstain and weak.top_similarity < 0.5
    assert not strong.abstain and strong.top_similarity >= 0.5
