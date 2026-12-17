"""Question -> the few contract sections most likely to hold the answer.

    question ─┬─ dense query  → top 40 by meaning ─┐
              └─ BM25 query   → top 40 by words  ──┴─ RRF fusion → 30 candidates
                                       [optional] cross-encoder rerank (off by default, see below)
                                                       → best 5 chunks
                                                       → swap each chunk for its whole section (parent), dedupe
                                                       → abstain if even the best match is weak

Why the reranker is off by default: on 120 held-out CUAD questions it didn't reliably help (MiniLM:
-4 points one-contract, +8 cross-contract, both within noise) and adds ~1 s; bge-reranker-base hurt in
every run. See docs/decisions/05-retrieval.md, 07-evals.md and evals/retrieval_eval.py.
"""

import math
import os
import time
from dataclasses import dataclass, field
from functools import cache

from qdrant_client import models

from contract_rag.embedding import MODEL_CACHE, embed_query, sparse_query
from contract_rag.store import DENSE, SPARSE, ContractStore

PREFETCH_K = 40  # per search type: wide net, cheap (vector search is fast)
FUSED_K = 30  # candidates after fusion (and for the reranker, whose cost grows linearly with this)
FINAL_K = 10  # chunks kept: 5 put the gold clause in front of the LLM 78% of the time, 10 → 88% (+1.4k tokens, 07-evals)
MAX_CONTEXT_CHARS = 24_000  # ≈6k tokens of parent sections sent to the LLM

USE_RERANK = os.getenv("USE_RERANK", "0") == "1"  # default for retrieve(); each call can override
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")

# "Not found" thresholds. Each signal has its own scale, so each has its own threshold.
# Similarity: fitted on the dev split to refuse ≤2% of answerable questions (evals/retrieval_eval.py).
# On test it refuses 94% of off-topic questions but only 6% of "clause absent" ones: those look like
# real contract questions, so the LLM's own "not found" has to catch them.
SIMILARITY_ABSTAIN_BELOW = float(os.getenv("SIMILARITY_ABSTAIN_BELOW", "0.269"))  # arctic-embed-m cosine
RERANK_ABSTAIN_BELOW = 0.0  # reranker logit; not calibrated (reranker off by default)


@dataclass(frozen=True)
class Source:
    """One contract section handed to the LLM, with what's needed to cite it."""
    doc_id: str
    doc_title: str
    section_id: str
    section_title: str
    page_start: int
    page_end: int
    text: str  # whole section (parent)
    matched_text: str  # the chunk that matched, for showing "why this was retrieved"
    score: float  # ranking score of its best chunk: RRF (no rerank) or reranker logit
    similarity: float  # cosine of question vs its best chunk: comparable across questions


@dataclass
class Retrieval:
    sources: list[Source]
    abstain: bool  # True = nothing relevant enough: don't ask the LLM, say "not found"
    top_similarity: float | None
    reranked: bool
    timings_ms: dict[str, float] = field(default_factory=dict)
    candidate_ids: list[str] = field(default_factory=list)  # fused order (for evals)


@cache
def _reranker():
    # imported and loaded only when reranking is on: the bge model is a 1 GB download
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(RERANK_MODEL, cache_dir=MODEL_CACHE)


def rerank(question: str, texts: list[str]) -> list[float]:
    # A cross-encoder reads question + passage *together*, so it can tell "liability is limited"
    # from "liability is unlimited". Bi-encoders (our dense vectors) compress each side alone first.
    return [float(s) for s in _reranker().rerank(question, texts)] if texts else []


def _cosine(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def _doc_filter(doc_ids: list[str] | None) -> models.Filter | None:
    if not doc_ids:
        return None
    return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids))])


def hybrid_search(store: ContractStore, question: str, doc_ids: list[str] | None = None,
                  limit: int = FUSED_K, dense_query: list[float] | None = None) -> list[models.ScoredPoint]:
    flt = _doc_filter(doc_ids)
    sq = sparse_query(question)
    return store.client.query_points(
        store.collection,
        prefetch=[
            models.Prefetch(query=dense_query or embed_query(question), using=DENSE, limit=PREFETCH_K, filter=flt),
            models.Prefetch(
                query=models.SparseVector(indices=sq.indices.tolist(), values=sq.values.tolist()),
                using=SPARSE, limit=PREFETCH_K, filter=flt,
            ),
        ],
        # Reciprocal Rank Fusion: score = Σ 1/(60 + rank) over both lists. Uses ranks, not raw scores,
        # because cosine (0..1) and BM25 (0..∞) aren't comparable. A chunk ranked well by both wins.
        # The price: RRF scores say nothing about *how* relevant a chunk is, only its order.
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit,
        with_payload=True,
        with_vectors=[DENSE],  # to compute real similarity for the "not found" check
    ).points


def to_sources(points: list[models.ScoredPoint], scores: list[float], sims: list[float] | None = None,
               k: int = FINAL_K, max_chars: int = MAX_CONTEXT_CHARS) -> list[Source]:
    """Best k chunks → their parent sections, one per section, within the context budget."""
    sims = sims or [0.0] * len(points)
    ranked = sorted(zip(scores, sims, points), key=lambda x: x[0], reverse=True)[:k]
    sources, seen, used = [], set(), 0
    for score, sim, p in ranked:
        pl = p.payload
        if pl["parent_id"] in seen:  # two chunks of the same clause: send the clause once
            continue
        if used + len(pl["parent_text"]) > max_chars and sources:
            break
        seen.add(pl["parent_id"])
        used += len(pl["parent_text"])
        sources.append(Source(
            doc_id=pl["doc_id"], doc_title=pl["doc_title"],
            section_id=pl["section_id"], section_title=pl["section_title"],
            page_start=pl["parent_page_start"], page_end=pl["parent_page_end"],
            text=pl["parent_text"], matched_text=pl["text"], score=score, similarity=sim,
        ))
    return sources


def retrieve(question: str, doc_ids: list[str] | None = None, store: ContractStore | None = None,
             use_rerank: bool | None = None) -> Retrieval:
    store = store or ContractStore()
    use_rerank = USE_RERANK if use_rerank is None else use_rerank

    t0 = time.perf_counter()
    qv = embed_query(question)
    points = hybrid_search(store, question, doc_ids, dense_query=qv)
    sims = [_cosine(qv, p.vector[DENSE]) for p in points]
    t1 = time.perf_counter()
    if use_rerank:
        scores = rerank(question, [p.payload["embed_text"] for p in points])
    else:
        scores = [p.score for p in points]  # fusion order
    t2 = time.perf_counter()

    sources = to_sources(points, scores, sims)
    top_sim = max(sims) if sims else None
    if not sources:
        abstain = True
    elif use_rerank:
        abstain = sources[0].score < RERANK_ABSTAIN_BELOW
    else:
        abstain = top_sim < SIMILARITY_ABSTAIN_BELOW

    timings = {"search": (t1 - t0) * 1000}
    if use_rerank:
        timings["rerank"] = (t2 - t1) * 1000
    return Retrieval(
        sources=sources, abstain=abstain, top_similarity=top_sim, reranked=use_rerank,
        timings_ms=timings, candidate_ids=[str(p.id) for p in points],
    )
