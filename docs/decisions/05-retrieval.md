# 05 — Retrieval: hybrid search, and the reranker that made things worse

Code: `src/contract_rag/retrieval.py` · Tests: `tests/test_retrieval.py` · Eval: `evals/reranker_eval.py`

## Pipeline
```
question ─┬─ dense (Gemini, RETRIEVAL_QUERY) → top 40 by meaning ─┐
          └─ BM25 (fastembed)                → top 40 by words  ──┴─ RRF fusion → 30 candidates
                                [switch, off by default] cross-encoder rerank
          → best 5 chunks → whole sections (parents), one per section, ≤ 24k chars
          → abstain ("not found") if the best match is weak
```
One Qdrant request does both searches and the fusion (`prefetch` + `FusionQuery(RRF)`),
optionally filtered to chosen contracts (`doc_id` payload index).

## The finding: measure before you add
Popular RAG advice says "add a reranker". So I measured it before turning it on, twice.

**Setup:** 60 lawyer-labelled CUAD questions that have an answer (e.g. *"Which state/country's law
governs the interpretation of the contract?"*), over 20 ingested contracts, each search filtered to the
question's own contract. **Hit@5** = the gold answer text appears in the top-5 retrieved sections.
Every setup re-orders *the same* 30 hybrid-search candidates, so only the reranker differs.

**Run 2: reproducible** (`evals/reranker_eval.py --n 60`, local arctic-embed-m, results in
`evals/results/reranker_2026-12-11.md`):

| Setup | Reranker reads | Hit@5 | Added latency (CPU) |
|---|---|---|---|
| **Hybrid search, no reranker** | - | **83%** (50/60) | 0 |
| + MiniLM-L-12 | header + text | 87% (52/60) | ~0.95 s |
| + MiniLM-L-12 | text only | 85% (51/60) | ~0.74 s |
| + bge-reranker-base | header + text | 72% (43/60) | ~2.2 s |
| + bge-reranker-base | text only | 73% (44/60) | ~1.9 s |

**Run 1: exploratory** (first version of the same script, Gemini embeddings, a different random 60 questions):
hybrid 88%, MiniLM 82%, bge 67%.

**What the two runs say together** (60 questions ≈ ±8 points of noise):
- **bge-reranker-base hurts, clearly and consistently:** −10 and −21 points, ~2 s slower. Not noise.
- **MiniLM is a wash:** −6 points in one run, +4 in the other. A gain that doesn't reproduce isn't worth
  ~1 s per question.
- **The header isn't the cause** (hypothesis 1 rejected): reranking plain text changes 1 question.

**Decision:** reranker **off by default**, kept as a switch (`USE_RERANK=1` in `.env`, or
`retrieve(..., use_rerank=True)`). When off, no reranker model is loaded.

**Remaining hypotheses for why rerankers don't help here:**
1. Domain: both were trained on web search (MS MARCO) and general Q&A, not contract clauses.
2. Question style: CUAD "questions" describe a clause category rather than ask a natural question.
3. Hybrid search is already strong *within one contract* (~40 chunks): there's little left to re-order.

**Not claimed:** "local beats Gemini" or the reverse. The two runs used different question samples;
a fair comparison needs the same questions on both (blocked on Gemini's free quota).
The conclusion is "**these rerankers didn't help on this data, so they're off until one does**", not
"rerankers are bad". Phase 7 re-tests on 150 questions over 100 contracts.

## Other choices
| Decision | Why |
|---|---|
| **RRF** fusion (rank-based) | Cosine (0..1) and BM25 (0..∞) aren't on the same scale; RRF only uses each list's ranks: `Σ 1/(60 + rank)`. A chunk ranked well by both searches wins |
| 40 per search → 30 fused → 5 kept | Wide cheap net, small precise result; 5 sections ≈ the LLM's context budget |
| Children → parents, deduped | Search on small chunks (precise), answer from whole clauses (complete). Two hits in one clause = send it once |
| 24k-char context cap | ≈6k tokens: enough for 5 clauses, bounded cost per question |
| **Abstain** without a reranker uses **cosine similarity** | RRF scores only encode order, so they can't say "nothing relevant". Cosine of question vs best chunk can, and costs nothing (vectors come back with the search). With the reranker on, its own score is used. Both thresholds are placeholders (never abstain) until Phase 7 tunes them on answerable vs unanswerable CUAD questions |
| Cross-encoder model files in `.models/` | fastembed's default is the OS temp folder, wiped on reboot (1 GB re-download) |

## Real-data observations
Local model, all 20 contracts, no filter:
| Question | Top similarity | Top sections found |
|---|---|---|
| "Is there a cap on liability?" | 0.311 | `6.2 LIMITATION OF LIABILITY`, `14. LIMITATION OF LIABILITY` |
| "Can the agreement be terminated for convenience…?" | 0.423 | `5.2 Either party may terminate…`, `Section 8.2 Termination by Either Party` |
| "Which contracts are governed by New York law?" | 0.467 | `Section 14.7 Dispute Resolution`, `13. MISCELLANEOUS` |
| "What is the recipe for chocolate cake?" (off-topic) | **0.187** | unrelated |
- Search takes ~20 ms once warm.
- Similarity separates on- from off-topic (0.31-0.47 vs 0.19), but the gap is narrow: the abstain threshold
  must be tuned on real unanswerable questions (Phase 7), not guessed.
- **Aggregation questions** ("*which* contracts are governed by NY law?") need every contract's governing-law
  clause, but retrieval returns the 5 best sections overall. A known RAG limit; handled later by per-contract
  metadata (e.g. extracted governing law), not by retrieving more.
- Earlier, with Gemini: "Section 14.7" → `14.7 Limitation of Liability` from both searches.
- "Can either party recover lost profits?" → `15.5 Enforcement` ranked first by *every* setup, including
  both rerankers; `14.7 Limitation of Liability` second or third. The answer is still in the top 5, so the
  LLM sees it.

## Known limits
- Thresholds are uncalibrated until Phase 7.
- No query rewriting / multi-query (deferred).
- Embedded Qdrant is single-process: run evals and the API one at a time, or use the server.
