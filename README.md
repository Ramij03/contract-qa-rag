# Contract Q&A with RAG

Ask questions about commercial contracts and get answers grounded in the exact clause, with
contract, section and page citations. Built on 510 real contracts from the
[CUAD dataset](https://www.atticusprojectai.org/cuad), whose lawyer-labelled answers double as the evaluation set.

> **Status: in progress.** Ingestion, retrieval and cited answers (`POST /query`) are built and tested;
> the full eval suite and UI are next. Every design decision is written up in [`docs/decisions/`](docs/decisions/).

## Key findings so far

**1. The popular technique didn't help.** Rerankers are standard RAG advice. I measured two, twice,
on lawyer-labelled CUAD questions (60 per run, 20 contracts):

| Setup | Answer in top 5 (run 2, reproducible) | Run 1 | Added latency |
|---|---|---|---|
| **Hybrid search (dense + BM25), no reranker** | **83%** | 88% | 0 |
| + MiniLM-L-12 reranker | 87% | 82% | ~0.9 s |
| + bge-reranker-base | 72% | 67% | ~2 s |

bge hurt in both runs by 10+ points; MiniLM's effect flipped sign between runs (within the ±8-point noise of
60 questions) and costs ~1 s. So the reranker ships **off**, behind a switch.
Details, caveats, hypotheses: [`05-retrieval.md`](docs/decisions/05-retrieval.md).
Reproduce: `uv run python evals/reranker_eval.py --n 60`.

**2. Every citation is checked against the source text.** The LLM must quote the contract exactly; code
verifies each quote is really in the cited section, word for word and digit for digit (a first fuzzy version let
"sixty (60)" pass for "thirty (30)"; a test caught it). An answer with no verifiable quote is flagged
`unsupported`, never shown as fact. When retrieval missed the right clauses, the system said "not found"
instead of inventing an answer, and the miss was traced to its cause
([`06-generation.md`](docs/decisions/06-generation.md)).

**3. Silent failures are the real risk, so each one has a check.** Three things that would have hurt quality
with no error: a missing query prefix the local model expects, chunks longer than the model's 512-token
input (3 of 846, cut off unseen; now split using the model's own tokenizer), and vectors from two models mixed
in one index (one collection per model). See [`03-embeddings.md`](docs/decisions/03-embeddings.md).

## How it works

```
PDF ─► parse (pymupdf4llm: headings + page numbers, header/footer removal, Unicode cleanup)
    ─► chunk by clause ("14.7 Limitation of Liability") → sections (parents) → chunks of ≤512 tokens, median ~260 (children)
         each chunk embedded with a header: "Contract: … | Section: … | p.41"
    ─► embed: snowflake-arctic-embed-m, local on CPU (768-d, dense) + BM25 (sparse), cached
         (Gemini gemini-embedding-001 available as a backend switch)
    ─► Qdrant: one point per chunk with both vectors; idempotent re-ingest (content hashes)

Question ─► dense + BM25 search ─► RRF fusion ─► top chunks ─► whole clauses ─► LLM answer with citations
            (optional reranker)                       └─ "not found" if the best match is weak
```

| Step | Decision doc |
|---|---|
| Project hygiene | [00](docs/decisions/00-hygiene.md) |
| PDF parsing & cleaning | [01](docs/decisions/01-parsing.md) |
| Clause-aware chunking, parent/child, context headers | [02](docs/decisions/02-chunking.md) |
| Embeddings (local vs Gemini), batching, padding, token limits, cache | [03](docs/decisions/03-embeddings.md) |
| Vector store & idempotent ingestion | [04](docs/decisions/04-store-and-ingestion.md) |
| Hybrid retrieval & the reranker experiment | [05](docs/decisions/05-retrieval.md) |
| Prompt, structured output, citation verification, `/query` | [06](docs/decisions/06-generation.md) |

## Run it

```bash
cp .env.example .env              # GEMINI_API_KEY only needed for answers (Phase 6) or EMBED_BACKEND=gemini
uv sync
uv run pytest                     # 61 tests; no API key or server (fetches the 88 KB BM25 vocabulary once)

# download CUAD (~100 MB) into data/raw/cuad/, then:
uv run python -m contract_rag.ingest data/raw/cuad/CUAD_v1/full_contract_pdf --limit 20
uv run python evals/reranker_eval.py --n 60

uv run uvicorn contract_rag.api:app --port 8000   # then:
curl -X POST localhost:8000/query -H 'content-type: application/json' \
     -d '{"question": "Is there a cap on liability?"}'
```

Qdrant runs embedded in `./qdrant_local` by default (no Docker needed). For a server:
`docker compose up -d` and set `QDRANT_URL=http://localhost:6333`.

Inspect how any PDF is parsed: `uv run python -m contract_rag.parsing path/to/contract.pdf`

## Stack
Python 3.13 · uv · Qdrant · fastembed (arctic-embed-m dense, BM25 sparse, optional reranker) · Gemini · pymupdf4llm ·
FastAPI + Inngest (durable, per-batch ingestion steps) · pytest

## Limits (honest list)
- Embeddings run locally (~10 chunks/s on a laptop CPU, all 510 contracts ≈ 40 min). The Gemini backend's free tier
  (100/min, 1000/day) is too small for the full dataset.
- Aggregation questions across many contracts ("which contracts…?") aren't handled well yet.
- Scanned PDFs are rejected (no OCR).
- Retrieval thresholds for "not found" are not calibrated yet (Phase 7), so off-topic questions still reach the LLM
  (which then answers "not found").
- Citation checks prove the quote is real, not that the answer matches it (Phase 7 measures that).
- Cross-contract questions can miss clauses that use different wording ("without cause" vs "for convenience").
