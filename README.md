# Contract Q&A with RAG

[![tests](https://github.com/Ramij03/contract-qa-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/Ramij03/contract-qa-rag/actions/workflows/tests.yml)

Upload a contract, ask a question in plain English, get the answer **with the exact clause, section and page**,
every quote verified word for word against the contract. If the answer isn't there, it says so instead of guessing.
Evaluated on real contracts from the [CUAD dataset](https://www.atticusprojectai.org/cuad) (510 commercial contracts),
whose lawyer-labelled clauses double as the evaluation set. Runs with one command (`make demo`); every design decision
is written up in [`docs/decisions/`](docs/decisions/).

![An answer on the left; on the right, the cited clause with the quoted words highlighted](docs/images/answer.jpg)

## Results (held-out test set: 50 contracts never looked at while building)

| | |
|---|---|
| Answer correct, when it answers | **86%** (36 of 42), wrong 5%, partial 10% |
| Answerable questions refused ("not found") | 26%, traced: 9 retrieval misses, 5 LLM misses, 1 threshold |
| Off-topic questions refused | 100%, all before any LLM call |
| "Clause not in this contract" refused | 59% |
| Answers whose every claim is backed by its own verified quote | 92% |
| Cost / latency | ~2.4k tokens in, 195 out per question; p50 2.3 s |

Graded against CUAD lawyers' highlighted clauses ([`07-evals.md`](docs/decisions/07-evals.md),
[results](evals/results/)). **Biggest lever found:** passing 10 chunks to the LLM instead of 5 puts the right
clause in front of it 88% of the time instead of 78% (+1.4k tokens). Now the default; the table above was
measured with 5, so `make eval-generation` reruns it.

## Key findings

**0. Ablation: what actually moved retrieval** (120 held-out questions, 95% intervals in
[`07-evals.md`](docs/decisions/07-evals.md)):
- The context header ("Contract: … | Section: …" on every chunk) is the biggest win: **+41 points** when
  searching all contracts (27% → 68%), because a clause alone doesn't say which contract it's from.
- Clause-aware chunking vs fixed-size: **no measurable retrieval difference**; its value is whole clauses and
  section/page citations.
- BM25 hybrid helps within one contract (88% → 92%) but **hurts across contracts** (68% → 60%): it can't match
  the contract name and drags in other contracts' clauses. Fix: route to the named contract (deferred).
- The "not found" threshold, fitted on dev, refuses 94% of off-topic test questions and 2% of answerable ones.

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

## The app

Every citation opens the clause it came from, with the quoted words highlighted. Yellow means one thing only:
those words were found in the contract, digit for digit.

| Start: pick contracts, ask, or drop in a PDF | Dark mode, with how the answer was made |
|---|---|
| ![Start screen with the contract library](docs/images/start.jpg) | ![Dark mode answer about a liability cap](docs/images/dark.jpg) |

<p>
  <img src="docs/images/phone-answer.jpg" width="250" alt="Phone: answer with its source">
  <img src="docs/images/phone-clause.jpg" width="250" alt="Phone: the clause with the quote highlighted">
</p>

Each contract has a delete button, which removes its uploaded PDF and everything indexed from it.

If nothing in the contracts supports an answer, the app says so. If the model gives a quote that isn't in the
contract, the quote is dropped and the claim is marked, not hidden.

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
| Eval set, ablation, threshold, end-to-end grading | [07](docs/decisions/07-evals.md) |
| API, UI, Docker, upload safety, logging | [08](docs/decisions/08-app-and-ops.md) |

## Run it

**Everything in Docker** (Qdrant, the app, Inngest):
```bash
cp .env.example .env          # add GEMINI_API_KEY
make demo                     # builds, starts, loads 5 sample contracts
```
App http://localhost:8000 · API docs http://localhost:8000/docs · Inngest runs http://localhost:8288

Port 8000 taken? `make demo APP_PORT=8010`.

**Local development:**
```bash
uv sync
uv run pytest                                  # 78 tests; no API key or server needed
node --test tests/ui_text.test.mjs             # UI text logic (quote highlighting, names)
uv run uvicorn contract_rag.api:app --port 8000   # UI and API on http://localhost:8000
npx inngest-cli@latest dev -u http://localhost:8000/api/inngest   # only for uploads via the API/UI
```
Without Docker, Qdrant runs embedded in `./qdrant_local`. Ingest from the command line:
`uv run python -m contract_rag.ingest data/sample` (or `data/raw/cuad/CUAD_v1/full_contract_pdf --limit 20`).

**Evals** (download CUAD into `data/raw/cuad/` first):
```bash
uv run python evals/build_set.py          # frozen eval set (already committed)
uv run python evals/ingest_variants.py    # 120 contracts × 3 chunking variants (~20 min, local)
make eval-retrieval                       # ablation + threshold, local
make eval-generation                      # end to end: Gemini answers + Gemini judge, resumable
```

Inspect how any PDF is parsed: `uv run python -m contract_rag.parsing path/to/contract.pdf`

## Stack
Python 3.13 · uv · Qdrant · fastembed (arctic-embed-m dense, BM25 sparse, optional reranker) · Gemini · pymupdf4llm ·
FastAPI + Inngest (durable, per-batch ingestion steps) · HTML/CSS/JS front end with no build step · Docker Compose · pytest

## Limits (honest list)
- Embeddings run locally (~10 chunks/s on a laptop CPU, all 510 contracts ≈ 40 min).
- No auth: anyone who can reach the API can query every contract. Docker Compose binds every port to 127.0.0.1 for that reason.
- Aggregation questions across many contracts ("which contracts…?") aren't handled well yet.
- Scanned PDFs are rejected (no OCR).
- 26% of answerable questions got "not found" (measured with 5 chunks; mostly retrieval misses, now 10 chunks).
- The threshold can't catch "clause absent" questions (they look like real ones); the LLM catches 59% of them.
- The published end-to-end grades are by Claude Opus 5.5 with a written rubric (the Gemini judge ran out of
  free quota after 16; they agreed 13/16), not by a lawyer. `make eval-generation` regrades with Gemini.
- Citation checks prove the quote is real, not that the answer matches it (graded: 92% faithful).
- Cross-contract questions can miss clauses that use different wording ("without cause" vs "for convenience").
