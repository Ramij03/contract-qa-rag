# 03 — Embeddings, batching, retries, "padding"

Code: `src/contract_rag/embedding.py` · Tests: `tests/test_embedding.py`

## Two kinds of vectors
| | Dense (`embed_documents` / `embed_query`) | Sparse (`sparse_documents` / `sparse_query`) |
|---|---|---|
| Model | Gemini `gemini-embedding-001`, API | BM25 via fastembed `Qdrant/bm25`, local, free |
| Looks like | 768 floats, every one non-zero | a few (word id → weight) pairs |
| Good at | meaning: "end the deal" ≈ "terminate" | exact words: "Section 14.7", "indemnification", party names |
| Bad at | exact numbers, rare names | synonyms, paraphrases |

Phase 5 searches both and fuses the results (hybrid search).

## Choices
| Decision | Why |
|---|---|
| **768 dims** (not 3072) | Gemini's model is Matryoshka-trained: the first 768 numbers carry most of the meaning. 4× less storage and faster search; the eval ablation will measure the quality cost |
| **L2-normalise** ourselves | Only full 3072-dim output comes normalised. Cosine similarity should compare direction; an un-normalised vector also breaks dot-product search |
| `RETRIEVAL_DOCUMENT` for chunks, **`RETRIEVAL_QUERY` for questions** | The model is trained asymmetrically: short questions and long passages are mapped so that a question lands near its answer. The tutorial used DOCUMENT for both (bug kept in the baseline for the ablation) |
| Embed `Chunk.embed_text` | Header (contract + section + pages) + text; see 02-chunking |
| **Batch ≤ 100** | Hard API limit, verified live: 101 texts → `400 INVALID_ARGUMENT: at most 100 requests can be in one batch` |
| Count check per batch | If the API ever returned fewer vectors than texts, every later vector would attach to the wrong chunk, silently. We fail loudly instead |
| **SDK built-in retries**: 8 attempts, exponential backoff 2s→60s with jitter, on 408/429/5xx | The SDK retries *nothing* by default. Its tenacity-based retry already does backoff + jitter, so no hand-written loop. 4xx errors (bad input) fail at once: retrying won't fix them |
| BM25 IDF at query time (Qdrant `modifier=IDF`, Phase 4) | fastembed stores term frequency; how rare a word is depends on the whole collection, which changes as contracts are added |

## Batching vs padding
- **Batching** = sending many texts in one request: fewer round trips, and quotas are per request.
- **Padding** = making all texts in a batch the same length in *tokens* so a GPU can process them as one
  matrix. It's an implementation detail of running a model yourself. With an API model, the provider
  tokenizes and pads; you never see it. fastembed (local BM25/reranker) pads each batch to its longest item for you.
- Our only job: keep chunks under the model's input limit (2048 tokens), or the excess is **silently cut off**.
  Chunks are ≤1400 chars ≈ 350 tokens, far under.

## Live results (one real contract, MacroGenics collaboration agreement, 169 chunks)
- Free tier quota is **100 texts/minute**, and each text in a batch counts. The second batch got `429`
  five times, backed off 2→4→8→16→32s, then succeeded. That's why attempts went from 6 to 8.
- Ingesting all 510 CUAD contracts (~28k chunks) on the free tier ≈ 280 batches ≈ 4.5 hours. A paid key
  removes that wait; ~28k chunks × ~350 tokens ≈ 10M tokens embedded once.
- "Section 14.7" → `14.7 Limitation of Liability` from both dense and BM25.
- "Can either party recover lost profits?" → `15.5 Enforcement` from both, **not** 14.7. A top-1 miss
  that motivates reranking (Phase 5); the evals will measure how often this happens.

## Known limits
- No cache yet: re-embedding unchanged chunks costs quota (`content_hash` will fix that).
- Ingestion is still sequential; with a paid key, a few batches in parallel would be faster.

## Update (Phase 5): daily quota, cache, smarter 429 handling
- The free tier also caps embeddings at **1000 texts per day**. Ingesting 20 contracts (846 chunks) plus
  test runs used it up; all 510 contracts (~28k chunks) would take ~28 days. Full-scale runs need a paid key.
- 429 now handled by our code, not the SDK: the server's `RetryInfo.retryDelay` says how long to wait.
  ≤120 s (per-minute limit) → wait exactly that (+ jitter) and retry. Longer (daily limit, e.g. 18 h)
  → raise `QuotaExhausted` immediately with a clear message, instead of hanging for minutes and then crashing.
  The SDK keeps retrying timeouts and 5xx with backoff.
- **Embedding cache** (`.cache/embeddings.sqlite`, key = model | dims | task type | text): every vector
  paid for is stored. Eval reruns and re-ingests after a chunk-schema change (when the text didn't change)
  cost zero API calls. Committed per batch, so a crash keeps what was already embedded.

## Update: dense embeddings now run locally (default)
**Why:** the Gemini free tier (100 texts/min, 1000/day) made the full dataset (~28k chunks) a ~28-day job.
A local model has no quota, no cost, no network, and contract text never leaves the machine.

**Choice: `snowflake/snowflake-arctic-embed-m`** via fastembed (ONNX, CPU), picked by use case:
| Need | arctic-embed-m |
|---|---|
| Short English question → matching contract passage (asymmetric retrieval) | Trained *only* for retrieval; general models (nomic, bge) also target clustering/similarity |
| Same shape as before | 768 dims, like our Gemini setup: storage, search, thresholds unchanged |
| Input length | 512 tokens; our chunks ≈ 260 tokens median (long-context models' 8k input would be wasted) |
| Runs on a laptop | 0.43 GB, ~10 chunks/s on CPU incl. parsing → all 510 contracts ≈ 40 min |
Not picked: bge-small (weaker), nomic/jina (long context we don't need), embeddinggemma/Qwen3 (1-2.4 GB, slower,
gains unverifiable without a bake-off). Gemini stays available: `EMBED_BACKEND=gemini`.

**Things that would have failed silently, and what guards them:**
1. **Query prefix.** arctic expects questions to start with `Represent this sentence for searching relevant
   passages: ` (documents get none). fastembed's `query_embed()` adds nothing: it just calls `embed()`.
   Our `embed_query` adds it; a test checks the exact text the model receives.
2. **Truncation.** Measured with the model's tokenizer: 3 of 846 chunks exceeded 512 tokens (max 625), so their
   ends were invisible to search. Causes: `<br>` inside table cells (several tokens each) and dense legal
   text at ~2.2 chars/token instead of ~4. Fixes: parser turns `<br>` into a space; the chunker now asks the
   model (`embedding.too_long`, i.e. fastembed `token_count` ≥ 512) and splits any chunk that doesn't fit.
   After re-ingest: 848 chunks, **0** over the limit.
3. **Mixing models.** Vectors from two models aren't comparable. Each model gets its own Qdrant collection
   (`contracts__snowflake-snowflake-arctic-embed-m__768`), and the embedding cache key includes the model.

**Padding is real now.** A local model processes a batch (32 texts) as one matrix, so shorter texts are padded
to the longest one; padding tokens are masked out, so they don't change results, only cost compute. Our chunks
are similar in length, so little is wasted. With an API model this happens on the provider's side.
