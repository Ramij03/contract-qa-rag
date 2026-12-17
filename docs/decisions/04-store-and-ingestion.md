# 04 — Vector store & ingestion

Code: `src/contract_rag/store.py`, `src/contract_rag/ingest.py`, `rag_ingest_pdf` in `api.py` · Tests: `tests/test_ingest.py`

## Data model (one Qdrant point per chunk)
```
id:      uuid5("doc_id:section_idx:chunk_idx")     ← same PDF → same ids → overwrite, not duplicate
vector:  { "dense": 768 floats, cosine,
           "bm25":  sparse {word_id: weight}, IDF applied by Qdrant }
payload: doc_id, doc_title, section_id, section_title, page_start, page_end,
         text, embed_text, parent_id, parent_text, content_hash
```
One collection, two **named vectors**: hybrid search (Phase 5) queries both in a single request.

## Choices
| Decision | Why |
|---|---|
| Named vectors `dense` + `bm25` in one collection | One point holds both views of a chunk; no second index to keep in sync |
| `modifier=IDF` on the sparse vector | Word rarity ("indemnification" is rare, "the" is everywhere) depends on the whole collection and changes as contracts are added; Qdrant computes it at search time |
| Payload index on `doc_id` | Fast "only this contract" filters and fast deletes, instead of scanning every point |
| Upsert in batches of 256, `wait=True` | Fewer round trips; `wait=True` returns only once data is stored and searchable, so an "ok" batch can't be lost |
| Length check in `upsert` | Chunks, dense and sparse lists must line up, or vectors attach to the wrong text |
| **Skip unchanged** (`content_hash` set equal) | Re-running ingest over 510 contracts costs zero API calls for ones already indexed. Matters a lot on a 100-texts/min free tier |
| **Delete, then insert** on change | If v2 of a contract has fewer chunks, v1's extra chunks would otherwise stay and be retrieved. Trade-off: the contract is briefly missing during re-ingest |
| `QDRANT_URL` = server URL, `:memory:`, or folder | Tests run in memory, dev runs embedded with no Docker, production uses a server. Same code |
| Embedded local mode by default | No Docker on this machine. It's single-process and brute-force search: fine to ~20k chunks, use the server beyond |

## Ingestion, two entry points, same functions
- **CLI** (bulk, e.g. CUAD): `uv run python -m contract_rag.ingest <folder> --limit 20`. Skips scanned PDFs with a warning, prints progress.
- **Inngest** (app uploads): event `rag/ingest_pdf` `{"pdf-path": ..., "doc-id": optional}`. Steps:
  `check-unchanged` → `delete-old` → `index-batch-0..N` (100 chunks each).
  A failed batch (e.g. rate limit) retries **alone**; finished batches are remembered and not re-embedded.
  Inngest re-runs the function body before each step, so parse+chunk is cached per file version (`lru_cache` on path + mtime).
  Step outputs are tiny (bools, counts), not chunk lists: Inngest stores step outputs and has size limits.

## Known limits
- Delete-then-insert isn't atomic (brief gap while a contract re-ingests).
- Each chunk stores its parent's text: simple, but duplicates storage.
- The tutorial query (`rag/query_pdf_ai`) still reads the old `docs_gemini` collection; Phases 5-6 replace it.
