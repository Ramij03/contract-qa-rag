# 00 — Project hygiene

## What changed
- `.env` (API key), `qdrant_storage/`, `data/raw/`, `.eval_cache/` are gitignored; `.env.example` documents the needed vars.
- Code moved into one package, `src/contract_rag/`:
  - `api.py` (was `main.py`): FastAPI app + Inngest functions
  - `chunking.py` + `embedding.py` (was `data_loader.py`)
  - `store.py` (was `vector_db.py`): Qdrant wrapper, URL from `QDRANT_URL`
  - `models.py` (was `custom_types.py`): Pydantic data shapes
- Removed the broken stub `src/contract_answering_rag/` and the unused `openai` dependency; added `inngest`, which the code imported but was never declared.
- Fixed event name `rag/inggest_pdf` -> `rag/ingest_pdf`; `recreate_collection` (deprecated, and it *deletes* data) -> `create_collection`.

## Why
- A leaked API key in git history is permanent; ignore it before the first commit.
- One package = clean imports (`contract_rag.store`), testable modules, one place per responsibility.
- `models.py`, not `types.py`: a file named `types.py` shadows Python's built-in `types` module when run from its folder.

## Run
```
docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant
uv run uvicorn contract_rag.api:app --reload
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest
```
Send event `rag/ingest_pdf` with `{"pdf-path": "..."}`.

## Not done yet (on purpose)
Query embedding task type, batching, chunking: Phases 1-3.
