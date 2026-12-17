import logging
from functools import cache

import inngest
import inngest.fast_api
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from contract_rag.embedding import BATCH_SIZE
from contract_rag.gemini import QuotaExhausted
from contract_rag.generation import AnswerResult, answer
from contract_rag.ingest import index_chunks, is_unchanged, load_chunks
from contract_rag.store import ContractStore

log = logging.getLogger(__name__)


@cache
def get_store() -> ContractStore:
    return ContractStore()


# Inngest runs ingestion (long, retryable)
inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)

# --------------------------------
# PDF INGESTION
# Event "rag/ingest_pdf" {"pdf-path": "...", "doc-id": optional}
# One Inngest step per 100-chunk batch: if batch 7 hits a rate limit and fails,
# only batch 7 is retried; batches 1-6 are remembered and not re-embedded.
# --------------------------------

@inngest_client.create_function(
    fn_id="rag-ingest-pdf",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
)
async def rag_ingest_pdf(ctx: inngest.Context):
    path = ctx.event.data["pdf-path"]
    doc_id = ctx.event.data.get("doc-id")
    store = get_store()
    # pure and cached: Inngest replays this function body before each step, so this runs many times
    chunks = load_chunks(path, doc_id)
    if not chunks:
        raise inngest.NonRetriableError(f"{path}: no text to index")

    unchanged = await ctx.step.run("check-unchanged", lambda: is_unchanged(store, chunks))
    if unchanged:
        return {"doc_id": chunks[0].doc_id, "chunks": len(chunks), "skipped_unchanged": True}

    await ctx.step.run("delete-old", lambda: store.delete_document(chunks[0].doc_id))
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        await ctx.step.run(f"index-batch-{i // BATCH_SIZE}", lambda batch=batch: index_chunks(store, batch))

    return {"doc_id": chunks[0].doc_id, "chunks": len(chunks), "skipped_unchanged": False}


# --------------------------------
# QUERY: synchronous HTTP. The user is waiting for the answer, so a background event
# (the tutorial's design) only added a round trip to poll for the result.
# --------------------------------

class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)  # bounds: cost and prompt size are per request
    doc_ids: list[str] | None = Field(default=None, description="Only search these contracts")
    use_rerank: bool | None = Field(default=None, description="Override the reranker default (off)")


app = FastAPI(title="Contract Q&A")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "collection": get_store().collection, "chunks": get_store().count()}


@app.post("/query", response_model=AnswerResult)
def query(req: QueryRequest) -> AnswerResult:  # sync def: FastAPI runs it in a worker thread
    try:
        return answer(req.question, req.doc_ids, store=get_store(), use_rerank=req.use_rerank)
    except QuotaExhausted as e:
        raise HTTPException(503, str(e)) from e  # 503 + clear text, not a generic 500
    except RuntimeError as e:
        log.exception("generation failed")
        raise HTTPException(502, f"Answer generation failed: {e}") from e


inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf])
