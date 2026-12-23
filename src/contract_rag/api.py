"""HTTP API.

    POST /ingest     upload a PDF → saved → Inngest event → durable, per-batch ingestion (202, returns doc_id)
    GET  /documents  ingested contracts and their chunk counts
    DELETE /documents/{doc_id}  remove a contract: its uploaded PDF and everything indexed from it
    POST /query      question → grounded answer with verified citations (sync)
    GET  /health     liveness + which collection is served
    /api/inngest     Inngest's endpoint (it calls back here to run ingestion steps)
    /                the web UI (static files in ui/, no build step)

Inngest: with INNGEST_SIGNING_KEY / INNGEST_EVENT_KEY set it talks to Inngest Cloud; without them, to a dev
server (INNGEST_BASE_URL, default http://127.0.0.1:8288; Docker sets http://inngest:8288).
"""

import hashlib
import json
import logging
import os
import re
import time
from functools import cache
from pathlib import Path

import inngest
import inngest.fast_api
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from contract_rag.embedding import BATCH_SIZE
from contract_rag.gemini import QuotaExhausted
from contract_rag.generation import AnswerResult, answer
from contract_rag.ingest import index_chunks, is_unchanged, load_chunks
from contract_rag.store import ContractStore

log = logging.getLogger("contract_rag.api")
if not log.handlers:  # uvicorn configures only its own loggers: without this, our INFO lines are dropped
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
    log.propagate = False
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "data/uploads"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
UI_DIR = Path(__file__).resolve().parents[2] / "ui"


@cache
def get_store() -> ContractStore:
    return ContractStore()


# Inngest runs ingestion (long, retryable)
inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=bool(os.getenv("INNGEST_SIGNING_KEY")),  # cloud when keys are set, else the local dev server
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
    try:
        chunks = load_chunks(path, doc_id)
    except ValueError as e:  # scanned PDF (no text layer) or unreadable: retrying won't help
        raise inngest.NonRetriableError(str(e)) from e
    except FileNotFoundError as e:  # the contract was deleted while this job was queued or running
        raise inngest.NonRetriableError(f"{path} is gone") from e
    if not chunks:
        raise inngest.NonRetriableError(f"{path}: no text to index")

    unchanged = await ctx.step.run("check-unchanged", lambda: is_unchanged(store, chunks))
    if unchanged:
        return {"doc_id": chunks[0].doc_id, "chunks": len(chunks), "skipped_unchanged": True}

    def index(batch):
        n = index_chunks(store, batch)
        if not Path(path).exists():  # deleted while this batch was embedding: don't bring it back
            store.delete_document(batch[0].doc_id)
        return n

    await ctx.step.run("delete-old", lambda: store.delete_document(chunks[0].doc_id))
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        await ctx.step.run(f"index-batch-{i // BATCH_SIZE}", lambda batch=batch: index(batch))

    return {"doc_id": chunks[0].doc_id, "chunks": len(chunks), "skipped_unchanged": False}


# --------------------------------
# QUERY: synchronous HTTP. The user is waiting for the answer, so a background event
# (the tutorial's design) only added a round trip to poll for the result.
# --------------------------------

app = FastAPI(title="Contract Q&A")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "collection": get_store().collection, "chunks": get_store().count()}


@app.get("/documents")
def documents() -> list[dict]:
    return [{"doc_id": d, "chunks": n} for d, n in sorted(get_store().documents().items())]


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str) -> None:
    store = get_store()
    pdf = UPLOAD_DIR / f"{doc_id}.pdf"  # the route never matches a "/", so this can't leave the folder
    if not pdf.exists() and not store.count(doc_id):
        raise HTTPException(404, "That contract isn't here")
    # PDF first: if Qdrant then fails, the contract is still listed and can be deleted again
    pdf.unlink(missing_ok=True)
    store.delete_document(doc_id)
    log.info(json.dumps({"event": "delete", "doc_sha": hashlib.sha256(doc_id.encode()).hexdigest()[:12]}))


def safe_doc_id(filename: str) -> str:
    """Filename → doc_id: no path parts, no odd characters (it becomes a file name and a payload value)."""
    stem = Path(filename).stem
    return re.sub(r"[^A-Za-z0-9._ -]+", "_", stem).strip(" ._")[:150] or "contract"


@app.post("/ingest", status_code=202)
async def ingest(file: UploadFile) -> dict:
    data = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File larger than {MAX_UPLOAD_MB} MB")
    if not data.startswith(b"%PDF"):  # check the bytes, not the client's claimed content type
        raise HTTPException(415, "Only PDF files are accepted")
    doc_id = safe_doc_id(file.filename or "contract.pdf")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{doc_id}.pdf"
    tmp = path.with_suffix(".pdf.part")
    tmp.write_bytes(data)
    tmp.replace(path)  # atomic: a half-written file is never ingested
    try:
        ids = await inngest_client.send(inngest.Event(name="rag/ingest_pdf", data={"pdf-path": str(path), "doc-id": doc_id}))
    except Exception as e:
        log.exception("could not reach Inngest")
        raise HTTPException(503, "Ingestion queue unavailable; the file was saved, retry later") from e
    return {"doc_id": doc_id, "event_ids": ids, "status": "queued"}


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)  # bounds: cost and prompt size are per request
    doc_ids: list[str] | None = Field(default=None, max_length=200, description="Only search these contracts")
    use_rerank: bool | None = Field(default=None, description="Override the reranker default (off)")


@app.post("/query", response_model=AnswerResult)
def query(req: QueryRequest) -> AnswerResult:  # sync def: FastAPI runs it in a worker thread
    t0 = time.perf_counter()
    try:
        result = answer(req.question, req.doc_ids, store=get_store(), use_rerank=req.use_rerank)
    except QuotaExhausted as e:
        raise HTTPException(503, str(e)) from e  # 503 + clear text, not a generic 500
    except RuntimeError as e:
        log.exception("generation failed")
        raise HTTPException(502, f"Answer generation failed: {e}") from e
    # one JSON line per question: enough to debug a bad answer and to track cost, without storing the question text
    log.info(json.dumps({
        "event": "query", "question_sha": hashlib.sha256(req.question.encode()).hexdigest()[:12],
        "doc_filter": len(req.doc_ids or []), "status": result.status, "llm": result.llm_called,
        "top_similarity": round(result.top_similarity or 0, 3), "sources": result.sources_used,
        "citations": len(result.citations), "rejected_citations": result.rejected_citations,
        "tokens": result.tokens, "ms": round((time.perf_counter() - t0) * 1000),
        "model": result.model, "prompt": result.prompt_version,
    }))
    return result


inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf])
app.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")  # last: it catches every path not matched above
