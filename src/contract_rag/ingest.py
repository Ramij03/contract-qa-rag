"""PDF -> parse -> chunk -> embed (dense + BM25) -> Qdrant. Idempotent: re-running is safe and cheap.

    uv run python -m contract_rag.ingest data/raw/cuad/CUAD_v1/full_contract_pdf --limit 20
"""

import argparse
import logging
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from qdrant_client import models

from contract_rag.chunking import Chunk, chunk_document
from contract_rag.embedding import BATCH_SIZE, embed_documents, sparse_documents, too_long
from contract_rag.parsing import ScannedPDFError, parse_pdf
from contract_rag.store import ContractStore

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestResult:
    doc_id: str
    chunks: int
    skipped_unchanged: bool


@lru_cache(maxsize=8)
def _chunks_cached(path: str, doc_id: str | None, mtime: float) -> tuple[Chunk, ...]:
    return tuple(chunk_document(parse_pdf(path, doc_id), too_long=too_long))


def load_chunks(path: str | Path, doc_id: str | None = None) -> list[Chunk]:
    """Parse + chunk, cached per file version: Inngest re-runs the function body for every step."""
    path = Path(path)
    return list(_chunks_cached(str(path), doc_id, path.stat().st_mtime))


def is_unchanged(store: ContractStore, chunks: list[Chunk]) -> bool:
    """Same set of content hashes already stored -> nothing to embed (saves API quota on re-runs)."""
    if not chunks or store.count(chunks[0].doc_id) != len(chunks):
        return False
    stored = store.client.retrieve(store.collection, [c.id for c in chunks], with_payload=["content_hash"])
    return {p.payload["content_hash"] for p in stored} == {c.content_hash for c in chunks}


def index_chunks(store: ContractStore, chunks: list[Chunk]) -> int:
    texts = [c.embed_text for c in chunks]
    dense = embed_documents(texts)
    sparse = [
        models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())
        for s in sparse_documents(texts)
    ]
    store.upsert(chunks, dense, sparse)
    return len(chunks)


def ingest_pdf(path: str | Path, doc_id: str | None = None, store: ContractStore | None = None) -> IngestResult:
    store = store or ContractStore()
    chunks = load_chunks(path, doc_id)
    if not chunks:
        raise ValueError(f"{path}: no text to index")
    doc_id = chunks[0].doc_id
    if is_unchanged(store, chunks):
        return IngestResult(doc_id, len(chunks), skipped_unchanged=True)
    # delete first: if the new version has fewer chunks, old leftovers would otherwise linger and be retrieved
    store.delete_document(doc_id)
    for i in range(0, len(chunks), BATCH_SIZE):
        index_chunks(store, chunks[i:i + BATCH_SIZE])
    return IngestResult(doc_id, len(chunks), skipped_unchanged=False)


def _pdfs(paths: list[str]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        out += sorted(f for f in p.rglob("*") if f.suffix.lower() == ".pdf") if p.is_dir() else [p]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest contract PDFs into Qdrant.")
    ap.add_argument("paths", nargs="+", help="PDF files or folders")
    ap.add_argument("--limit", type=int, help="only the first N PDFs (sorted by name)")
    args = ap.parse_args()
    # force=True: an imported library already configured logging, which made ours a no-op
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", force=True)
    # Libraries re-raise their own loggers to INFO on import, so filter at the handler instead:
    # our progress lines at INFO, everyone else's only at WARNING and above.
    ours = ("__main__", "contract_rag")
    logging.getLogger().handlers[0].addFilter(lambda r: r.levelno >= logging.WARNING or r.name.startswith(ours))

    pdfs = _pdfs(args.paths)[: args.limit]
    store, done, t0 = ContractStore(), 0, time.time()
    for n, pdf in enumerate(pdfs, start=1):
        try:
            r = ingest_pdf(pdf, store=store)
        except (ScannedPDFError, ValueError) as e:
            log.warning(f"[{n}/{len(pdfs)}] SKIP {pdf.name}: {e}")
            continue
        done += 1
        state = "unchanged" if r.skipped_unchanged else "indexed"
        log.info(f"[{n}/{len(pdfs)}] {state:9} {r.chunks:4} chunks  {r.doc_id[:60]}")
    log.info(f"{done}/{len(pdfs)} PDFs, {store.count()} chunks in collection, {time.time() - t0:.0f}s")
    store.client.close()  # embedded Qdrant flushes and releases its folder lock


if __name__ == "__main__":
    main()
