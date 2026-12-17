"""Text -> vectors. Two kinds, used together in hybrid search:

- dense:  captures meaning ("end the agreement" ≈ "terminate"). Two backends (EMBED_BACKEND):
            local  (default) snowflake-arctic-embed-m via fastembed, on your CPU: free, no quotas
            gemini           gemini-embedding-001 via API: free tier is 100 texts/min, 1000/day
- sparse: BM25 via fastembed. Captures exact words ("Section 14.7", "indemnification", party names).
"""

import array
import hashlib
import math
import os
import sqlite3
from functools import cache
from pathlib import Path

from dotenv import load_dotenv
from fastembed import SparseEmbedding, SparseTextEmbedding, TextEmbedding

from contract_rag import gemini

load_dotenv()

BACKEND = os.getenv("EMBED_BACKEND", "local")
if BACKEND not in ("local", "gemini"):
    raise ValueError(f"EMBED_BACKEND must be 'local' or 'gemini', got {BACKEND!r}")

# Local: trained only for retrieval (short question -> passage), 768 dims, 512-token input (our chunks ≈400).
LOCAL_MODEL = "snowflake/snowflake-arctic-embed-m"
# The model expects this instruction before every *question* (not documents). fastembed adds nothing
# (query_embed just calls embed), and leaving it out fails silently as worse retrieval.
LOCAL_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
LOCAL_BATCH = 32  # texts per forward pass: the model pads each batch to its longest text (see 03-embeddings)

GEMINI_MODEL = "gemini-embedding-001"
# Input limit per text, in the model's own tokens. Beyond it the model silently ignores the rest.
MAX_INPUT_TOKENS = 512 if BACKEND == "local" else 2048

EMBED_MODEL = LOCAL_MODEL if BACKEND == "local" else GEMINI_MODEL
EMBED_DIM = 768  # arctic-m's native size; Gemini is cut from 3072 to 768 (Matryoshka) to match
BATCH_SIZE = 100  # texts per embed call / Inngest step; also Gemini's hard limit (verified live)
SPARSE_MODEL = "Qdrant/bm25"
# fastembed defaults to the OS temp folder, wiped on reboot: a 1 GB reranker would re-download
MODEL_CACHE = os.getenv("FASTEMBED_CACHE", ".models")

# Every vector computed is kept (key includes the model): re-ingests and eval reruns that embed the
# same text cost nothing. Saves API quota (Gemini) or CPU minutes (local). Empty string disables.
CACHE_PATH = os.getenv("EMBED_CACHE", ".cache/embeddings.sqlite")

def _normalize(v: list[float]) -> list[float]:
    # Cosine similarity should compare direction, not length. Gemini's truncated 768-d output isn't unit
    # length; doing it for every backend means we never depend on a model's defaults.
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v] if norm else v


@cache
def _local() -> TextEmbedding:
    return TextEmbedding(LOCAL_MODEL, cache_dir=MODEL_CACHE)  # 0.43 GB, downloaded once into .models/


def _embed_local(batch: list[str], task_type: str) -> list[list[float]]:
    if task_type == "RETRIEVAL_QUERY":
        batch = [LOCAL_QUERY_PREFIX + t for t in batch]
    return [v.tolist() for v in _local().embed(batch, batch_size=LOCAL_BATCH)]


def too_long(text: str) -> bool:
    """Would the dense model cut this text off? Passed to the chunker so every chunk fits."""
    if BACKEND != "local":
        return False  # 2048 tokens: our ≤1400-char chunks can't reach it, and counting would cost API calls
    # fastembed counts with truncation on, so the count caps at the limit: reaching it means overflow
    return _local().token_count(text) >= MAX_INPUT_TOKENS


def _embed_gemini(batch: list[str], task_type: str) -> list[list[float]]:
    response = gemini.call(lambda: gemini.client.models.embed_content(
        model=GEMINI_MODEL,
        contents=batch,
        config={"task_type": task_type, "output_dimensionality": EMBED_DIM},
    ))
    return [e.values for e in response.embeddings]


def _key(text: str, task_type: str) -> str:
    return hashlib.sha256(f"{EMBED_MODEL}|{EMBED_DIM}|{task_type}|{text}".encode()).hexdigest()


def _cache() -> sqlite3.Connection | None:
    if not CACHE_PATH:
        return None
    Path(CACHE_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CACHE_PATH)
    conn.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")
    return conn


def _embed(texts: list[str], task_type: str) -> list[list[float]]:
    keys = [_key(t, task_type) for t in texts]
    found: dict[str, list[float]] = {}
    conn = _cache()
    try:
        if conn:
            for i in range(0, len(keys), 500):  # sqlite caps the number of ? parameters per query
                part = keys[i:i + 500]
                rows = conn.execute(f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(part))})", part)
                found.update((k, array.array("f", v).tolist()) for k, v in rows)

        missing = list(dict.fromkeys(k for k in keys if k not in found))  # unique, in order
        text_of = dict(zip(keys, texts))
        for i in range(0, len(missing), BATCH_SIZE):
            batch_keys = missing[i:i + BATCH_SIZE]
            embed_batch = _embed_local if BACKEND == "local" else _embed_gemini
            vecs = embed_batch([text_of[k] for k in batch_keys], task_type)
            if len(vecs) != len(batch_keys):  # a silent mismatch would attach vectors to the wrong chunks
                raise RuntimeError(f"asked for {len(batch_keys)} embeddings, got {len(vecs)}")
            fresh = {k: _normalize(v) for k, v in zip(batch_keys, vecs)}
            found.update(fresh)
            if conn:  # commit per batch: a crash mid-ingest keeps everything already paid for
                conn.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)",
                                 [(k, array.array("f", v).tobytes()) for k, v in fresh.items()])
                conn.commit()
    finally:
        if conn:
            conn.close()
    return [found[k] for k in keys]


def embed_documents(texts: list[str]) -> list[list[float]]:
    """For chunks being stored. Pass Chunk.embed_text (header + text)."""
    return _embed(texts, "RETRIEVAL_DOCUMENT")


def embed_query(question: str) -> list[float]:
    """For the user's question. Asymmetric: a short question is embedded differently from a long passage."""
    return _embed([question], "RETRIEVAL_QUERY")[0]


@cache
def _bm25() -> SparseTextEmbedding:
    return SparseTextEmbedding(SPARSE_MODEL, cache_dir=MODEL_CACHE)  # loaded once; first call downloads its small config files


def sparse_documents(texts: list[str]) -> list[SparseEmbedding]:
    # Stores term frequencies; Qdrant applies IDF (how rare a word is across all chunks) at search time.
    return list(_bm25().embed(texts))


def sparse_query(question: str) -> SparseEmbedding:
    return next(iter(_bm25().query_embed(question)))


# --- Baseline from the tutorial, kept for the eval ablation (Phase 7). ---
# Bug kept on purpose: questions embedded as RETRIEVAL_DOCUMENT, 3072 dims, no batching.
def embed_texts(texts: list[str]) -> list[list[float]]:
    response = gemini.client.models.embed_content(
        model=GEMINI_MODEL,
        contents=texts,
        config={"task_type": "RETRIEVAL_DOCUMENT", "output_dimensionality": 3072},
    )
    return [item.values for item in response.embeddings]
