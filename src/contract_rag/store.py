"""Qdrant storage. One collection, two named vectors per chunk:

    point = { id: uuid5(doc:section:chunk),
              vector: { "dense": 768 floats (cosine),  "bm25": sparse word weights (IDF applied by Qdrant) },
              payload: chunk metadata + text + parent_text }
"""

import os
import re
from dataclasses import asdict
from functools import cache

from qdrant_client import QdrantClient, models

from contract_rag.chunking import Chunk
from contract_rag.embedding import EMBED_DIM, EMBED_MODEL

# One collection per embedding model: vectors from two models live in different "coordinate systems",
# so mixing them in one index would return nonsense with no error. Switching EMBED_BACKEND = new collection.
COLLECTION = "contracts__" + re.sub(r"[^a-z0-9]+", "-", EMBED_MODEL.lower()) + f"__{EMBED_DIM}"
DENSE, SPARSE = "dense", "bm25"
UPSERT_BATCH = 256  # points per request: big enough to be fast, small enough to stay under request size limits


@cache
def get_client() -> QdrantClient:
    """QDRANT_URL: 'http://…' for a server, ':memory:' for tests, else a folder for embedded local mode."""
    target = os.getenv("QDRANT_URL", "qdrant_local")
    if target.startswith("http"):
        return QdrantClient(url=target, timeout=30)
    # shortcut: local mode is single-process and brute-force search; fine to ~20k chunks, use a server beyond
    return QdrantClient(location=target) if target == ":memory:" else QdrantClient(path=target)


class ContractStore:
    def __init__(self, client: QdrantClient | None = None, collection: str = COLLECTION):
        self.client = client or get_client()
        self.collection = collection
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection,
                vectors_config={DENSE: models.VectorParams(size=EMBED_DIM, distance=models.Distance.COSINE)},
                # IDF lives in Qdrant: word rarity depends on the whole collection, which grows as contracts are added
                sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
            # index = fast "only this contract" filters and deletes, instead of scanning every point's payload
            self.client.create_payload_index(collection, "doc_id", models.PayloadSchemaType.KEYWORD)

    def upsert(self, chunks: list[Chunk], dense: list[list[float]], sparse: list[models.SparseVector]) -> None:
        if not (len(chunks) == len(dense) == len(sparse)):
            raise ValueError(f"{len(chunks)} chunks, {len(dense)} dense, {len(sparse)} sparse vectors")
        points = [
            models.PointStruct(id=c.id, vector={DENSE: d, SPARSE: s}, payload=asdict(c))
            for c, d, s in zip(chunks, dense, sparse)
        ]
        for i in range(0, len(points), UPSERT_BATCH):
            # wait=True: return only once the points are stored and searchable, so a crash can't lose an "ok" batch
            self.client.upsert(self.collection, points[i:i + UPSERT_BATCH], wait=True)

    def delete_document(self, doc_id: str) -> None:
        self.client.delete(self.collection, self._doc_filter(doc_id), wait=True)

    def count(self, doc_id: str | None = None) -> int:
        flt = self._doc_filter(doc_id).filter if doc_id else None
        return self.client.count(self.collection, count_filter=flt, exact=True).count

    @staticmethod
    def _doc_filter(doc_id: str) -> models.FilterSelector:
        return models.FilterSelector(filter=models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
        ))


# --- Baseline from the tutorial, kept for the eval ablation (Phase 7). ---
class QdrantStorage:
    def __init__(self, collection="docs_gemini", dim=3072):
        self.client = get_client()
        self.collection = collection
        if not self.client.collection_exists(collection):
            self.client.create_collection(collection, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))

    def upsert(self, ids, vectors, payloads):
        points = [models.PointStruct(id=i, vector=v, payload=p) for i, v, p in zip(ids, vectors, payloads)]
        self.client.upsert(self.collection, points=points)

    def search(self, query_vector, top_k=5):
        results = self.client.query_points(self.collection, query=query_vector, with_payload=True, limit=top_k).points
        contexts, sources = [], set()
        for r in results:
            payload = r.payload or {}
            if payload.get("text"):
                contexts.append(payload["text"])
                sources.add(payload.get("source", ""))
        return contexts, list(sources)
