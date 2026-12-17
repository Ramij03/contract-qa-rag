"""Does a reranker improve retrieval on contracts? Measured, not assumed.

For each ingested CUAD contract, take lawyer-labelled questions that have an answer, retrieve
(filtered to that contract), and check whether the gold answer text lands in the top-5 sections.
Every setup reuses the same hybrid-search candidates, so only the re-ordering differs.

    uv run python evals/reranker_eval.py --n 60
    uv run python evals/reranker_eval.py --n 60 --setups fusion,bge-plain

Writes a markdown table to evals/results/reranker_<date>.md.
"""

import argparse
import datetime
import json
import random
import re
import time
from pathlib import Path

from contract_rag import retrieval
from contract_rag.store import ContractStore

CUAD_JSON = Path("data/raw/cuad/CUAD_v1/CUAD_v1.json")
RESULTS = Path("evals/results")

# name -> (reranker model or None for fusion order, which text the reranker reads)
SETUPS = {
    "fusion": (None, None),
    "minilm": ("Xenova/ms-marco-MiniLM-L-12-v2", "embed_text"),
    "minilm-plain": ("Xenova/ms-marco-MiniLM-L-12-v2", "text"),
    "bge": ("BAAI/bge-reranker-base", "embed_text"),
    "bge-plain": ("BAAI/bge-reranker-base", "text"),
}


def norm(s: str) -> str:
    # PDF text and CUAD's labels differ in spacing, quotes, markup: compare letters and digits only
    return re.sub(r"[^a-z0-9]", "", s.lower())


def is_hit(sources, answers: list[str]) -> bool:
    # first 60 normalised chars of any gold answer inside the retrieved sections
    # (long answers can span two sections; their start is enough to show we found the place)
    blob = norm(" ".join(s.text for s in sources))
    return any(norm(a)[:60] in blob for a in answers)


def load_questions(store: ContractStore, n: int, seed: int = 0) -> list[tuple[str, str, list[str]]]:
    points, _ = store.client.scroll(store.collection, limit=100_000, with_payload=["doc_id"])
    ingested = {norm(p.payload["doc_id"]): p.payload["doc_id"] for p in points}
    qs = []
    for contract in json.loads(CUAD_JSON.read_text())["data"]:
        doc_id = ingested.get(norm(contract["title"]))
        if not doc_id:
            continue
        for qa in contract["paragraphs"][0]["qas"]:
            if qa["is_impossible"] or not qa["answers"]:
                continue
            question = qa["question"].split("Details:")[-1].strip()  # "Which state/country's law governs…?"
            qs.append((doc_id, question, [a["text"] for a in qa["answers"]]))
    random.Random(seed).shuffle(qs)
    return qs[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--setups", default=",".join(SETUPS))
    args = ap.parse_args()

    store = ContractStore()
    qs = load_questions(store, args.n)
    n_docs = len({d for d, _, _ in qs})
    print(f"{len(qs)} questions over {n_docs} contracts")

    candidates = {}  # one hybrid search per question, shared by all setups
    for doc_id, q, _ in qs:
        candidates[(doc_id, q)] = retrieval.hybrid_search(store, q, [doc_id])

    rows = []
    for name in args.setups.split(","):
        model, field = SETUPS[name]
        if model:
            retrieval.RERANK_MODEL = model
            retrieval._reranker.cache_clear()
            retrieval.rerank("warm up", ["model load not timed"])
        hits, ms = 0, 0.0
        for doc_id, q, answers in qs:
            pts = candidates[(doc_id, q)]
            t = time.perf_counter()
            scores = retrieval.rerank(q, [p.payload[field] for p in pts]) if model else [p.score for p in pts]
            ms += (time.perf_counter() - t) * 1000
            hits += is_hit(retrieval.to_sources(pts, scores), answers)
        rows.append((name, model or "none (RRF order)", field or "-", hits, ms / len(qs)))
        print(f"{name:14} hit@5 {hits}/{len(qs)} = {hits / len(qs):.0%}   +{ms / len(qs):.0f} ms/question")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"reranker_{datetime.date.today()}.md"
    lines = [
        f"# Reranker eval, {datetime.date.today()}",
        f"{len(qs)} CUAD questions with answers, {n_docs} contracts, retrieval filtered to the question's contract.",
        "Hit@5 = gold answer text found in the top-5 retrieved sections.\n",
        "| Setup | Reranker | Reranker reads | Hit@5 | Added latency (CPU) |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {n} | {m} | {f} | {h}/{len(qs)} = {h / len(qs):.0%} | {ms:.0f} ms |" for n, m, f, h, ms in rows]
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
