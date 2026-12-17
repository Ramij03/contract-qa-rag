"""Retrieval ablation + "not found" threshold calibration. Local only: no API calls.

Every row runs on the same frozen questions (evals/questions.jsonl), so rows are directly comparable.
Two regimes:
  one  = search filtered to the question's contract (user picked a contract)
  all  = search all 120 contracts; the question names the contract; only hits from that contract count

Metrics (answerable questions):
  Hit@8k / Hit@24k = gold clause start appears in the sections we'd send the LLM, filling a fixed budget
                     of characters (fair across chunkers: big sections use the budget faster)
  MRR@10           = 1/rank of the first *chunk* containing it (chunks are ≤1400 chars in every setup)

    uv run python evals/retrieval_eval.py
"""

import datetime
import json
import math
import re
import time
from pathlib import Path

from qdrant_client import models

from contract_rag import retrieval
from contract_rag.embedding import embed_query
from contract_rag.store import DENSE, COLLECTION, ContractStore, get_client

QUESTIONS = Path("evals/questions.jsonl")
RESULTS = Path("evals/results")
BUDGETS = (8_000, 24_000)
MINILM = "Xenova/ms-marco-MiniLM-L-12-v2"
MAX_ANSWERABLE_LOSS = 0.02  # threshold may wrongly refuse at most 2% of answerable dev questions

# name -> (collection suffix, search, reranker)
SETUPS = {
    "fixed chunks, dense": ("__fixed", "dense", None),
    "clause chunks, dense": ("__nohdr", "dense", None),
    "+ context header": ("", "dense", None),
    "+ BM25 hybrid (shipped)": ("", "hybrid", None),
    "+ MiniLM rerank": ("", "hybrid", MINILM),
}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def contains_gold(text: str, gold: list[str]) -> bool:
    t = norm(text)
    return any(norm(g)[:60] in t for g in gold)  # start of the span: long spans can cross a section


def contract_phrase(doc_id: str) -> str:
    """'EmbarkComInc_19991008_..._Co-Branding Agreement' -> 'Embark Com Inc Co-Branding Agreement'."""
    company = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", doc_id.split("_")[0])
    kind = re.search(r"[A-Za-z][A-Za-z ,&'/-]*$", doc_id)  # trailing words after the filing codes
    return f"{company} {kind.group(0).strip() if kind else ''}".strip()


def query_text(q: dict, regime: str) -> str:
    if regime == "all" and q["kind"] != "off_topic":
        return f"In the {contract_phrase(q['doc_id'])}: {q['question']}"
    return q["question"]


def search(store: ContractStore, how: str, text: str, qv: list[float], doc_ids: list[str] | None):
    if how == "hybrid":
        return retrieval.hybrid_search(store, text, doc_ids, dense_query=qv)
    return store.client.query_points(
        store.collection, query=qv, using=DENSE, limit=retrieval.FUSED_K,
        query_filter=retrieval._doc_filter(doc_ids), with_payload=True, with_vectors=[DENSE],
    ).points


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pct(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k / n:.0%} [{lo:.0%}–{hi:.0%}]"


def main() -> None:
    qs = [json.loads(line) for line in QUESTIONS.open()]
    answerable = [q for q in qs if q["kind"] == "answerable"]
    client = get_client()
    qv = {(q["id"], r): embed_query(query_text(q, r)) for q in qs for r in ("one", "all")}

    per_q: dict[tuple[str, str, str], dict] = {}  # (setup, regime, qid) -> result
    timing = {}
    for name, (suffix, how, rr) in SETUPS.items():
        store = ContractStore(client, COLLECTION + suffix)
        if rr:
            retrieval.RERANK_MODEL = rr
            retrieval._reranker.cache_clear()
            retrieval.rerank("warm up", ["model load not timed"])
        ms = 0.0
        for regime in ("one", "all"):
            for q in (qs if how == "hybrid" and not rr else answerable):  # threshold data only from shipped row
                text, v = query_text(q, regime), qv[(q["id"], regime)]
                pts = search(store, how, text, v, [q["doc_id"]] if regime == "one" else None)
                t = time.perf_counter()
                scores = retrieval.rerank(text, [p.payload["embed_text"] for p in pts]) if rr else [p.score for p in pts]
                ms += (time.perf_counter() - t) * 1000
                order = sorted(range(len(pts)), key=lambda i: scores[i], reverse=True)
                right = [pts[i] for i in order if pts[i].payload["doc_id"] == q["doc_id"]]
                res = {"top_sim": max((sum(a * b for a, b in zip(v, p.vector[DENSE])) for p in pts), default=0.0)}
                if q["kind"] == "answerable":
                    for b in BUDGETS:
                        srcs = retrieval.to_sources(pts, scores, k=len(pts), max_chars=b)
                        res[f"hit{b}"] = any(s.doc_id == q["doc_id"] and contains_gold(s.text, q["gold"]) for s in srcs)
                    ranks = [r + 1 for r, i in enumerate(order[:10])
                             if pts[i].payload["doc_id"] == q["doc_id"] and contains_gold(pts[i].payload["text"], q["gold"])]
                    res["rr"] = 1 / ranks[0] if ranks else 0.0
                    res["right_doc_top1"] = bool(right) and pts[order[0]].payload["doc_id"] == q["doc_id"]
                per_q[(name, regime, q["id"])] = res
        timing[name] = ms / (2 * len(answerable))
        print(f"done: {name}", flush=True)
    client.close()

    lines = [f"# Retrieval eval, {datetime.date.today()}", "",
             f"{len(answerable)} answerable CUAD questions over {len({q['doc_id'] for q in answerable})} contracts "
             f"(none used during development), 120 contracts indexed. 95% Wilson intervals in brackets.",
             "Wins/losses: questions this row gets right (Hit@8k) that the row above misses, and vice versa.", ""]
    for regime, title in (("one", "One contract (filtered)"), ("all", "All contracts (contract named in question)")):
        lines += [f"## {title}", "", "| Setup | Hit@8k | Hit@24k | MRR@10 | vs row above (Hit@8k) | Rerank ms |",
                  "|---|---|---|---|---|---|"]
        prev = None
        for name in SETUPS:
            r = [per_q[(name, regime, q["id"])] for q in answerable]
            h8, h24 = sum(x["hit8000"] for x in r), sum(x["hit24000"] for x in r)
            mrr = sum(x["rr"] for x in r) / len(r)
            vs = "–"
            if prev:
                w = sum(a["hit8000"] and not b["hit8000"] for a, b in zip(r, prev))
                lo = sum(b["hit8000"] and not a["hit8000"] for a, b in zip(r, prev))
                vs = f"+{w} / −{lo}"
            lines.append(f"| {name} | {pct(h8, len(r))} | {pct(h24, len(r))} | {mrr:.2f} | {vs} | "
                         f"{timing[name]:.0f} |")
            prev = r
        lines.append("")

    # --- threshold: fit on dev, report on test (shipped setup) ---
    shipped = "+ BM25 hybrid (shipped)"
    sims = lambda split, kind: [per_q[(shipped, r, q["id"])]["top_sim"]  # noqa: E731
                                for q in qs if q["split"] == split and q["kind"] == kind for r in ("one", "all")]
    dev_ans = sorted(sims("dev", "answerable"))
    thr = dev_ans[int(MAX_ANSWERABLE_LOSS * len(dev_ans))]
    lines += ["## \"Not found\" threshold (dense cosine of best candidate)", "",
              f"Fitted on dev: highest cut that refuses ≤{MAX_ANSWERABLE_LOSS:.0%} of answerable dev questions "
              f"→ **{thr:.3f}**. Reported on test:", "",
              "| Question kind (test, both regimes) | n | Refused (similarity < threshold) | Similarity min / median / max |",
              "|---|---|---|---|"]
    for kind in ("answerable", "cuad_absent", "off_topic"):
        s = sorted(sims("test", kind))
        k = sum(x < thr for x in s)
        lines.append(f"| {kind} | {len(s)} | {pct(k, len(s))} | {s[0]:.2f} / {s[len(s) // 2]:.2f} / {s[-1]:.2f} |")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"retrieval_{datetime.date.today()}.md"
    out.write_text("\n".join(lines) + "\n")
    (RESULTS / f"retrieval_{datetime.date.today()}.jsonl").write_text(
        "".join(json.dumps({"setup": k[0], "regime": k[1], "id": k[2], **v}) + "\n" for k, v in per_q.items()))
    print("\n".join(lines))
    print(f"threshold={thr:.4f}  wrote {out}")


if __name__ == "__main__":
    main()
