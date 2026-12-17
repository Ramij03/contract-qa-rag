"""Build the frozen eval set: evals/questions.jsonl (committed; change it and every table is invalid).

- 100 contracts NOT among the 20 used during development (no tuning on what we test).
- Split by contract: 50 dev (tune thresholds here), 50 test (report numbers here).
- Answerable: CUAD lawyer labels, stratified across clause categories (cap per category) so the
  set isn't dominated by easy metadata fields. Gold spans < 20 letters/digits are dropped: "Company"
  appears in every section, so finding it proves nothing.
- Unanswerable, two kinds, reported apart:
  cuad_absent = CUAD says this clause isn't in this contract (is_impossible)
  off_topic   = handwritten questions no contract answers

    uv run python evals/build_set.py
"""

import json
import random
import re
from collections import defaultdict
from pathlib import Path

CUAD = Path("data/raw/cuad/CUAD_v1")
OUT = Path("evals/questions.jsonl")
CONTRACTS_OUT = Path("evals/contracts.json")  # all 100 eval contracts: ingested, incl. ones without sampled questions
SEED = 7
N_CONTRACTS = 100
N_ANSWERABLE, N_ABSENT = 120, 30
PER_CATEGORY_CAP = 4
MIN_GOLD = 20
SKIP = {"Document Name", "Parties"}  # not questions a user asks / gold too generic to score

OFF_TOPIC = [
    "What is the recipe for chocolate cake?",
    "Who won the 2018 FIFA World Cup?",
    "How do I reset my Wi-Fi router?",
    "What is the capital of Australia?",
    "How many moons does Jupiter have?",
    "What are the symptoms of the flu?",
    "How do I change a flat tire?",
    "What is the best time of year to visit Japan?",
    "Explain how photosynthesis works.",
    "What is the boiling point of water at high altitude?",
    "Translate 'good morning' into Spanish.",
    "What programming language is used for iOS apps?",
    "How long should I boil an egg?",
    "Who painted the Mona Lisa?",
    "What is the tallest mountain in Africa?",
]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def dev_doc_ids() -> set[str]:
    """The 20 contracts ingested during development: first 20 PDFs by name (ingest --limit 20)."""
    pdfs = sorted(f for f in (CUAD / "full_contract_pdf").rglob("*") if f.suffix.lower() == ".pdf")
    return {norm(p.stem) for p in pdfs[:20]}


def main() -> None:
    pdfs = {norm(f.stem): f for f in (CUAD / "full_contract_pdf").rglob("*") if f.suffix.lower() == ".pdf"}
    data = json.loads((CUAD / "CUAD_v1.json").read_text())["data"]
    seen = dev_doc_ids()
    pool = [c for c in data if norm(c["title"]) in pdfs and norm(c["title"]) not in seen]
    rng = random.Random(SEED)
    contracts = rng.sample(pool, N_CONTRACTS)
    split = {c["title"]: ("dev" if i < N_CONTRACTS // 2 else "test") for i, c in enumerate(contracts)}

    by_cat, absent = defaultdict(list), []
    for c in contracts:
        pdf = pdfs[norm(c["title"])]
        for qa in c["paragraphs"][0]["qas"]:
            cat = qa["id"].split("__")[-1]
            if cat in SKIP:
                continue
            row = {"doc_id": pdf.stem, "pdf": str(pdf), "split": split[c["title"]], "category": cat,
                   "question": qa["question"].split("Details:")[-1].strip()}
            if qa["is_impossible"]:
                absent.append({**row, "kind": "cuad_absent", "gold": []})
                continue
            gold = sorted({a["text"] for a in qa["answers"] if len(norm(a["text"])) >= MIN_GOLD})
            if gold:
                by_cat[cat].append({**row, "kind": "answerable", "gold": gold})

    answerable = []  # round-robin over categories so rare clause types get their share
    for lst in by_cat.values():
        rng.shuffle(lst)
    for i in range(PER_CATEGORY_CAP):
        answerable += [lst[i] for lst in by_cat.values() if len(lst) > i]
    rng.shuffle(answerable)
    answerable = answerable[:N_ANSWERABLE]
    absent = rng.sample(absent, N_ABSENT)
    off = [{"doc_id": c["doc_id"], "pdf": c["pdf"], "split": c["split"], "category": "off_topic",
            "question": q, "kind": "off_topic", "gold": []}
           for q, c in zip(OFF_TOPIC, rng.sample(answerable, len(OFF_TOPIC)))]

    rows = answerable + absent + off
    for i, r in enumerate(rows):
        r["id"] = f"q{i:03d}"
    CONTRACTS_OUT.write_text(json.dumps(
        [{"doc_id": pdfs[norm(c["title"])].stem, "pdf": str(pdfs[norm(c["title"])]), "split": split[c["title"]]}
         for c in contracts], indent=1))
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    counts = defaultdict(int)
    for r in rows:
        counts[(r["split"], r["kind"])] += 1
    print(f"wrote {OUT}: {len(rows)} questions, {len({r['doc_id'] for r in rows})} contracts, "
          f"{len({r['category'] for r in answerable})} categories")
    print(dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
