"""Ingest the eval contracts (100 eval + 20 dev, as distractors) into the collections the ablation compares.

    main   : clause chunks + context header           (production, the normal collection)
    nohdr  : clause chunks, embedded without the header
    fixed  : fixed-size chunks over the whole document (same 1400-char splitter, no sections, no header);
             each chunk is its own "parent", so the LLM gets only the chunk

Same parser for all three, so only the chunking differs. Skips contracts already in a collection.

    uv run python evals/ingest_variants.py
"""

import dataclasses
import json
import sys
import time
import uuid
from pathlib import Path

from contract_rag.chunking import CHILD_CHARS, CHILD_OVERLAP, Chunk, split_spans
from contract_rag.ingest import index_chunks, ingest_pdf, load_chunks
from contract_rag.parsing import parse_pdf
from contract_rag.store import COLLECTION, ContractStore, get_client

VARIANTS = {"main": COLLECTION, "nohdr": COLLECTION + "__nohdr", "fixed": COLLECTION + "__fixed"}


def contract_paths() -> list[Path]:
    eval_pdfs = [Path(c["pdf"]) for c in json.loads(Path("evals/contracts.json").read_text())]
    all_pdfs = sorted(f for f in Path("data/raw/cuad/CUAD_v1/full_contract_pdf").rglob("*") if f.suffix.lower() == ".pdf")
    return all_pdfs[:20] + eval_pdfs


def fixed_chunks(path: Path) -> list[Chunk]:
    doc = parse_pdf(path)
    text = "\n\n".join(p.text for p in doc.pages)
    out = []
    for i, (s, e) in enumerate(split_spans(text, CHILD_CHARS, CHILD_OVERLAP)):
        t = text[s:e].strip()
        cid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"fixed:{doc.doc_id}:{i}"))
        out.append(Chunk(id=cid, parent_id=cid, doc_id=doc.doc_id, doc_title=doc.title, section_id=str(i),
                         section_title="", page_start=0, page_end=0, text=t, embed_text=t, parent_text=t,
                         parent_page_start=0, parent_page_end=0, content_hash=""))
    return out


def main() -> None:
    client = get_client()
    stores = {k: ContractStore(client, c) for k, c in VARIANTS.items()}
    paths = contract_paths()
    t0 = time.perf_counter()
    for n, path in enumerate(paths, 1):
        try:
            ingest_pdf(path, store=stores["main"])
            if not stores["nohdr"].count(path.stem):
                index_chunks(stores["nohdr"], [dataclasses.replace(c, embed_text=c.text) for c in load_chunks(path)])
            if not stores["fixed"].count(path.stem):
                index_chunks(stores["fixed"], fixed_chunks(path))
        except ValueError as e:  # scanned / empty PDF: skip, report
            print(f"skip {path.name}: {e}", file=sys.stderr)
        print(f"[{n}/{len(paths)}] {path.stem[:50]}  {time.perf_counter() - t0:.0f}s", flush=True)
    print({k: s.count() for k, s in stores.items()})
    client.close()


if __name__ == "__main__":
    main()
