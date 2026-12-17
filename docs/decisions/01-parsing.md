# 01 — PDF parsing & text cleaning

Code: `src/contract_rag/parsing.py` · Tests: `tests/test_parsing.py`
Inspect any PDF: `uv run python -m contract_rag.parsing path/to/contract.pdf`

## Why parsing matters
Retrieval can only find what the parser kept. Broken words ("termi- nate"), headers glued into
clauses ("ACME CONFIDENTIAL Either party may…") and lost page numbers all hurt search and make
citations impossible. Garbage in, garbage retrieved.

## Choices
| Decision | Why | Rejected |
|---|---|---|
| **pymupdf4llm**, `page_chunks=True` | Fast, local, outputs markdown: big/bold text becomes `#` headings (Phase 2 splits on them), one result per page so every chunk keeps its page number | llama-index `PDFReader` (plain text, no headings); Docling (better tables, much heavier) |
| `use_ocr=False` | Contracts in CUAD have a text layer; OCR is slow and a separate problem | Always-on OCR |
| **NFKC** Unicode normalisation | Turns `ﬁ`→`fi`, non-breaking spaces → spaces, full-width chars → normal, so "first" matches "ﬁrst" | Leaving raw Unicode |
| Remove soft hyphens, re-join `word-\nword` | Invisible characters break exact and BM25 matching | — |
| **Keep punctuation & case** | Legal meaning lives in it ("shall not" vs "shall, not", `$1,000.00`, "Section 7.2"). Embeddings and BM25 do their own normalisation | Lowercasing, stopword removal (old search-engine habits that hurt here) |
| Strip lines on **>50% of pages** (if ≥3 pages) + bare page numbers | Running headers/footers repeat on every page and pollute every chunk | Hand-written per-vendor rules |
| Digits → `#` only in lines with "page N" | So "Agreement – Page 3" and "– Page 4" count as one footer. Doing it for all lines deleted real clauses ("Clause 1 text" == "Clause 2 text"), and a test caught it | Normalising all digits |
| Scan check: avg < 50 chars/page, **before** stripping | Image-only PDFs give empty text; fail loudly (`ScannedPDFError`) instead of silently indexing nothing | Checking after stripping (flagged short real docs as scans) |

## Known limits
- A real sentence repeated on >50% of pages gets removed as a header (rare in contracts).
- `non-\ncompete` becomes `noncompete` (we can't tell a line-break hyphen from a real one).
- Scanned PDFs are rejected, not OCR'd (deferred).
- Tables come out as markdown tables; no special handling yet.

## What's next
Phase 2 uses the `#` headings and page numbers from `ParsedDoc` to split contracts into clauses.
The old tutorial parser was removed in Phase 8; the eval ablation (07) keeps this parser fixed and varies only the chunking.
