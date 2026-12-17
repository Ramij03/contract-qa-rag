# 02 — Chunking: clauses, parents/children, context headers

Code: `src/contract_rag/chunking.py` · Tests: `tests/test_chunking.py`

## The problem chunking solves
An embedding is one vector per chunk, a "summary" of its meaning. Too big a chunk mixes many
topics and its vector says nothing precise. Too small and the LLM gets a fragment it can't answer from.
Cutting at random places splits clauses in half. Contracts give us natural units: **clauses**.

## Pipeline
```
ParsedDoc (pages)
  └─ split_sections   → Section  = one clause ("14.7 Limitation of Liability"), ≤ 6000 chars, knows its pages
       └─ split_spans → Chunk    = ≤ 1400 chars, 200 overlap, never crosses its section
                                    embed_text = "Contract: … | Section: … | p.41\n\n" + text
```
- **Child** (small) is what we embed and search: precise match.
- **Parent** (whole section, `parent_text`) is what the LLM will read: enough context to answer.

## Choices
| Decision | Value | Why |
|---|---|---|
| Split on clause headings | markdown `#`, `7.` / `7.2` / `7.2.1` + capital or quote, `ARTICLE V`, `Section 12` | Real CUAD contracts mostly number clauses in normal text, so `#` headings alone missed most (Phase 1 finding) |
| Clause number needs a dot | `7.` yes, `30 Days` no | Wrapped lines starting with a number aren't headings |
| Lowercase after number → not a heading | `1. the Products` | That's a list item |
| Merge tiny sections forward | < 500 chars | A lone "ARTICLE V" line or one definition is too small to be a useful parent; titles keep both names: `6. Confidential Information … 6.1 Prior…` |
| Cap parents | 6000 chars ≈ 1500 tokens | A contract with no headings would otherwise be one 80k-char "section" |
| Child size | 1400 chars ≈ 350 tokens | One idea per vector; well under the embedding model's 2048-token limit, so nothing is silently cut off |
| Overlap | 200 chars ≈ 15%, starting at a sentence start | A sentence cut at a boundary still appears whole in one of the two chunks |
| Cut points | paragraph > line > sentence > `; ` > `, ` > space, searched in the 2nd half of the window | Recursive-splitter idea: cut at the most natural break, never mid-word |
| Return **offsets**, not copies | `split_spans → (start, end)` | Lets us map every chunk back to exact pages for citations |
| Context header in `embed_text` | contract + section + pages | A chunk saying "either party may terminate on 30 days notice" doesn't say *which contract*; the header puts that into the vector and BM25 terms. Cheap version of Anthropic's "Contextual Retrieval" |
| Deterministic ids | `uuid5(doc_id:section_idx:chunk_idx)` | Re-ingesting the same PDF overwrites instead of duplicating |
| `content_hash` | sha256 of embed_text | Later: skip re-embedding unchanged chunks |
| Strip `**`, `__`, `<u>` (in parsing) | — | pymupdf4llm marks bold/underline; it broke heading detection (`6.** **<u>Confidential`) and adds noise to vectors and keyword search |

Sizes are in characters because they're exact and free to compute; 1 token ≈ 4 chars of English.
"Padding" doesn't apply here: API embedding models take variable-length input (see Phase 3).

## Results on 30 random CUAD contracts
901 sections, 1652 chunks. Median section 1067 chars, median chunk 1000 chars, max 1399.
Sample section titles: `14.7 Limitation of Liability`, `8.3 Magenta Data`, `12.4 Approval of Packaging and Promotional Materials`, `RECITALS`.

## Known limits
- `1)` / `(a)` style numbering isn't treated as a clause (too often a list item). A short 2-page contract became one section; fine at that size.
- Abbreviations can cut a title early ("U.S. Patent" → "U").
- Repeated text in parents: each child stores its parent text. Simple; costs some storage.

## Baseline kept
The tutorial's 1000-*token* splitter was removed in Phase 8 (it overflowed the 512-token model); the ablation in 07 compares clause chunks against fixed-size 1400-char chunks instead.
