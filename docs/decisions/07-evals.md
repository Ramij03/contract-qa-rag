# 07 — Evals: what actually helps, measured on held-out contracts

Code: `evals/build_set.py`, `evals/ingest_variants.py`, `evals/retrieval_eval.py`, `evals/generation_eval.py`
Judge prompt: `prompts/judge_v1.md` · Results: `evals/results/`

## The eval set (`evals/questions.jsonl`, frozen in git)
| Choice | Why |
|---|---|
| 100 contracts **not** among the 20 used while building | Every earlier decision was made looking at those 20. Testing on them flatters the system |
| Split by contract: 50 dev / 50 test | Thresholds are fitted on dev and reported on test, never fitted on the data they're scored on |
| 120 answerable questions, max 4 per clause category, 38 categories | Without the cap, easy metadata fields (dates, names) dominate |
| Gold spans under 20 letters dropped; "Document Name" and "Parties" skipped | "Company" appears in every section: finding it proves nothing |
| 30 `cuad_absent` (lawyer says the clause isn't in this contract) + 15 handwritten `off_topic` | Two different kinds of "no answer", reported apart |
| All 120 contracts indexed (100 eval + 20 dev) | Cross-contract search needs distractors |

Gold check: the first 60 letters/digits of a lawyer's highlighted span appear in what we retrieved.

## Retrieval ablation (120 answerable questions, same questions for every row)
Each row adds one thing. **Hit@8k / Hit@24k** = gold found within the sections that fit in 8k / 24k
characters of LLM context (equal budget for every chunker, so big sections don't get a free ride).
**MRR@10** = 1/rank of the first ≤1400-char chunk containing the gold. Brackets: 95% Wilson interval.
"vs row above": questions won / lost against the previous row (paired, Hit@8k).

### One contract (search filtered to the question's contract)
| Setup | Hit@8k | Hit@24k | MRR@10 | vs row above |
|---|---|---|---|---|
| fixed-size chunks, dense | 74% [66–81] | 88% [80–92] | 0.49 | – |
| clause chunks, dense | 75% [67–82] | 87% [79–92] | 0.55 | +7 / −6 |
| + context header | 73% [65–80] | 88% [81–93] | 0.55 | +5 / −7 |
| **+ BM25 hybrid (shipped)** | 74% [66–81] | **92% [86–96]** | **0.60** | +9 / −8 |
| + MiniLM rerank | 70% [61–77] | 90% [83–94] | 0.53 | +10 / −15 (+950 ms) |

### All contracts (question names the contract, e.g. "In the Embark Com Inc Co-Branding Agreement: …")
| Setup | Hit@8k | Hit@24k | MRR@10 | vs row above |
|---|---|---|---|---|
| fixed-size chunks, dense | 30% [23–39] | 49% [40–58] | 0.16 | – |
| clause chunks, dense | 27% [20–35] | 43% [35–52] | 0.20 | +7 / −11 |
| **+ context header** | **68% [59–75]** | **85% [78–90]** | **0.50** | **+53 / −4** |
| + BM25 hybrid (shipped) | 60% [51–68] | 77% [68–83] | 0.45 | +2 / −11 |
| + MiniLM rerank | 68% [60–76] | 83% [76–89] | 0.47 | +16 / −6 (+950 ms) |

### What this says
1. **The context header is the biggest single win, but only across contracts: +41 points (27% → 68%).**
   A chunk like "either party may terminate on 30 days' notice" doesn't say which contract it belongs to;
   the header does. Within one contract the filter already supplies that, so the header changes nothing there.
2. **Clause chunking vs fixed-size chunks: no measurable retrieval difference** (+7/−6 within one contract).
   Its value is elsewhere: whole clauses for the LLM and section titles + pages for citations.
   Claimed honestly as "no retrieval gain", not as a win.
3. **BM25 hybrid helps within one contract (Hit@24k 88% → 92%, best MRR) but hurts across contracts
   (68% → 60%, +2/−11).** Checked whether my question wording caused it: writing the company name exactly as
   stored changed nothing (71% dense vs 61% hybrid). Likely cause: the stored contract name is one long token
   to BM25 ("embarkcominc_19991008_s"), so BM25 can't use it and returns clauses from *other* contracts that
   share the question's words; fusion lets that noise in.
   Fix (deferred): detect the contract named in a question and filter to it. That turns the cross-contract
   case back into the one-contract case, where hybrid is best.
4. **Reranker: still no reliable gain.** −4 points within one contract, +8 across contracts, both within
   noise, +950 ms. Stays off (05 had the same conclusion on different questions).
5. Most row-to-row differences within one contract are inside the intervals: 120 questions can resolve
   about ±8 points. Only the header effect (cross-contract) is far outside noise.

## "Not found" threshold
Signal: cosine similarity of the question to its best candidate chunk (dense, arctic-embed-m).
Fitted on dev: the highest cut that refuses ≤2% of answerable questions → **0.269** (now the default in
`retrieval.py`). On **test**:

| Kind | n | Refused by threshold | Similarity min / median / max |
|---|---|---|---|
| answerable | 114 | 2% [0–6] | 0.26 / 0.45 / 0.69 |
| cuad_absent | 34 | 6% [2–19] | 0.23 / 0.42 / 0.62 |
| off_topic | 16 | 94% [72–99] | 0.10 / 0.23 / 0.33 |

The threshold is a cheap filter for off-topic questions: no LLM call, no cost. It can't catch a missing
clause: "Is there a non-compete?" looks like a real contract question whether or not the contract has one.
That's the LLM's job (rule 5 of the prompt), measured below.

## End to end: answers, refusals, faithfulness (test split, 82 questions)
`evals/generation_eval.py`, filtered to each question's contract, threshold 0.269, prompt `answer_v1`,
answer model `gemini-3.5-flash-lite`. Full table: `evals/results/generation_2026-12-11.md`.

| Answerable (57) | |
|---|---|
| Correct | 36 (63%) |
| Partial | 4 (7%) |
| Incorrect | 2 (4%) |
| Said "not found" | 15 (26%) |

**When it answers, it's right 86% of the time (36 of 42) and wrong 5% (2 of 42).** The main loss is refusing:

| Why the 15 answerable questions got "not found" | n |
|---|---|
| Gold clause not in the 5 retrieved sections (retrieval miss) | 9 (one of them also below the threshold) |
| Gold clause was retrieved, the LLM didn't recognise it | 5 |
| Gold retrieved, but similarity below the threshold | 1 |

| Unanswerable | Said "not found" | Before any LLM call |
|---|---|---|
| off_topic (8) | 100% | 100% (threshold) |
| cuad_absent (17) | 59% | 12% |

Of the 7 "clause absent" questions it answered, 4 answers actually say the clause isn't there (status should
have been `not_found`; a labelling issue in the prompt, not a hallucination), 3 present a nearby clause as the
answer (one arguably a CUAD label miss).

| Citations | |
|---|---|
| Answers whose every claim is supported by their own quotes | 45 / 49 (92%) |
| Quotes rejected by the word-exact check | 1 / 73 |
| Answers flagged `unsupported` | 0 |

Unfaithful cases share one pattern: a claim drawn from the cited *section* but not from the quoted *sentence*
(e.g. "WGT may terminate" lives in the lead-in, the quote is only the list item). The answer is true, the
evidence shown is incomplete.

Cost: 70 LLM calls for 82 questions (12 refused free by the threshold), ~2.4k tokens in / 195 out per call.
Latency p50 2.3 s; p95 23 s, inflated by Gemini 503 retries during the run.

### Grading
The Gemini judge's free tier is 20 requests/day (used up after 16), and `gemini-2.5-flash` is retired for new
users. So I (Claude Opus 5.5, via Claude Code) graded all 49 answered questions with the same `judge_v1`
rubric, against the lawyer's gold passages. Grades and one-line reasons per question: `evals/results/generation_2026-12-11_grades_claude.jsonl`.
On the 16 both judges graded, correctness agreed 13/16 and faithfulness 14/16; Claude was stricter in each
disagreement (e.g. "partial" where Gemini said "correct"). `--judge gemini-3.5-flash` reruns the API judge
when quota allows.

## The biggest lever found: how many chunks reach the LLM
The shipped setting keeps the best 5 chunks. On all 120 answerable questions (one contract):

| Chunks kept (`FINAL_K`) | Gold reaches the LLM | Avg context |
|---|---|---|
| **5 (shipped)** | **78%** | ~2.2k tokens |
| 8 | 82% | ~3.0k tokens |
| 10 | 88% | ~3.6k tokens |
| 30 (budget-capped) | 92% | ~5.4k tokens |

9 of 15 false refusals were exactly this. Going to 10 costs ~1.4k tokens per question (still far below the
model's limit). Not switched yet: the end-to-end numbers above were measured with 5, and a rerun needs
Gemini quota. **Next step: `FINAL_K=10`, then rerun `generation_eval.py`.**

## Deliberately deferred
- Contract routing for cross-contract questions (detect the named contract → filter), see ablation finding 3.
- Prompt v2: set `not_found` when the answer says the clause is absent; quote the lead-in of list items.
- Second judge pass by the Gemini judge on all 49 when quota allows; a human (lawyer) spot-check.
