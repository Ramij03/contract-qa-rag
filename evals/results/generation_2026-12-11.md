# Generation eval, 2026-12-11

Test split, filtered to each question's contract. Answer model `gemini-3.5-flash-lite`, prompt `answer_v1`, judge `claude-opus-5-5` (`judge_v1`), similarity threshold 0.269.

## Answerable questions

| Metric | Value |
|---|---|
| Correct (judge) | 36/57 = 63% |
| Partial | 4/57 = 7% |
| Incorrect | 2/57 = 4% |
| Said "not found" (false refusal) | 15/57 = 26% |
| `unsupported` (answer without a verifiable quote) | 0/57 = 0% |

## Unanswerable questions (correct behaviour = "not found")

| Kind | Refused | of which before the LLM (threshold) |
|---|---|---|
| cuad_absent | 10/17 = 59% | 2/17 = 12% |
| off_topic | 8/8 = 100% | 8/8 = 100% |

## Citations and faithfulness

| Metric | Value |
|---|---|
| Faithful: every claim supported by its own quotes (judge, all answered) | 45/49 = 92% |
| Quotes rejected by the citation check | 1/73 = 1% |

## Cost and latency

| Metric | Value |
|---|---|
| End-to-end latency p50 / p95 | 2.3 s / 23.0 s |
| LLM calls | 70 of 82 questions |
| Tokens per LLM call, mean in / out | 2365 / 195 |

## Who graded, and can the grades be trusted
Graded by Claude Opus 5.5 (in Claude Code) with the `judge_v1` rubric, reading each answer against the lawyer's
gold passages; answers and per-question grades with reasons are in `generation_2026-12-11_answers.jsonl` / `_grades_claude.jsonl` (Gemini partial: `_grades_gemini_partial.jsonl`).
The Gemini judge (`gemini-3.5-flash`) graded the first 16 before its free quota (20/day) ran out.
Agreement on those 16: correctness 13/16, faithfulness 14/16; in every disagreement Claude was the stricter one.
p95 latency is inflated by Gemini 503 "high demand" retries during the run.
