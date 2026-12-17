# Retrieval eval, 2026-12-11

120 answerable CUAD questions over 59 contracts (none used during development), 120 contracts indexed. 95% Wilson intervals in brackets.
Wins/losses: questions this row gets right (Hit@8k) that the row above misses, and vice versa.

## One contract (filtered)

| Setup | Hit@8k | Hit@24k | MRR@10 | vs row above (Hit@8k) | Rerank ms |
|---|---|---|---|---|---|
| fixed chunks, dense | 74% [66%–81%] | 88% [80%–92%] | 0.49 | – | 0 |
| clause chunks, dense | 75% [67%–82%] | 87% [79%–92%] | 0.55 | +7 / −6 | 0 |
| + context header | 73% [65%–80%] | 88% [81%–93%] | 0.55 | +5 / −7 | 0 |
| + BM25 hybrid (shipped) | 74% [66%–81%] | 92% [86%–96%] | 0.60 | +9 / −8 | 0 |
| + MiniLM rerank | 70% [61%–77%] | 90% [83%–94%] | 0.53 | +10 / −15 | 950 |

## All contracts (contract named in question)

| Setup | Hit@8k | Hit@24k | MRR@10 | vs row above (Hit@8k) | Rerank ms |
|---|---|---|---|---|---|
| fixed chunks, dense | 30% [23%–39%] | 49% [40%–58%] | 0.16 | – | 0 |
| clause chunks, dense | 27% [20%–35%] | 43% [35%–52%] | 0.20 | +7 / −11 | 0 |
| + context header | 68% [59%–75%] | 85% [78%–90%] | 0.50 | +53 / −4 | 0 |
| + BM25 hybrid (shipped) | 60% [51%–68%] | 77% [68%–83%] | 0.45 | +2 / −11 | 0 |
| + MiniLM rerank | 68% [60%–76%] | 83% [76%–89%] | 0.47 | +16 / −6 | 950 |

## "Not found" threshold (dense cosine of best candidate)

Fitted on dev: highest cut that refuses ≤2% of answerable dev questions → **0.269**. Reported on test:

| Question kind (test, both regimes) | n | Refused (similarity < threshold) | Similarity min / median / max |
|---|---|---|---|
| answerable | 114 | 2% [0%–6%] | 0.26 / 0.45 / 0.69 |
| cuad_absent | 34 | 6% [2%–19%] | 0.23 / 0.42 / 0.62 |
| off_topic | 16 | 94% [72%–99%] | 0.10 / 0.23 / 0.33 |
