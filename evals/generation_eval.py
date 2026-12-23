"""End-to-end eval on the TEST split: retrieval + Gemini answer + citation check, graded by a judge model.

Question filtered to its contract (the UI's main use). Every result is appended to .eval_cache/ as it
finishes and skipped on rerun, so quota stops and 503 storms only pause the run.

    uv run python evals/generation_eval.py                # answer + judge, then write the report
    uv run python evals/generation_eval.py --threshold 0.25

Judge = a different, larger model than the answerer (a model grading itself is biased toward itself).
"""

import argparse
import datetime
import json
import statistics
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from contract_rag import gemini, generation, retrieval
from contract_rag.store import ContractStore

QUESTIONS = Path("evals/questions.jsonl")
CACHE = Path(".eval_cache")
RESULTS = Path("evals/results")
# --judge claude-* reads an offline verdicts file instead of calling an API (how the 2026-12-11 run was graded,
# when the free tier ran out; see docs/decisions/07-evals.md).
JUDGE_MODEL = "gemini-3.5-flash"
JUDGE_PROMPT_FILE = Path("prompts/judge_v1.md")


class Verdict(BaseModel):
    correctness: Literal["correct", "partial", "incorrect"]
    faithful: bool
    reason: str


def load_done(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, path.open())} if path.exists() else {}


def append(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def judge(q: dict, a: dict) -> Verdict:
    quotes = "\n".join(f"- {c['quote']}" for c in a["citations"]) or "(none)"
    gold = "\n".join(f"- {g}" for g in q["gold"])
    prompt = (f"<question>{q['question']}</question>\n<gold>\n{gold}\n</gold>\n"
              f"<answer>{a['answer']}</answer>\n<quotes>\n{quotes}\n</quotes>")
    r = gemini.call(lambda: gemini.client().models.generate_content(
        model=JUDGE_MODEL, contents=prompt,
        config={"system_instruction": JUDGE_PROMPT_FILE.read_text(), "temperature": 0,
                "response_mime_type": "application/json", "response_schema": Verdict,
                "automatic_function_calling": {"disable": True}},
    ))
    if not isinstance(r.parsed, Verdict):
        raise RuntimeError("judge returned no valid JSON")
    return r.parsed


def pct(k: int, n: int) -> str:
    return f"{k}/{n} = {k / n:.0%}" if n else "–"


def report(qs: list[dict], ans: dict, ver: dict, threshold: float) -> str:
    by_kind = lambda kind: [q for q in qs if q["kind"] == kind and q["id"] in ans]  # noqa: E731
    A = by_kind("answerable")
    answered = [q for q in A if ans[q["id"]]["status"] != "not_found"]
    judged = [q for q in answered if q["id"] in ver]
    c = lambda label: sum(ver[q["id"]]["correctness"] == label for q in judged)  # noqa: E731
    all_answered = [q for q in qs if q["id"] in ans and ans[q["id"]]["status"] != "not_found" and q["id"] in ver]
    lat = sorted(ans[q["id"]]["timings_ms"]["total"] for q in qs if q["id"] in ans)
    llm = [ans[q["id"]] for q in qs if q["id"] in ans and ans[q["id"]]["llm_called"]]
    cites = [x for q in qs if q["id"] in ans for x in [ans[q["id"]]]]
    kept, rejected = sum(len(x["citations"]) for x in cites), sum(x["rejected_citations"] for x in cites)
    lines = [
        f"# Generation eval, {datetime.date.today()}", "",
        f"Test split, filtered to each question's contract. Answer model `{generation.GEN_MODEL}`, prompt "
        f"`{generation.PROMPT_VERSION}`, judge `{JUDGE_MODEL}` (`{JUDGE_PROMPT_FILE.stem}`), "
        f"similarity threshold {threshold:.3f}.", "",
        "## Answerable questions", "",
        "| Metric | Value |", "|---|---|",
        f"| Correct (judge) | {pct(c('correct'), len(A))} |",
        f"| Partial | {pct(c('partial'), len(A))} |",
        f"| Incorrect | {pct(c('incorrect'), len(A))} |",
        f"| Said \"not found\" (false refusal) | {pct(len(A) - len(answered), len(A))} |",
        f"| `unsupported` (answer without a verifiable quote) | "
        f"{pct(sum(ans[q['id']]['status'] == 'unsupported' for q in A), len(A))} |", "",
        "## Unanswerable questions (correct behaviour = \"not found\")", "",
        "| Kind | Refused | of which before the LLM (threshold) |", "|---|---|---|",
    ]
    for kind in ("cuad_absent", "off_topic"):
        U = by_kind(kind)
        nf = [q for q in U if ans[q["id"]]["status"] == "not_found"]
        lines.append(f"| {kind} | {pct(len(nf), len(U))} | {pct(sum(not ans[q['id']]['llm_called'] for q in nf), len(U))} |")
    lines += [
        "", "## Citations and faithfulness", "", "| Metric | Value |", "|---|---|",
        f"| Faithful: every claim supported by its own quotes (judge, all answered) | "
        f"{pct(sum(ver[q['id']]['faithful'] for q in all_answered), len(all_answered))} |",
        f"| Quotes rejected by the citation check | {pct(rejected, kept + rejected)} |", "",
        "## Cost and latency", "", "| Metric | Value |", "|---|---|",
        f"| End-to-end latency p50 / p95 | {lat[len(lat) // 2] / 1000:.1f} s / {lat[int(0.95 * (len(lat) - 1))] / 1000:.1f} s |",
        f"| LLM calls | {len(llm)} of {len(lat)} questions |",
        f"| Tokens per LLM call, mean in / out | {statistics.mean(x['tokens']['input'] for x in llm):.0f} / "
        f"{statistics.mean(x['tokens']['output'] for x in llm):.0f} |",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    global JUDGE_MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=retrieval.SIMILARITY_ABSTAIN_BELOW)
    ap.add_argument("--judge", default=JUDGE_MODEL, help="gemini model to grade via API, or claude-* = offline verdicts file")
    args = ap.parse_args()
    JUDGE_MODEL = args.judge
    retrieval.SIMILARITY_ABSTAIN_BELOW = args.threshold

    qs = [q for q in map(json.loads, QUESTIONS.open()) if q["split"] == "test"]
    CACHE.mkdir(exist_ok=True)
    tag = f"{generation.GEN_MODEL}_{generation.PROMPT_VERSION}_thr{args.threshold:.3f}"
    ans_path, ver_path = CACHE / f"answers_{tag}.jsonl", CACHE / f"verdicts_{tag}_{JUDGE_MODEL}_{JUDGE_PROMPT_FILE.stem}.jsonl"
    ans, ver = load_done(ans_path), load_done(ver_path)

    store = ContractStore()
    try:
        run(qs, ans, ver, ans_path, ver_path, store)
    except gemini.QuotaExhausted as e:
        print(f"stopped: {e}\n{len(ans)}/{len(qs)} answered, {len(ver)} judged; rerun later to resume")
        raise SystemExit(1)
    finally:
        store.client.close()

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"generation_{datetime.date.today()}.md"
    out.write_text(report(qs, ans, ver, args.threshold))
    print(out.read_text())


def run(qs, ans, ver, ans_path, ver_path, store) -> None:
    for i, q in enumerate(qs, 1):
        if q["id"] not in ans:
            r = generation.answer(q["question"], [q["doc_id"]], store=store)
            ans[q["id"]] = {"id": q["id"], **r.model_dump(exclude={"citations": {"__all__": {"section_text"}}})}
            append(ans_path, ans[q["id"]])
        a = ans[q["id"]]
        if a["status"] != "not_found" and q["id"] not in ver and not JUDGE_MODEL.startswith("claude"):
            if q["gold"]:
                v = judge(q, a)
            else:  # unanswerable but answered: only faithfulness is meaningful; judge vs empty gold
                v = judge({**q, "gold": ["(the lawyer found no relevant passage in this contract)"]}, a)
            ver[q["id"]] = {"id": q["id"], **v.model_dump()}
            append(ver_path, ver[q["id"]])
        print(f"[{i}/{len(qs)}] {q['kind']:11} {a['status']:11} {ver.get(q['id'], {}).get('correctness', '')}", flush=True)


if __name__ == "__main__":
    main()
