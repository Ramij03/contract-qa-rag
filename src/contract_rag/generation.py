"""Question -> grounded answer with verified citations.

    retrieve ── abstain? ──yes──► "not found" (no LLM call: nothing to ground an answer in)
       │no
    prompt = system rules (prompts/answer_v1.md) + <context> sources + <question>
    Gemini, temperature 0, JSON schema output ──► {status, answer, citations[{source_id, quote}]}
    verify every citation: does source_id exist, and is the quote really in that source?
       └─ an "answered" reply with zero verified quotes becomes "unsupported" (shown with a warning)
"""

import os
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from contract_rag import gemini
from contract_rag.retrieval import Retrieval, Source, retrieve
from contract_rag.store import ContractStore

GEN_MODEL = os.getenv("GEN_MODEL", "gemini-3.5-flash-lite")
PROMPT_FILE = Path(__file__).resolve().parents[2] / "prompts" / "answer_v1.md"
PROMPT_VERSION = PROMPT_FILE.stem  # logged with every answer, so eval results say which prompt produced them
SYSTEM_PROMPT = PROMPT_FILE.read_text()
NOT_FOUND_TEXT = "The provided contracts don't contain an answer to this question."


# --- What the LLM must return (enforced by Gemini's JSON schema mode, parsed by pydantic) ---
class LLMCitation(BaseModel):
    source_id: int
    quote: str


class LLMAnswer(BaseModel):
    status: Literal["answered", "not_found"]
    answer: str
    citations: list[LLMCitation]


# --- What we return to callers (API, UI, evals) ---
class Citation(BaseModel):
    source_id: int
    doc_id: str
    doc_title: str
    section_title: str
    page_start: int
    page_end: int
    quote: str
    section_text: str  # the whole cited clause, so the UI can show the quote in its context


class AnswerResult(BaseModel):
    question: str
    status: Literal["answered", "not_found", "unsupported"]
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    rejected_citations: int = 0  # quotes the LLM gave that aren't in the source
    llm_called: bool
    top_similarity: float | None
    sources_used: int
    model: str = GEN_MODEL
    prompt_version: str = PROMPT_VERSION
    tokens: dict[str, int] = Field(default_factory=dict)
    timings_ms: dict[str, float] = Field(default_factory=dict)


def _attr(v: str) -> str:
    return v.replace("&", "&amp;").replace('"', "&quot;")  # titles like '"Confidential Information"' can't break the tag


def build_prompt(question: str, sources: list[Source]) -> str:
    """Context first, question last: models attend best to instructions at the end of long input."""
    parts = []
    for i, s in enumerate(sources, start=1):
        text = s.text.replace("</source", "&lt;/source")  # a contract can't close our tag early
        pages = f"{s.page_start}" if s.page_start == s.page_end else f"{s.page_start}-{s.page_end}"
        parts.append(f'<source id="{i}" contract="{_attr(s.doc_title)}" section="{_attr(s.section_title)}" pages="{pages}">\n'
                     f"{text}\n</source>")
    return "<context>\n" + "\n".join(parts) + f"\n</context>\n\n<question>{question}</question>"


def _norm(s: str) -> str:
    s = s.lower().translate(str.maketrans("‘’“”", "''\"\""))
    return re.sub(r"\s+", " ", s).strip(" .…")


def _words(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def quote_in_source(quote: str, source_text: str) -> bool:
    """Exact match, ignoring case, spacing and punctuation; every word and digit must match.

    Tolerates copy slips (a dropped comma or apostrophe) and table markup (|---|) in the source,
    but rejects any changed word or number: "sixty (60)" never matches "thirty (30)".
    """
    q = _words(quote)
    if len(q) < 10:  # "30 days" matches almost anywhere: too short to prove anything
        return False
    return f" {q} " in f" {_words(source_text)} "


def verify_citations(llm: LLMAnswer, sources: list[Source]) -> tuple[list[Citation], int]:
    kept, rejected, seen = [], 0, set()
    for c in llm.citations:
        ok = 1 <= c.source_id <= len(sources) and quote_in_source(c.quote, sources[c.source_id - 1].text)
        if not ok:
            rejected += 1
            continue
        if (c.source_id, _norm(c.quote)) in seen:
            continue
        seen.add((c.source_id, _norm(c.quote)))
        s = sources[c.source_id - 1]
        kept.append(Citation(
            source_id=c.source_id, doc_id=s.doc_id, doc_title=s.doc_title, section_title=s.section_title,
            page_start=s.page_start, page_end=s.page_end, quote=c.quote,
            section_text=s.text,
        ))
    return kept, rejected


def _generate(prompt: str) -> tuple[LLMAnswer, dict[str, int]]:
    response = gemini.call(lambda: gemini.client().models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
        config={
            "system_instruction": SYSTEM_PROMPT,
            "temperature": 0,  # same question + same sources → same answer: reproducible evals
            "max_output_tokens": 1024,
            "response_mime_type": "application/json",
            "response_schema": LLMAnswer,
            "automatic_function_calling": {"disable": True},  # no tools here; also silences a log line per call
        },
    ))
    if not isinstance(response.parsed, LLMAnswer):  # cut off at max tokens, or blocked
        raise RuntimeError(f"Gemini returned no valid answer JSON (finish reason: {response.candidates[0].finish_reason})")
    u = response.usage_metadata
    return response.parsed, {"input": u.prompt_token_count or 0, "output": u.candidates_token_count or 0}


def answer(question: str, doc_ids: list[str] | None = None, store: ContractStore | None = None,
           use_rerank: bool | None = None) -> AnswerResult:
    t0 = time.perf_counter()
    r: Retrieval = retrieve(question, doc_ids, store=store, use_rerank=use_rerank)
    base = dict(question=question, top_similarity=r.top_similarity, sources_used=len(r.sources))
    if r.abstain:
        return AnswerResult(**base, status="not_found", answer=NOT_FOUND_TEXT, llm_called=False,
                            timings_ms={**r.timings_ms, "total": (time.perf_counter() - t0) * 1000})

    t1 = time.perf_counter()
    llm, tokens = _generate(build_prompt(question, r.sources))
    t2 = time.perf_counter()
    citations, rejected = verify_citations(llm, r.sources)

    if llm.status == "not_found":
        status, text, citations = "not_found", llm.answer, []
    elif not citations:
        status, text = "unsupported", llm.answer  # claims an answer but can't show it in the text
    else:
        status, text = "answered", llm.answer
    return AnswerResult(
        **base, status=status, answer=text, citations=citations, rejected_citations=rejected,
        llm_called=True, tokens=tokens,
        timings_ms={**r.timings_ms, "llm": (t2 - t1) * 1000, "total": (time.perf_counter() - t0) * 1000},
    )
