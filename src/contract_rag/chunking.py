"""Contract -> sections (parents, sent to the LLM) -> small overlapping chunks (children, embedded).

    ParsedDoc ──split_sections──► Section (one clause, ≤ MAX_PARENT_CHARS, knows its pages)
              ──chunk_document──► Chunk   (≤ CHILD_CHARS, never crosses a section,
                                           embed_text = context header + text)

Sizes are in characters; 1 token ≈ 4 chars of English, so 1400 chars ≈ 350 tokens.
"""

import bisect
import hashlib
import re
import uuid
from dataclasses import dataclass

from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PDFReader

from contract_rag.parsing import ParsedDoc

CHILD_CHARS = 1400  # ≈350 tokens: small enough that one chunk = one idea, so its vector is precise
CHILD_OVERLAP = 200  # ≈15%: a sentence cut at a boundary still appears whole in one chunk
MAX_PARENT_CHARS = 6000  # ≈1500 tokens: caps what one section adds to the LLM prompt
MIN_SECTION_CHARS = 500  # smaller sections (a lone heading, one definition) merge into the next one

# "7." / "7.2" / "7.2.1" followed by a capital, "(" or a quote. Needs a dot so "30 Days" at a line start isn't a heading.
# Bump when what a Chunk stores changes: it's part of content_hash, so ingest re-indexes old chunks
# instead of skipping them as "unchanged".
CHUNK_VERSION = 2

_NUMBERED = re.compile(r"^(?P<num>\d{1,3}\.(?:\d{1,3}\.?)*)\s+(?=[A-Z(\"“'])")
_KEYWORD = re.compile(r"^(?:ARTICLE|Article|SECTION|Section)\s+(?P<num>[IVXLC]+|\d{1,3}(?:\.\d{1,3})*)\b")
_SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " "]  # best place to cut first


@dataclass(frozen=True)
class Section:
    id: str  # clause number like "7.2", or "s3" when unnumbered
    title: str
    text: str
    page_start: int
    page_end: int
    page_marks: tuple[tuple[int, int], ...]  # (offset in text where a page begins, page number)

    def page_at(self, pos: int) -> int:
        return self.page_marks[bisect.bisect_right(self.page_marks, (pos, float("inf"))) - 1][1]


@dataclass(frozen=True)
class Chunk:
    id: str
    parent_id: str
    doc_id: str
    doc_title: str
    section_id: str
    section_title: str
    page_start: int
    page_end: int
    text: str  # what we show and cite
    embed_text: str  # what we embed: header + text
    parent_text: str  # whole section, sent to the LLM
    parent_page_start: int  # pages of the whole section, for citing what the LLM read
    parent_page_end: int
    content_hash: str


def heading_of(line: str) -> tuple[str | None, str] | None:
    """(clause number or None, title) if the line starts a clause, else None."""
    s = line.strip()
    is_md = s.startswith("#")
    s = s.lstrip("#").strip("*_ ")
    if not s or s.startswith("|"):  # tables are never headings
        return None
    m = _NUMBERED.match(s) or _KEYWORD.match(s)
    if not m and not is_md:
        return None
    num = m.group("num").rstrip(".") if m else None
    prefix = m.group(0) if m else ""
    # inline heading "7.2 Termination. Either party…": title ends at the first ". " or ": " after the number
    head = re.split(r"\s*[.:]\s", s[len(prefix):], maxsplit=1)[0]
    return num, (prefix + head)[:80].strip()


def split_spans(text: str, max_chars: int, overlap: int = 0) -> list[tuple[int, int]]:
    """Recursive-style split returning exact (start, end) offsets into `text`.

    Greedy: take up to max_chars, then cut at the best separator (paragraph > line > sentence > … > space)
    found in the second half of the window. Offsets (not copies) let us map every chunk back to its pages.
    """
    spans, start, n = [], 0, len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            for sep in _SEPARATORS:
                cut = text.rfind(sep, start + max_chars // 2, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        spans.append((start, end))
        if end >= n:
            break
        nxt = max(end - overlap, start + 1)
        if overlap:  # start the overlap at a sentence start if one is in the window, else at a word start
            for sep in (". ", " "):
                cut = text.find(sep, nxt, end)
                if cut != -1:
                    nxt = cut + len(sep)
                    break
        start = nxt
    return [(s, e) for s, e in spans if text[s:e].strip()]


class _Draft:
    def __init__(self, num: str | None, title: str):
        self.num, self.title, self.lines = num, title, []  # lines: (page, text)

    def size(self) -> int:
        return sum(len(t) for _, t in self.lines)


def _to_sections(drafts: list[_Draft]) -> list[Section]:
    sections = []
    for i, d in enumerate(drafts):
        text, marks = "", []  # marks: (offset, page) wherever the page changes
        for page, line in d.lines:
            if not marks or marks[-1][1] != page:
                marks.append((len(text), page))
            text += line + "\n"
        parts = split_spans(text, MAX_PARENT_CHARS) if len(text) > MAX_PARENT_CHARS else [(0, len(text))]
        for k, (s, e) in enumerate(parts):
            raw = text[s:e]
            s += len(raw) - len(raw.lstrip())  # shift offsets past the whitespace strip() removes
            body = raw.strip()
            # re-base marks onto this part: the page in force at s, then every page change inside it
            first = max(p for off, p in marks if off <= s) if marks else 1
            local = [(0, first)] + [(off - s, p) for off, p in marks if s < off < s + len(body)]
            suffix = len(parts) > 1
            sections.append(Section(
                id=(d.num or f"s{i}") + (f"#{k + 1}" if suffix else ""),
                title=d.title + (f" (part {k + 1})" if suffix else ""),
                text=body,
                page_start=local[0][1],
                page_end=local[-1][1],
                page_marks=tuple(local),
            ))
    return sections


def split_sections(doc: ParsedDoc) -> list[Section]:
    drafts, cur = [], _Draft(None, "Preamble")
    for page in doc.pages:
        for line in page.text.splitlines():
            h = heading_of(line)
            if h and cur.size() >= MIN_SECTION_CHARS:
                drafts.append(cur)
                cur = _Draft(*h)
            elif h and cur.title == "Preamble":  # tiny preamble (e.g. just the contract name): adopt the first heading
                cur.num, cur.title = h
            elif h and h[1] != cur.title:  # tiny section: merge forward, keep both names
                cur.title = f"{cur.title.split(' … ')[0]} … {h[1]}"
            cur.lines.append((page.number, line))
    if cur.size():
        drafts.append(cur)
    return _to_sections(drafts)


def _uuid(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def _header(doc: ParsedDoc, sec: Section, s: int, e: int) -> str:
    p0, p1 = sec.page_at(s), sec.page_at(max(s, e - 1))
    pages = f"p.{p0}" if p0 == p1 else f"pp.{p0}-{p1}"
    return f"Contract: {doc.title} | Section: {sec.title} | {pages}\n\n"


def _fit(doc: ParsedDoc, sec: Section, s: int, e: int, too_long) -> list[tuple[int, int]]:
    """Split a span in two until header + text fits the embedding model's input limit.

    Characters are only a proxy for tokens: dense legal text and tables run ~2.2 chars/token, not 4,
    so a 1400-char chunk can exceed 512 tokens and the model would silently drop its end.
    """
    if too_long is None or e - s < 200 or not too_long(_header(doc, sec, s, e) + sec.text[s:e].strip()):
        return [(s, e)]
    halves = split_spans(sec.text[s:e], (e - s) // 2 + 1, CHILD_OVERLAP // 2)
    return [span for hs, he in halves for span in _fit(doc, sec, s + hs, s + he, too_long)]


def chunk_document(doc: ParsedDoc, too_long=None) -> list[Chunk]:
    """too_long(text) -> bool: the embedding model's own limit check (embedding.too_long). None = skip."""
    chunks = []
    for si, sec in enumerate(split_sections(doc)):
        parent_id = _uuid(f"{doc.doc_id}:{si}")
        spans = [sp for s, e in split_spans(sec.text, CHILD_CHARS, CHILD_OVERLAP) for sp in _fit(doc, sec, s, e, too_long)]
        for ci, (s, e) in enumerate(spans):
            text = sec.text[s:e].strip()
            embed_text = _header(doc, sec, s, e) + text
            chunks.append(Chunk(
                id=_uuid(f"{doc.doc_id}:{si}:{ci}"),
                parent_id=parent_id,
                doc_id=doc.doc_id,
                doc_title=doc.title,
                section_id=sec.id,
                section_title=sec.title,
                page_start=sec.page_at(s),
                page_end=sec.page_at(max(s, e - 1)),
                text=text,
                embed_text=embed_text,
                parent_text=sec.text,
                parent_page_start=sec.page_start,
                parent_page_end=sec.page_end,
                content_hash=hashlib.sha256(f"v{CHUNK_VERSION}:{embed_text}".encode()).hexdigest()[:16],
            ))
    return chunks


# --- Baseline from the tutorial, kept for the eval ablation (Phase 7). ---
_baseline_splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


def load_and_chunk_pdf(path: str) -> list[str]:
    docs = PDFReader().load_data(file=path)
    chunks = []
    for d in docs:
        if getattr(d, "text", None):
            chunks.extend(_baseline_splitter.split_text(d.text))
    return chunks
