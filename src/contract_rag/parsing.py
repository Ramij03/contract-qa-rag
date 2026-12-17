"""PDF -> clean per-page markdown, keeping page numbers and headings.

Pipeline: pymupdf4llm (layout-aware, headings become '#', joins hyphenated
line breaks) -> clean_text per page -> strip_repeated_lines across pages.
Run `uv run python -m contract_rag.parsing some.pdf` to eyeball the output.
"""

import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf4llm

MIN_CHARS_PER_PAGE = 50  # below this on average, the PDF is almost surely a scan with no text layer


class ScannedPDFError(ValueError):
    """PDF has no usable text layer (needs OCR, which is deferred)."""


@dataclass(frozen=True)
class Page:
    number: int  # 1-based, as printed for citations
    text: str


@dataclass(frozen=True)
class ParsedDoc:
    doc_id: str
    title: str
    pages: list[Page]


_PAGE_NUMBER = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Normalise one page. Keeps punctuation and case: legal meaning lives there."""
    text = unicodedata.normalize("NFKC", text)  # ligatures (ﬁ->fi), non-breaking spaces, full-width chars
    text = text.replace("­", "")  # soft hyphens are invisible but break word matching
    text = re.sub(r"\*\*|__|</?(?:u|b|i)>", "", text)  # bold/underline markup: noise for embeddings and BM25
    text = re.sub(r"<br\s*/?>", " ", text)  # line breaks inside table cells: several tokens each, no meaning
    # shortcut: joins "non-\ncompete" to "noncompete" too; pymupdf4llm already handles most breaks
    text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _line_key(line: str) -> str:
    line = line.strip().lower()
    # digits -> '#' only for page footers ("Acme Agreement - Page 3"), else "Clause 1"/"Clause 2" would collide
    return re.sub(r"\d+", "#", line) if re.search(r"\bpage\s*\d", line) else line


def strip_repeated_lines(pages: list[str], ratio: float = 0.5, min_pages: int = 3) -> list[str]:
    """Drop headers/footers (lines on more than `ratio` of pages) and bare page numbers."""
    repeated: set[str] = set()
    if len(pages) >= min_pages:
        counts = Counter(k for p in pages for k in {_line_key(l) for l in p.splitlines() if l.strip()})
        repeated = {k for k, c in counts.items() if c / len(pages) > ratio}

    out = []
    for p in pages:
        kept = [
            l for l in p.splitlines()
            if not (l.strip() and (_line_key(l) in repeated or _PAGE_NUMBER.match(l)))
        ]
        out.append(re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip())
    return out


def parse_pdf(path: str | Path, doc_id: str | None = None) -> ParsedDoc:
    path = Path(path)
    raw = pymupdf4llm.to_markdown(str(path), page_chunks=True, use_ocr=False, show_progress=False)
    if not raw:
        raise ScannedPDFError(f"{path.name}: no pages")

    cleaned = [clean_text(p["text"]) for p in raw]
    # check before stripping: the question is "is there a text layer?", not "how much survives cleaning?"
    if sum(len(t) for t in cleaned) / len(cleaned) < MIN_CHARS_PER_PAGE:
        raise ScannedPDFError(f"{path.name}: no text layer, needs OCR")
    texts = strip_repeated_lines(cleaned)

    pages = [Page(number=p["metadata"]["page_number"], text=t) for p, t in zip(raw, texts)]
    title = raw[0]["metadata"].get("title") or path.stem
    return ParsedDoc(doc_id=doc_id or path.stem, title=title, pages=pages)


if __name__ == "__main__":
    doc = parse_pdf(sys.argv[1])
    print(f"# {doc.title}  ({len(doc.pages)} pages)\n")
    for page in doc.pages:
        print(f"----- page {page.number} -----\n{page.text}\n")
