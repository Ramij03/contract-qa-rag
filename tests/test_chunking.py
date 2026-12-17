from contract_rag.chunking import (
    CHILD_CHARS,
    MAX_PARENT_CHARS,
    chunk_document,
    heading_of,
    split_sections,
    split_spans,
)
from contract_rag.parsing import Page, ParsedDoc

LOREM = "The Supplier shall deliver the Products in accordance with the terms set out herein. "


def doc(*pages: str) -> ParsedDoc:
    return ParsedDoc("acme", "Acme Supply Agreement", [Page(i, t) for i, t in enumerate(pages, start=1)])


def test_heading_of_detects_clause_styles():
    assert heading_of("# 3. TERMINATION") == ("3", "3. TERMINATION")
    assert heading_of("7.2 Termination. Either party may end it.") == ("7.2", "7.2 Termination")
    assert heading_of('1.17 "Problem Report" means a report.')[0] == "1.17"
    assert heading_of("ARTICLE V DEFINITIONS")[0] == "V"
    assert heading_of("**Section 12** Notices")[0] == "12"


def test_heading_of_ignores_body_lines():
    assert heading_of("30 Business Days after delivery") is None  # no dot -> not a clause number
    assert heading_of("1. the Products listed") is None  # lowercase -> list item, not heading
    assert heading_of("| 1. Fee | $100 |") is None  # table row
    assert heading_of("Either party may terminate.") is None


def test_split_spans_is_exact_bounded_and_overlapping():
    text = LOREM * 60
    spans = split_spans(text, 1400, 200)
    assert all(e - s <= 1400 for s, e in spans)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)  # nothing lost
    assert all(s2 < e1 for (_, e1), (s2, _) in zip(spans, spans[1:]))  # consecutive spans overlap
    assert all(text[s:e].startswith("The") for s, e in spans[1:])  # cut at sentence/word boundaries


def test_sections_split_on_headings_and_keep_pages():
    d = doc(
        "MASTER AGREEMENT\n\n1. DEFINITIONS\n\n" + LOREM * 8,
        "2. TERM\n\n" + LOREM * 8,
        LOREM * 4 + "\n\n3. TERMINATION\n\nEither party may terminate on 30 days notice. " + LOREM * 6,
    )
    secs = split_sections(d)
    assert [s.id for s in secs] == ["1", "2", "3"]  # tiny preamble adopted the first heading
    assert (secs[1].page_start, secs[1].page_end) == (2, 3)  # clause 2 runs onto page 3
    assert secs[2].page_start == 3 and "30 days notice" in secs[2].text


def test_tiny_sections_merge_forward():
    d = doc("ARTICLE I DEFINITIONS\n\n1.1 \"Products\" means goods.\n\n1.2 \"Term\" means five years. " + LOREM * 8)
    secs = split_sections(d)
    assert len(secs) == 1
    assert "1.1" in secs[0].text and "1.2" in secs[0].text


def test_huge_unheaded_section_is_capped():
    secs = split_sections(doc(LOREM * 200))
    assert len(secs) > 1
    assert all(len(s.text) <= MAX_PARENT_CHARS for s in secs)
    assert secs[1].title.endswith("(part 2)")


def test_chunks_stay_inside_sections_and_carry_context():
    d = doc("1. DEFINITIONS\n\n" + LOREM * 30, "2. TERMINATION\n\nEither party may terminate on 30 days notice. " + LOREM * 30)
    chunks = chunk_document(d)
    for c in chunks:
        assert c.text in c.parent_text  # never crosses a section
        assert len(c.text) <= CHILD_CHARS
        assert c.embed_text.startswith("Contract: Acme Supply Agreement | Section: ")
    term = [c for c in chunks if "30 days notice" in c.text]
    assert term and term[0].section_id == "2" and term[0].page_start == 2
    assert "p.2" in term[0].embed_text


def test_chunk_ids_are_deterministic():
    d = doc("1. DEFINITIONS\n\n" + LOREM * 30)
    assert [c.id for c in chunk_document(d)] == [c.id for c in chunk_document(d)]


def test_heading_title_cut_after_number():
    assert heading_of("7. Conditions of the Obligations of the Agent . The obligations")[1] == "7. Conditions of the Obligations of the Agent"
    assert heading_of("ARTICLE V DEFINITIONS")[1] == "ARTICLE V DEFINITIONS"


def test_chunks_are_resplit_until_they_fit_the_model():
    d = doc("1. DEFINITIONS\n\n" + LOREM * 30)
    too_long = lambda text: len(text) > 700  # stand-in for the model's token limit
    chunks = chunk_document(d, too_long=too_long)
    assert all(not too_long(c.embed_text) for c in chunks)
    assert len(chunks) > len(chunk_document(d))  # it actually had to split
    assert all(c.text in c.parent_text for c in chunks)
    covered = "".join(c.text for c in chunks)
    assert "set out herein" in covered and chunks[-1].text.endswith("herein.")  # nothing dropped at the end
