import pymupdf
import pytest

from contract_rag.parsing import ScannedPDFError, clean_text, parse_pdf, strip_repeated_lines


def test_clean_text_fixes_ligatures_hyphens_and_spaces():
    raw = "The ﬁrst  party shall termi-\nnate.\n\n\n\nNext"
    assert clean_text(raw) == "The first party shall terminate.\n\nNext"


def test_clean_text_keeps_punctuation_and_case():
    assert clean_text('Buyer shall not, "in any event", pay $1,000.00.') == 'Buyer shall not, "in any event", pay $1,000.00.'


def test_strip_repeated_lines_removes_headers_and_page_numbers():
    pages = [f"ACME CONFIDENTIAL\nClause {i} text\nPage {i} of 4" for i in range(1, 5)]
    assert strip_repeated_lines(pages) == [f"Clause {i} text" for i in range(1, 5)]


def test_strip_repeated_lines_skips_short_docs():
    # with 2 pages we can't tell a header from real content, so only bare page numbers go
    assert strip_repeated_lines(["Same line\n1", "Same line\n2"]) == ["Same line", "Same line"]


def _make_pdf(path, bodies):
    doc = pymupdf.open()
    for i, body in enumerate(bodies, start=1):
        page = doc.new_page()
        page.insert_text((72, 40), "ACME CONFIDENTIAL", fontsize=9)
        page.insert_text((72, 100), body[0], fontsize=16)
        page.insert_text((72, 130), body[1], fontsize=11)
        page.insert_text((280, 800), f"Page {i} of {len(bodies)}", fontsize=9)
    doc.save(path)


def test_parse_pdf_keeps_pages_and_headings(tmp_path):
    pdf = tmp_path / "supply.pdf"
    _make_pdf(pdf, [
        ("1. DEFINITIONS", "Products means the goods listed in Exhibit A."),
        ("2. TERM", "This Agreement lasts five years."),
        ("3. TERMINATION", "Either party may terminate on 30 days notice."),
    ])
    doc = parse_pdf(pdf)

    assert doc.doc_id == "supply"
    assert [p.number for p in doc.pages] == [1, 2, 3]
    assert "# 3. TERMINATION" in doc.pages[2].text
    assert "30 days notice" in doc.pages[2].text
    assert all("CONFIDENTIAL" not in p.text and "Page" not in p.text for p in doc.pages)


def test_parse_pdf_rejects_scans(tmp_path):
    pdf = tmp_path / "scan.pdf"
    doc = pymupdf.open()
    doc.new_page()  # a page with no text layer, like an image-only scan
    doc.save(pdf)
    with pytest.raises(ScannedPDFError):
        parse_pdf(pdf)


def test_clean_text_strips_bold_and_underline_markup():
    assert clean_text("6.** **<u>Confidential Information</u>** Each party") == "6. Confidential Information Each party"


def test_clean_text_replaces_table_line_breaks():
    assert clean_text("|Call<br>Letters|Launch<br/>Date|") == "|Call Letters|Launch Date|"
