"""Streamlit UI: upload contracts, ask questions, see answers with verified citations.

Talks only to the HTTP API (API_URL), never to Qdrant directly: one place owns the data.

    uv run streamlit run ui/app.py
"""

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
EXAMPLES = [
    "Is there a cap on liability?",
    "Can either party terminate without cause, and with how much notice?",
    "Which law governs the agreement?",
    "Is consent required to assign the contract?",
]
STATUS = {
    "answered": ("success", "Answered from the contract text"),
    "not_found": ("info", "Not found in the selected contracts"),
    "unsupported": ("warning", "The model answered but couldn't quote the contract to back it up: verify before relying on it"),
}

st.set_page_config(page_title="Contract Q&A", page_icon="📄", layout="wide")


@st.cache_data(ttl=10)
def documents() -> list[dict]:
    return httpx.get(f"{API_URL}/documents", timeout=10).raise_for_status().json()


with st.sidebar:
    st.header("Contracts")
    try:
        docs = documents()
    except httpx.HTTPError as e:
        st.error(f"API not reachable at {API_URL}: {e}")
        st.stop()
    selected = st.multiselect(
        f"Search in ({len(docs)} indexed; empty = all)", [d["doc_id"] for d in docs],
        help="Pick one contract for the most reliable answers. Searching all contracts works best when the "
             "question names the contract.",
    )

    upload = st.file_uploader("Add a contract (PDF with a text layer)", type="pdf")
    if upload and st.button("Ingest", use_container_width=True):
        r = httpx.post(f"{API_URL}/ingest", files={"file": (upload.name, upload.getvalue(), "application/pdf")}, timeout=60)
        if r.status_code == 202:
            st.success(f"Queued `{r.json()['doc_id']}`. It appears in the list when indexed (about 10-60 s).")
        else:
            st.error(f"{r.status_code}: {r.json().get('detail', r.text)}")
    if st.button("Refresh list", use_container_width=True):
        documents.clear()
        st.rerun()

st.title("Contract Q&A")
st.caption("Answers come only from the contract text. Every quote is checked word for word against the cited section.")

cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    if col.button(ex, use_container_width=True):
        st.session_state.question = ex

with st.form("ask"):
    question = st.text_area("Question", key="question", height=80, placeholder="e.g. What is the notice period to terminate?")
    asked = st.form_submit_button("Ask", type="primary")

if asked and question.strip():
    with st.spinner("Searching the contracts and drafting an answer…"):
        try:
            r = httpx.post(f"{API_URL}/query", json={"question": question, "doc_ids": selected or None}, timeout=120)
        except httpx.HTTPError as e:
            st.error(f"Request failed: {e}")
            st.stop()
    if r.status_code != 200:
        st.error(f"{r.status_code}: {r.json().get('detail', r.text)}")
        st.stop()
    res = r.json()

    kind, label = STATUS[res["status"]]
    getattr(st, kind)(label)
    st.markdown(res["answer"])

    if res["citations"]:
        st.subheader("Sources")
        for c in res["citations"]:
            pages = f"p. {c['page_start']}" if c["page_start"] == c["page_end"] else f"pp. {c['page_start']}-{c['page_end']}"
            with st.expander(f"[{c['source_id']}] {c['section_title'] or 'Section'} · {pages}", expanded=True):
                st.caption(c["doc_id"])
                st.markdown(f"> {c['quote']}")
    if res["rejected_citations"]:
        st.caption(f"{res['rejected_citations']} quote(s) the model gave were not found in the contract and were dropped.")

    t = res["timings_ms"]
    st.caption(
        f"{t.get('total', 0) / 1000:.1f} s · best match similarity {res['top_similarity'] or 0:.2f} · "
        f"{res['sources_used']} sections read · "
        + (f"{res['tokens'].get('input', 0)} tokens in / {res['tokens'].get('output', 0)} out" if res["llm_called"]
           else "no LLM call (nothing relevant enough)")
    )
