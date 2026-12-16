"""Thin Streamlit client for the API. Contains no RAG logic: everything goes through HTTP."""

import os
from pathlib import Path

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


@st.cache_resource
def api_client(url: str) -> httpx.Client:
    return httpx.Client(base_url=url, timeout=120)


client = api_client(API_URL)


def request(method: str, path: str, **kwargs):
    try:
        response = client.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        st.error(exc.response.text)
    except httpx.RequestError:
        st.error("Cannot reach the document service. Check that the API is running.")
    if st.button("Retry connection"):
        st.rerun()
    st.stop()


@st.fragment(run_every=2)
def watch_indexing(pending: set[int]) -> None:
    docs = request("GET", "/documents")
    if pending != {doc["id"] for doc in docs if doc["status"] in ("queued", "processing")}:
        st.rerun()
    st.info("Indexing your PDF. Scanned pages need text recognition and can take a few minutes.")


st.set_page_config(page_title="Knowledge Assistant", page_icon=":material/menu_book:", layout="centered")
st.title("Knowledge Assistant")
st.write("Ask a question about a PDF and inspect the passage behind the answer.")
sample = Path(__file__).resolve().parents[1] / "docs" / "field-guide.pdf"

# A new widget key clears the selection after upload. Reruns (including delete) cannot resubmit it.
upload_key = st.session_state.setdefault("upload_number", 0)
uploaded = st.file_uploader("Upload a PDF", type=["pdf"], key=f"pdf_{upload_key}")
if uploaded is not None:
    with st.spinner("Uploading PDF…"):
        request("POST", "/documents", files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")})
    st.session_state.upload_number += 1
    st.rerun()

docs = request("GET", "/documents")
pending = {doc["id"] for doc in docs if doc["status"] in ("queued", "processing")}
ready = [doc for doc in docs if doc["status"] == "done" and doc["chunk_count"] > 0]
failed = [doc for doc in docs if doc["status"] == "failed"]
if pending:
    watch_indexing(pending)
for doc in failed:
    st.error(f"{doc['name']} could not be indexed. {doc['error']} Upload the PDF again to retry.")
if ready:
    st.caption("Ready to search · " + ", ".join(doc["name"] for doc in ready))
elif not pending and not failed:
    st.info("Choose a PDF above. Indexing starts automatically.")

with st.sidebar:
    st.header("Documents")
    if sample.exists():
        st.download_button(
            "Download sample PDF", sample.read_bytes(), file_name=sample.name, mime="application/pdf"
        )
        available = any(doc["name"] == sample.name and doc["status"] != "failed" for doc in docs)
        if not available and st.button("Load sample PDF"):
            request(
                "POST", "/documents", files={"file": (sample.name, sample.read_bytes(), "application/pdf")}
            )
            st.rerun()
    for doc in docs:
        col1, col2 = st.columns([4, 1])
        label = f"{doc['chunk_count']} chunks" if doc in ready else doc["status"]
        col1.write(f"**{doc['name']}**  \n{label}")
        if col2.button("🗑", key=f"del-{doc['id']}", help="Delete", disabled=doc["id"] in pending):
            request("DELETE", f"/documents/{doc['id']}")
            st.rerun()

# ---------- Main: ask ----------
question = st.text_input("Ask a question about your documents", key="question")
with st.expander("Search settings"):
    mode = st.selectbox("Retrieval mode", ["hybrid", "dense", "bm25"])
    rerank = st.toggle("Cross-encoder rerank", value=True)
    top_k = st.slider("Chunks (top_k)", 1, 10, 5)

can_ask = bool(ready) and not pending
submitted = st.button("Ask", key="ask", type="primary", disabled=not can_ask)
if any(doc["name"] == "field-guide.pdf" for doc in ready):
    example = "How long does the backup battery last during a power outage?"

    def fill_example():
        st.session_state.question = example

    if st.button("Try the sample question", key="example", on_click=fill_example, disabled=not can_ask):
        submitted = True
if submitted and question.strip():
    with st.spinner("Thinking…"):
        data = request(
            "POST",
            "/ask",
            json={"question": question.strip(), "mode": mode, "rerank": rerank, "top_k": top_k},
        )

    st.subheader("Answer")
    st.write(data["answer"])
    st.caption(f"{data['provider']} · {data['timings_ms']['total']:.0f} ms")
    st.subheader("Sources")
    for c in data["citations"]:
        marker = "★ cited" if c["cited"] else ""
        with st.expander(f"[{c['n']}] {c['doc_name']} · page {c['page']} {marker}", expanded=c["cited"]):
            st.write(c["text"])
            if c["doc_name"] == sample.name and sample.exists():
                st.caption(f"Compare with page {c['page']} in the sample PDF available in the sidebar.")
    with st.expander("Query timings"):
        st.json(data["timings_ms"])
