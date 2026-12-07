"""Thin Streamlit client for the API. Contains no RAG logic: everything goes through HTTP."""

import os
import time

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
client = httpx.Client(base_url=API_URL, timeout=120)

st.set_page_config(page_title="RAG Document Q&A", layout="wide")
st.title("📄 RAG Document Q&A")

# ---------- Sidebar: documents ----------
with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded is not None and st.button("Ingest"):
        resp = client.post(
            "/documents", files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")}
        )
        if resp.status_code != 200:
            st.error(resp.text)
        elif resp.json()["duplicate"]:
            st.info(f"Already ingested (doc {resp.json()['doc_id']}).")
        else:
            job_id = resp.json()["job_id"]
            with st.status("Processing…") as status:
                while True:  # poll the job until the background task finishes
                    job = client.get(f"/jobs/{job_id}").json()
                    status.update(label=f"Job {job_id}: {job['status']}")
                    if job["status"] in ("done", "failed"):
                        break
                    time.sleep(1)
            if job["status"] == "done":
                st.success(f"Indexed {job['chunk_count']} chunks.")
            else:
                st.error(f"Failed: {job['error']}")

    st.divider()
    try:
        docs = client.get("/documents").json()
    except httpx.HTTPError:
        st.error(f"API not reachable at {API_URL}")
        docs = []
    for doc in docs:
        col1, col2 = st.columns([4, 1])
        col1.write(f"**{doc['name']}**  \n{doc['chunk_count']} chunks")
        if col2.button("🗑", key=f"del-{doc['id']}", help="Delete"):
            client.delete(f"/documents/{doc['id']}")
            st.rerun()

# ---------- Main: ask ----------
question = st.text_input("Ask a question about your documents")
c1, c2, c3 = st.columns(3)
mode = c1.selectbox("Retrieval mode", ["hybrid", "dense", "bm25"])
rerank = c2.toggle("Cross-encoder rerank", value=True)
top_k = c3.slider("Chunks (top_k)", 1, 10, 5)

if st.button("Ask", type="primary") and question:
    with st.spinner("Thinking…"):
        resp = client.post(
            "/ask", json={"question": question, "mode": mode, "rerank": rerank, "top_k": top_k}
        )
    if resp.status_code != 200:
        st.error(resp.text)
        st.stop()
    data = resp.json()

    badges = []
    badges.append("🟡 abstained" if data["abstained"] else "🟢 answered")
    if not data["abstained"]:
        badges.append("✅ grounded" if data["grounded"] else "⚠️ not grounded (no valid citations)")
    badges.append(f"provider: `{data['provider']}`")
    st.markdown(" · ".join(badges))
    st.subheader("Answer")
    st.write(data["answer"])

    t = data["timings_ms"]
    m = st.columns(4)
    for col, key in zip(m, ["retrieve", "rerank", "generate", "total"], strict=True):
        col.metric(f"{key} (ms)", f"{t[key]:.0f}")

    st.subheader("Sources")
    for c in data["citations"]:
        marker = "★ cited" if c["cited"] else ""
        with st.expander(f"[{c['n']}] {c['doc_name']} — page {c['page']} — score {c['score']:.3f} {marker}"):
            st.write(c["text"])
