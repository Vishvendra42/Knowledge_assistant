# Knowledge Assistant

[Open the live browser demo](https://vishvendra42.github.io/Knowledge_assistant/) or double-click
`Start Interview Demo.cmd` on Windows for the full local app. The launcher starts FastAPI and
Streamlit, indexes the three-page field guide and opens the app. A fresh checkout needs Python 3.11
or uv and an internet connection on first launch to install packages and download the models.

Select **Try the sample question** in the local app, or **Run search** in the browser demo.
The backup battery runs for **18 hours**. Open the citation on **page 2** to verify it.
Then ask **Which planets have rings?** to see how the assistant handles missing evidence.

The browser demo searches the sample or an uploaded PDF on your device. Open **Search settings**
to choose hybrid rank fusion, dense MiniLM retrieval, or BM25 keyword search. The optional MS MARCO
cross-encoder reranks up to 20 candidates. Top K selects up to 10 passages to display with scores and
page links. The default BM25 search and PDF reader run without third-party downloads. Pages without a text layer use bundled Tesseract English OCR. Neural models download on first use and run in a browser worker. The full local app
also supports scanned-page OCR and a persistent document library.

Upload PDFs, ask questions, get answers that cite the page they came from, or an honest
*"I don't know"*. The RAG pipeline is hand-written in ~1,000 lines of Python (no LangChain):
**BM25 + FAISS** hybrid retrieval with **Reciprocal Rank Fusion**, **cross-encoder reranking**,
a calibrated **abstention threshold** and **citation validation**, plus an offline evaluation harness.

```mermaid
flowchart LR
    PDF --> C[sentence-aware chunks] --> E[MiniLM embeddings] --> S[(SQLite)]
    E --> F[FAISS] & B[BM25]
    Q[question] --> F & B --> R[RRF fusion] --> X[cross-encoder rerank]
    X --> A{similar enough?}
    A -->|no| IDK["I don't know"]
    A -->|yes| L[LLM or extractive fallback] --> V[validated citations]
```

## Results

4 PDFs (178 chunks), 62 questions (41 answerable, 21 unanswerable). Full report:
[`results/eval_report.md`](results/eval_report.md); how the questions were built:
[`eval/QUESTIONS_PROVENANCE.md`](eval/QUESTIONS_PROVENANCE.md).

| Retrieval | Recall@1 | Recall@5 | MRR@10 |
|---|---|---|---|
| dense (FAISS) | 0.610 | 0.878 | 0.724 |
| BM25 | 0.780 | 0.951 | 0.846 |
| hybrid (RRF) | 0.683 | 0.951 | 0.799 |
| **hybrid + rerank** | **0.805** | **0.976** | **0.882** |

- **Abstention:** threshold 0.65 keeps false answers on unanswerable questions at 4.8%, but
  answers only 54% of answerable ones. A similarity gate struggles on a single-topic corpus.
- **Latency** (CPU, p50): 460 ms total. Retrieval takes 3.4 ms; reranking takes ~99% of the time.
- **Caveat:** questions were LLM-drafted from chunks, which favours BM25's keyword matching.

## Quickstart

```bash
make install && make run     # API on :8000 (docs at /docs)
make ui                      # Streamlit UI on :8501
make test                    # local tests, no model downloads
# or: docker compose up --build
```

Choose a PDF in the app. Indexing starts automatically. Wait for **Ready to search** before
asking a question. Pages without text are read locally with RapidOCR, so scanned books can
take a few minutes. If indexing fails, upload the file again to retry.

After the first model download, the app can run offline. For generated answers, set `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` in
`.env` (any OpenAI-compatible provider; see `.env.example`).

```bash
curl -F "file=@notes.pdf" localhost:8000/documents   # {"doc_id":1,"job_id":1,"duplicate":false}
curl localhost:8000/jobs/1                           # {"status":"done","chunk_count":70,...}
curl localhost:8000/ask -H 'content-type: application/json' -d '{"question":"How is K chosen in KNN?"}'
```

## Evaluate on your own PDFs

PDFs aren't included (third-party copyright). Put yours in `data/corpus/`, then:

```bash
make questions   # drafts question + evidence-quote pairs → review them, add unanswerable ones
make eval        # writes results/eval_report.md and recommends ABSTAIN_THRESHOLD
```

## Design choices

- **Hybrid + RRF:** BM25 catches exact terms, dense search catches paraphrases. RRF fuses them by
  rank, so their incompatible score scales never have to be made comparable.
- **Cosine via normalized inner product:** gives a bounded score, which a single abstention
  threshold needs.
- **SQLite as source of truth:** FAISS and BM25 are rebuilt from it on delete. That takes well
  under a second at this scale.
- **BackgroundTasks + jobs table, not Celery:** one process doesn't need a broker. Jobs orphaned
  by a restart are marked failed.
- **Extractive fallback:** offline by default, and still returns a cited answer when the LLM is down.

Module-by-module walkthrough and design Q&A: [`LEARNING.md`](LEARNING.md).
