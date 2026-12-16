# LEARNING.md: study guide for this codebase

Read this with the code open. Suggested order: **config → db → chunking → embeddings → index →
retrieval → llm → answer → ingest → state → main → eval**. Each module is under ~130 lines.

---

## Part 1: module by module

### `app/config.py`: settings
One `Settings` class ([config.py](app/config.py)) built on `pydantic-settings`. Every field can
be overridden by an environment variable of the same name in UPPER_CASE (or a line in `.env`), e.g.
`ABSTAIN_THRESHOLD=0.4`. Pydantic validates types, so `CHUNK_CHARS=abc` fails at startup, not
mid-request. `llm_enabled` is true only when base URL, key and model are all set.

### `app/db.py`: SQLite, the source of truth
- `SCHEMA`: three tables. `documents` (with a `UNIQUE` sha256), `chunks` (text, page, and the
  embedding stored as raw float32 bytes in a BLOB), `jobs` (status + error + chunk_count).
  `ON DELETE CASCADE` means deleting a document deletes its chunks and jobs.
- `connect()`: opens a **new connection per operation**. sqlite3 connections can't be shared
  across threads, and ingestion runs in a worker thread. It also turns on foreign keys (off by
  default in SQLite, so CASCADE wouldn't work without it).
- `init_db()`: creates tables, enables WAL (readers don't block on the writer), and marks jobs
  left `queued`/`processing` by a crash as `failed`.
- `insert_chunks()` takes a connection rather than a path so the *caller* controls the transaction.
- `load_all_chunks()`: reads every embedding back into one `(n, 384)` numpy matrix
  (`np.frombuffer` turns the bytes back into floats). This is what makes rebuilds possible.

### `app/chunking.py`: splitting text
- `split_sentences()`: three regex passes: blank lines → paragraphs, bullet glyphs → items,
  then `_SENTENCE_BOUNDARY` splits after `.`/`!`/`?` *only if the next character is a capital or
  digit* (so "e.g. the" isn't split). `_wrap_long()` breaks absurdly long "sentences" (tables
  with no punctuation) at word boundaries.
- `build_chunks()`: greedy packing: keep adding whole sentences until the next one would push
  past 800 chars, then start a new chunk **seeded with the last sentence of the previous one**
  (the overlap). A fact that straddles a boundary still lands whole in one chunk.
- `chunk_pages()`: chunks each page separately, so every chunk has exactly one page number.
- `tokenize()`: lowercase alphanumeric tokens. Used by BM25 and the extractive answerer.

### `app/embeddings.py`: turning text into vectors
- `Embedder` is a `Protocol` (structural interface): anything with `.dim` and `.encode()` fits.
  That's how tests inject `FakeEmbedder` ([tests/conftest.py](tests/conftest.py)) and never download a model.
- `SentenceTransformerEmbedder.encode()` calls MiniLM with `normalize_embeddings=True`, so
  every vector has length 1. Remember this; Q7 depends on it.

### `app/index.py`: the search indexes
`SearchIndex` holds two in-memory indexes plus one `threading.RLock`.
- **FAISS**: `IndexIDMap(IndexFlatIP)`. *Flat* = brute-force exact search; *IP* = inner product;
  *IDMap* = store our SQLite chunk ids so searches return chunk ids.
- **BM25**: `rank_bm25.BM25Okapi` over tokenized chunks. It can't be updated incrementally,
  so `_refresh_bm25()` rebuilds it from cached tokens.
- `add()`, `rebuild()`, `dense_search()`, `bm25_search()`, `save()` (atomic write via temp file +
  rename), `load_faiss()`, `set_bm25_corpus()`.
- **Why the lock?** FAISS isn't safe for "add while searching". It's an *RLock* (re-entrant) so
  `ingest.process_document` can hold it around "insert into SQLite + add to index", and `add()`
  can still take it again inside.

### `app/retrieval.py`: finding the chunks
- `rrf_fuse()`: Reciprocal Rank Fusion, 5 lines. See the hand-computed example in
  [tests/test_retrieval.py](tests/test_retrieval.py).
- `retrieve()`: embeds the question, **always** runs dense search (abstention needs
  `best_dense`), then picks the ranking for `mode`: dense, BM25, or RRF of both. If `rerank`, it
  fetches the top-20 texts and re-sorts them with the cross-encoder. Returns `RetrievalResult`
  with chunks, `best_dense`, and stage timings.
- `CrossEncoderReranker`: scores (question, chunk) *pairs*. More accurate than comparing two
  separate embeddings, but too slow to run over the whole corpus, so it only sees the top 20.

### `app/llm.py`: generating text
- `LLMProvider` protocol: `generate(prompt) -> str`.
- `OpenAICompatibleProvider.generate()`: POSTs to `{base_url}/chat/completions` with
  temperature 0. Retries **once**, and only for 429/5xx/timeouts; a 401 won't fix itself. Raises
  `LLMError` on failure.
- `ExtractiveProvider.answer()`: no network. Scores each sentence in the top 3 chunks by how
  many (non-stopword) question words it contains, and returns the best 2–3, each followed by its
  `[n]`. It takes chunks rather than a prompt because it must know which chunk each sentence came
  from in order to cite it.

### `app/answer.py`: from chunks to a trustworthy answer
- `should_abstain()`: `best_similarity < threshold`. One line, tested at the boundary.
- `build_prompt()`: numbers chunks `[1]..[k]` and instructs: only these passages, cite, else
  say the exact IDK sentence.
- `validate_citations()`: regex `\[(\d+)\]`; keeps markers in `1..k`, strips the rest, and
  returns the valid ones. No valid citations → `grounded: false`.
- `answer_question()`: the orchestrator: retrieve → abstain? → generate (with fallback in
  `_generate()`) → validate → build the `AskResponse` with timings.

### `app/ingest.py`: the write path
- `register_upload()`: SHA-256 identifies duplicate uploads. A failed job with no indexed chunks
  can be retried by uploading the same PDF again. New files get a document row and a queued job.
  The code catches `IntegrityError` for the race where two identical
  uploads arrive at the same moment (the `UNIQUE` constraint is the real guard).
- `extract_pages()` keeps native PDF text. For pages with no text or just a page number,
  `app/ocr.py` renders each page with PDFium and reads it with the bundled RapidOCR models.
- `process_document()`: **the background job.** extract pages → chunk → embed (outside the
  lock, because it's slow) → under the lock: insert chunks, add to FAISS/BM25, save FAISS → mark done.
  Any exception marks the job `failed` with the message; it never crashes silently.
- `remove_document()`: delete rows, then `rebuild_index()`, all under the lock.
- `ingest_file()`: synchronous version used by the eval scripts.

### `app/state.py`: the one `AppState`
- `AppState`: the only shared mutable object: settings, embedder, reranker, index, llm.
- `build_state()`: dependency injection point: pass fakes in tests, load real models otherwise.
- `load_or_rebuild_index()`: at startup, load FAISS from disk **only if its size matches
  SQLite**; otherwise rebuild. BM25 is always rebuilt from text (cheap).
- `rebuild_index()`: the docstring explains why that's fine now and what changes at 1M chunks.

### `app/main.py`: HTTP wiring only
`create_app()` builds the FastAPI app. The `lifespan` handler creates `AppState` once at startup
and stores it on `app.state`; `get_state()` + `Annotated[..., Depends()]` inject it into routes.
Routes are plain `def` so FastAPI runs them in a thread pool and CPU work doesn't block the event
loop. `upload_document()` checks size and the `%PDF` magic bytes, then `background.add_task(...)`.

### `app/__init__.py`: a macOS gotcha worth knowing
torch and faiss each ship their own OpenMP runtime. On macOS two copies in one process crash
(`OMP: Error #15` / segfault) once both start thread pools. We hit this during the smoke test.
Setting `OMP_NUM_THREADS=1` before either library is imported fixes it. It's a good interview
story about debugging native-library conflicts.

### `eval/`: measuring it
- `generate_questions.py`: samples chunks (seeded), drafts `{question, evidence}`, and rejects
  drafts whose evidence isn't an exact 5–20-word quote.
- `run_eval.py`: `is_relevant()` (the quote rule), `retrieval_metrics()`, `abstention_sweep()`,
  `latency()`, `render_report()`. It always ingests into a fresh temp dir so results reflect the
  current config.

---

## Part 2: interview questions, answered from this codebase

### 1. Walk me through upload → answer.
1. `POST /documents` ([main.py](app/main.py) `upload_document`) reads the bytes, checks size and
   `%PDF`, then calls `register_upload`. It hashes the bytes with SHA-256. An indexed or pending
   file returns its existing ID. An empty failed job is requeued. A new file gets a document and a
   `queued` job and returns `{doc_id, job_id}` **immediately**.
2. FastAPI runs `process_document` after the response is sent: the job goes `processing` →
   pypdf or local OCR extracts text per page → `split_sentences` + `build_chunks` make ~800-char chunks with
   1-sentence overlap → MiniLM embeds them (normalized) → under the lock, chunks + embedding
   bytes go into SQLite, vectors go into FAISS, BM25 is refreshed, and FAISS is saved → job `done`.
3. The UI checks `GET /documents` while indexing. API clients can also poll `GET /jobs/{id}`.
4. `POST /ask` → `answer_question` → `retrieve`: embed the question; FAISS top-20 and BM25
   top-20; fuse with RRF; the cross-encoder reorders the top 20; keep the top 5.
5. If the best cosine similarity < `ABSTAIN_THRESHOLD`, answer "I don't know…" but still return
   the chunks.
6. Otherwise build a numbered prompt → LLM (or extractive; extractive also takes over if the LLM
   fails) → `validate_citations` strips invalid `[n]` → response with citations (doc, page,
   score, text) and per-stage timings.

### 2. Why BM25 + FAISS? A query where each one wins.
They fail differently. Dense vectors capture meaning, but a rare exact token gets blurred into
"something about code". BM25 matches exact tokens and weights rare ones highly (IDF), but has no
idea that "neighbours" relates to "K".

Measured on the included lecture-notes PDF (rank of the correct chunk; lower is better):

| Query | Dense | BM25 | Why |
|---|---|---|---|
| `KNeighborsClassifier` | 4 | **1** | Exact identifier from a code slide; BM25's IDF loves rare tokens |
| "How do I pick the number of neighbours?" | **7** | not in top 10 | Paraphrase: the slide says "Optimal K is chosen using cross-validation", which shares no words with the question |

Hybrid with RRF gets both, because a chunk only needs to rank well in *one* list to survive
fusion, and gets a boost if it ranks well in both. Your `make eval` table tells you whether
hybrid actually beats each alone on your corpus. Quote those numbers, not this argument.

### 3. What do Recall@5 and MRR measure? How was the test set built?
- **Recall@5**: the share of answerable questions where *at least one* relevant chunk is in the
  top 5. It asks "did the LLM even get to see the answer?" If retrieval misses, no prompt can fix it.
- **MRR@10** (Mean Reciprocal Rank): the average of `1/rank` of the first relevant chunk (rank 1 →
  1.0, rank 2 → 0.5, rank 4 → 0.25, not in the top 10 → 0). It rewards putting the answer *first*,
  which matters because LLMs attend most to early context and the extractive answerer only reads
  the top 3.
- **Recall@1**: the strictest version.
- **Test set**: `generate_questions.py` sampled random chunks (seed 0) and drafted a question plus
  an **exact evidence quote**. I hand-checked every draft, deleted bad ones, and wrote ~20
  unanswerable questions myself. A chunk counts as relevant if it contains the normalized quote
  (`is_relevant`). Labels survive re-chunking, so I can compare chunk sizes on the same set.
  Limitations to admit: one annotator, questions drafted from chunks (so they may be easier than
  real users' questions), and a quote split across two chunks matches neither.

### 4. How was the abstention threshold chosen? Raise it / lower it?
`abstention_sweep()` computes, for each question, the **best dense cosine similarity** in the
corpus, then for thresholds 0.20 → 0.70 measures the **answer rate on answerable** questions and
the **false-answer rate on unanswerable** ones. The recommended threshold is the one with the
highest answer rate whose false-answer rate is ≤ 10%. It's a precision/recall trade-off chosen
from data, not guessed.
- **Raise it** → abstain more: fewer hallucinations on out-of-scope questions, but more "I don't
  know" on questions the documents *do* answer (frustrating users).
- **Lower it** → answer more: better coverage, but out-of-scope questions get answered from
  loosely related chunks.
- Caveat: it gates on *retrieval* similarity, not on whether the final answer is correct. A
  better test set grows the unanswerable set and checks answer correctness too.

### 5. What breaks first at 10,000 PDFs, and how would you fix it?
Rough size: 10k PDFs × ~70 chunks ≈ 700k chunks.
1. **Ingest and delete latency first.** Every ingest rebuilds BM25 over *all* chunks in Python,
   and every delete rebuilds FAISS + BM25 from SQLite (≈1 GB of embeddings). Fix: an
   incrementally updated keyword index (Postgres full-text / OpenSearch) and soft deletes with
   tombstones plus periodic compaction.
2. **Memory.** 700k × 384 × 4 bytes ≈ 1 GB for FAISS, plus BM25 tokens. Fix: an approximate
   index (HNSW or IVF-PQ compresses ~10–30×), or pgvector/Qdrant.
3. **Query latency.** Flat search is O(n) per query: at 700k it's ~270M multiply-adds, so an
   estimated ~50–150 ms on one thread (measure it, don't trust this estimate), and it grows linearly. HNSW makes it roughly logarithmic.
4. **Background jobs.** A bulk upload saturates the API process's thread pool and competes with
   queries for CPU; jobs are lost on restart. Fix: a durable queue + separate worker processes.
5. **SQLite's single writer.** Fine for one ingest worker; move to Postgres for several.
How I'd know: load-test with `run_eval.py`'s latency section on a synthetic large corpus and
watch p95.

### 6. Why not LangChain?
- **Understanding.** The point of the project is to show I know what RAG does; every step is a
  function I can explain line by line, and RRF is 5 lines instead of a config flag.
- **Control and debuggability.** Abstention on the raw cosine, citation validation, and exact
  per-stage timing are all trivial here; through framework abstractions each needs digging into
  internals.
- **Surface area.** Fewer dependencies, fewer breaking upgrades, a smaller Docker image.
- **Fair counterpoint:** frameworks are useful for quickly trying many integrations (loaders,
  vector stores). Once you know the fundamentals, using one deliberately is fine. This pipeline
  is small enough that a framework would add more code to learn than it removes.

### 7. L2 distance vs cosine similarity for normalized vectors
For any vectors: `‖a − b‖² = ‖a‖² + ‖b‖² − 2·a·b`.
If both are normalized (`‖a‖ = ‖b‖ = 1`), this becomes **`‖a − b‖² = 2 − 2·cos(a, b)`**, because
for unit vectors `a·b = cos(a,b)`. So:
- Ranking by smallest L2 distance gives **exactly the same order** as ranking by largest cosine.
- You can convert: `cos = 1 − L2²/2`. Cosine 1 ↔ distance 0; cosine 0 ↔ distance √2.
- This project normalizes at embedding time (`normalize_embeddings=True`) and uses
  `IndexFlatIP`, so FAISS's score *is* the cosine similarity: bounded in [-1, 1] and readable
  enough to use as an abstention threshold. (The previous version of this project used
  `IndexFlatL2` on *un*normalized vectors, so its distances had no fixed scale and the 0.8
  threshold had no principled meaning.)
