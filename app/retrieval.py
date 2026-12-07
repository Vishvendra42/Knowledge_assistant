"""Dense, BM25 and hybrid (RRF) retrieval, with optional cross-encoder reranking."""

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from app import db

if TYPE_CHECKING:
    from app.state import AppState

Mode = Literal["dense", "bm25", "hybrid"]


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """A cross-encoder reads (question, chunk) *together*, so it judges relevance far better than
    comparing two independently computed embeddings, but it's too slow to run over the whole corpus.
    Hence: cheap retrievers pick 20 candidates, the cross-encoder orders them."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name, device=device)

    def score(self, query: str, texts: list[str]) -> list[float]:
        scores = self._model.predict([(query, t) for t in texts], show_progress_bar=False)
        return [float(s) for s in scores]


@dataclass
class RetrievedChunk:
    chunk_id: int
    doc_name: str
    page: int
    text: str
    score: float  # score from the last stage that ran: cosine, BM25, RRF, or cross-encoder logit


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    best_dense: float  # highest cosine similarity in the corpus; drives abstention in every mode
    retrieve_ms: float
    rerank_ms: float


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = Σ over rankings of 1 / (k + rank of d), rank starting at 1.

    It uses only ranks, never raw scores, so we don't have to make BM25 scores (unbounded) and
    cosine (-1..1) comparable. A document ranked well by *both* retrievers beats one ranked first
    by only one of them. Larger k flattens the difference between rank 1 and rank 10.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    # Tie-break on id so results are deterministic.
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def retrieve(
    state: "AppState", question: str, mode: Mode = "hybrid", rerank: bool = True, top_k: int = 5
) -> RetrievalResult:
    s = state.settings
    t0 = time.perf_counter()
    query_vec = state.embedder.encode([question])[0]
    # Dense search always runs, even in bm25 mode: abstention needs the best cosine similarity.
    dense = state.index.dense_search(query_vec, s.candidate_k)
    best_dense = dense[0][1] if dense else 0.0

    if mode == "dense":
        ranked = dense
    elif mode == "bm25":
        ranked = state.index.bm25_search(question, s.candidate_k)
    else:
        bm25 = state.index.bm25_search(question, s.candidate_k)
        ranked = rrf_fuse([[i for i, _ in dense], [i for i, _ in bm25]], k=s.rrf_k)
    t1 = time.perf_counter()

    rerank_ms = 0.0
    if rerank and state.reranker is not None and ranked:
        candidates = ranked[: s.candidate_k]
        rows = db.get_chunks(s.db_path, [i for i, _ in candidates])
        ids = [i for i, _ in candidates if i in rows]
        scores = state.reranker.score(question, [rows[i].text for i in ids])
        ranked = sorted(zip(ids, scores, strict=True), key=lambda item: (-item[1], item[0]))
        rerank_ms = (time.perf_counter() - t1) * 1000

    final = ranked[:top_k]
    rows = db.get_chunks(s.db_path, [i for i, _ in final])
    chunks = [
        RetrievedChunk(i, rows[i].doc_name, rows[i].page, rows[i].text, score)
        for i, score in final
        if i in rows  # a chunk can vanish if its document is deleted mid-request
    ]
    return RetrievalResult(chunks, best_dense, (t1 - t0) * 1000, rerank_ms)
