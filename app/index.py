"""In-memory search indexes: FAISS for dense vectors, BM25 for keywords. Both are caches of SQLite."""

import threading
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.chunking import tokenize


class SearchIndex:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        # One re-entrant lock guards both indexes. Writers (ingest/delete) hold it across
        # "write SQLite + update index" so the two can never disagree; RLock lets the methods
        # below take it again inside that block. Searches take it too: FAISS is not safe for
        # concurrent add + search, and searches are milliseconds, so contention is negligible here.
        self.lock = threading.RLock()
        self._faiss = self._empty_faiss()
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[int] = []
        self._bm25_tokens: list[list[str]] = []

    def _empty_faiss(self) -> faiss.IndexIDMap:
        # IndexFlatIP = exact (brute-force) inner-product search. Our vectors are L2-normalized,
        # and for unit vectors a·b = cos(a, b), so the scores it returns ARE cosine similarities.
        # IndexIDMap lets us store SQLite chunk ids directly, so a search returns chunk ids, not row offsets.
        return faiss.IndexIDMap(faiss.IndexFlatIP(self.dim))

    @property
    def size(self) -> int:
        return int(self._faiss.ntotal)

    def add(self, ids: list[int], vectors: np.ndarray, texts: list[str]) -> None:
        with self.lock:
            if ids:
                self._faiss.add_with_ids(
                    np.ascontiguousarray(vectors, dtype=np.float32), np.asarray(ids, dtype=np.int64)
                )
            self._bm25_ids.extend(ids)
            self._bm25_tokens.extend(tokenize(t) for t in texts)
            self._refresh_bm25()

    def rebuild(self, ids: list[int], vectors: np.ndarray, texts: list[str]) -> None:
        with self.lock:
            self._faiss = self._empty_faiss()
            self._bm25_ids, self._bm25_tokens = [], []
            self.add(ids, vectors, texts)

    def _refresh_bm25(self) -> None:
        # rank_bm25 can't add documents incrementally (IDF depends on the whole corpus), so we
        # rebuild it. Tokens are cached, so this is a cheap pass over a few thousand short lists.
        self._bm25 = BM25Okapi(self._bm25_tokens) if self._bm25_tokens else None

    def dense_search(self, query_vector: np.ndarray, n: int) -> list[tuple[int, float]]:
        with self.lock:
            if self.size == 0:
                return []
            scores, ids = self._faiss.search(query_vector.reshape(1, -1).astype(np.float32), n)
        # FAISS pads with id -1 when fewer than n vectors exist.
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i != -1]

    def bm25_search(self, query: str, n: int) -> list[tuple[int, float]]:
        with self.lock:
            if self._bm25 is None:
                return []
            scores = self._bm25.get_scores(tokenize(query))
            top = np.argsort(-scores, kind="stable")[:n]  # stable sort -> deterministic tie order
            return [(self._bm25_ids[i], float(scores[i])) for i in top]

    def save(self, path: Path) -> None:
        with self.lock:
            tmp = path.with_suffix(".tmp")
            faiss.write_index(self._faiss, str(tmp))
            tmp.replace(path)  # atomic rename: a crash mid-write never leaves a corrupt index file

    def load_faiss(self, path: Path) -> None:
        with self.lock:
            self._faiss = faiss.read_index(str(path))

    def set_bm25_corpus(self, ids: list[int], texts: list[str]) -> None:
        with self.lock:
            self._bm25_ids = list(ids)
            self._bm25_tokens = [tokenize(t) for t in texts]
            self._refresh_bm25()
