"""The single `AppState` object: models, indexes and config, created once at startup.

It lives in its own module (not main.py) so ingest/retrieval/answer can type-hint it without
importing FastAPI or creating circular imports.
"""

from dataclasses import dataclass

from app import db
from app.config import Settings
from app.embeddings import Embedder, SentenceTransformerEmbedder
from app.index import SearchIndex
from app.llm import LLMProvider, OpenAICompatibleProvider
from app.retrieval import CrossEncoderReranker, Reranker


@dataclass
class AppState:
    settings: Settings
    embedder: Embedder
    reranker: Reranker | None
    index: SearchIndex
    llm: LLMProvider | None  # None -> extractive answers only


def build_state(
    settings: Settings, embedder: Embedder | None = None, reranker: Reranker | None = None
) -> AppState:
    """Tests pass fake models in; production lets this load the real ones (dependency injection)."""
    db.init_db(settings.db_path)
    embedder = embedder or SentenceTransformerEmbedder(
        settings.embed_model, settings.device, settings.embed_batch_size
    )
    reranker = reranker or CrossEncoderReranker(settings.rerank_model, settings.device)
    llm = OpenAICompatibleProvider.from_settings(settings) if settings.llm_enabled else None
    state = AppState(settings, embedder, reranker, SearchIndex(embedder.dim), llm)
    load_or_rebuild_index(state)
    return state


def load_or_rebuild_index(state: AppState) -> None:
    s = state.settings
    ids, vectors, texts = db.load_all_chunks(s.db_path, state.embedder.dim)
    # BM25 is cheap to build from text, so it's never persisted.
    state.index.set_bm25_corpus(ids, texts)
    # Trust the saved FAISS file only if it matches SQLite (a crash between the SQLite commit and
    # the index save could leave it stale). Otherwise rebuild from the embeddings in SQLite.
    if s.faiss_path.exists():
        state.index.load_faiss(s.faiss_path)
        if state.index.size == len(ids):
            return
    rebuild_index(state)


def rebuild_index(state: AppState) -> None:
    """Rebuild both indexes from SQLite and persist FAISS.

    Called after deletes. IndexFlatIP can't remove vectors cheaply, but rebuilding is just a matrix
    copy: ~10k chunks x 384 floats = 15 MB, done in well under a second. At ~1M chunks we'd stop
    doing this: use an index that supports removal (faiss IndexIDMap2 + remove_ids, or a vector DB),
    soft-delete with a tombstone filter at query time, and rebuild offline on a schedule.
    """
    s = state.settings
    with state.index.lock:
        ids, vectors, texts = db.load_all_chunks(s.db_path, state.embedder.dim)
        state.index.rebuild(ids, vectors, texts)
        state.index.save(s.faiss_path)
