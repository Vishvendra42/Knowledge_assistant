"""PDF -> pages -> sentence-aware chunks -> embeddings -> SQLite + indexes."""

import hashlib
import io
import logging
import sqlite3
from pathlib import Path

from pypdf import PdfReader

from app import db
from app.chunking import chunk_pages
from app.state import AppState, rebuild_index

log = logging.getLogger(__name__)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_pages(data: bytes) -> list[tuple[int, str]]:
    """Keep native text and OCR only missing pages, preserving 1-based PDF citations."""
    reader = PdfReader(io.BytesIO(data))
    pages = [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]
    missing = [i for i, text in pages if not text.strip() or text.strip().isdigit()]
    if not missing:
        return pages
    from app.ocr import read_scans

    scans = read_scans(data, missing)
    return [(i, scans.get(i, text)) for i, text in pages]


def register_upload(state: AppState, name: str, data: bytes) -> tuple[int, int | None, bool]:
    """Create the document + queued job, or detect a duplicate. Returns (doc_id, job_id, duplicate).

    Dedup is by content hash, not filename: the same PDF renamed is still a duplicate, and two
    different files both called 'notes.pdf' are not.
    """
    digest = sha256_bytes(data)
    existing = db.find_document_by_hash(state.settings.db_path, digest)
    if existing is not None:
        retry = db.retry_failed_job(state.settings.db_path, existing)
        return existing, retry, retry is None
    try:
        doc_id, job_id = db.create_document_and_job(state.settings.db_path, name, digest)
    except sqlite3.IntegrityError:
        # Lost a race with a concurrent upload of the same file; the UNIQUE constraint caught it.
        existing = db.find_document_by_hash(state.settings.db_path, digest)
        assert existing is not None
        return existing, None, True
    return doc_id, job_id, False


def process_document(state: AppState, doc_id: int, job_id: int, data: bytes) -> None:
    """The background job. Never raises: any error is recorded on the job row instead."""
    s = state.settings
    db.set_job_status(s.db_path, job_id, "processing")
    try:
        chunks = chunk_pages(extract_pages(data), s.chunk_chars, s.chunk_overlap_sentences)
        if not chunks:
            raise ValueError("No readable text found, even with OCR. Try a clearer or searchable PDF.")
        pages = [p for p, _ in chunks]
        texts = [t for _, t in chunks]
        # Embedding is the slow part (seconds), so it runs *outside* the lock: searches keep working.
        vectors = state.embedder.encode(texts)
        with state.index.lock:
            with db.connect(s.db_path) as conn:
                ids = db.insert_chunks(conn, doc_id, pages, texts, vectors)
            state.index.add(ids, vectors, texts)
            state.index.save(s.faiss_path)
        db.set_job_status(s.db_path, job_id, "done", chunk_count=len(ids))
    except Exception as e:  # noqa: BLE001 - a background job must record failures, not crash silently
        log.exception("ingestion failed for doc %s", doc_id)
        db.set_job_status(s.db_path, job_id, "failed", error=f"{type(e).__name__}: {e}")


def remove_document(state: AppState, doc_id: int) -> bool:
    with state.index.lock:
        deleted = db.delete_document(state.settings.db_path, doc_id)
        if deleted:
            rebuild_index(state)
    return deleted


def ingest_file(state: AppState, path: Path) -> int:
    """Synchronous ingest for scripts (eval). Returns doc_id; raises if processing failed."""
    data = path.read_bytes()
    doc_id, job_id, duplicate = register_upload(state, path.name, data)
    if not duplicate:
        assert job_id is not None
        process_document(state, doc_id, job_id, data)
        job = db.get_job(state.settings.db_path, job_id)
        if job and job["status"] == "failed":
            raise RuntimeError(f"{path.name}: {job['error']}")
    return doc_id
