"""SQLite schema and small query helpers. SQLite is the source of truth; FAISS/BM25 are rebuildable caches."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    sha256     TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chunks (
    id        INTEGER PRIMARY KEY,
    doc_id    INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page      INTEGER NOT NULL,
    text      TEXT NOT NULL,
    embedding BLOB NOT NULL          -- float32 bytes, L2-normalized
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS jobs (
    id          INTEGER PRIMARY KEY,
    doc_id      INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    status      TEXT NOT NULL CHECK (status IN ('queued', 'processing', 'done', 'failed')),
    error       TEXT,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    updated_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


@dataclass(frozen=True)
class ChunkRow:
    id: int
    doc_id: int
    doc_name: str
    page: int
    text: str


@contextmanager
def connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    # A fresh connection per operation: sqlite3 connections must not be shared across threads,
    # and background ingestion runs in a worker thread. Opening one costs microseconds.
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")  # off by default in SQLite; needed for ON DELETE CASCADE
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with connect(db_path) as conn:
        # WAL lets the API read while a background job is writing.
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)
        # BackgroundTasks live in process memory, so a restart silently drops in-flight jobs.
        # Mark them failed instead of leaving them "processing" forever.
        conn.execute(
            "UPDATE jobs SET status = 'failed', error = 'interrupted by server restart' "
            "WHERE status IN ('queued', 'processing')"
        )


def find_document_by_hash(db_path: Path, sha256: str) -> int | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT id FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
    return row["id"] if row else None


def create_document_and_job(db_path: Path, name: str, sha256: str) -> tuple[int, int]:
    """Raises sqlite3.IntegrityError if the hash already exists (e.g. two concurrent uploads)."""
    with connect(db_path) as conn:
        doc_id = conn.execute("INSERT INTO documents (name, sha256) VALUES (?, ?)", (name, sha256)).lastrowid
        job_id = conn.execute("INSERT INTO jobs (doc_id, status) VALUES (?, 'queued')", (doc_id,)).lastrowid
    assert doc_id is not None and job_id is not None
    return doc_id, job_id


def retry_failed_job(db_path: Path, doc_id: int) -> int | None:
    """Claim a failed upload once, even if two users retry the same PDF concurrently."""
    with connect(db_path) as conn:
        row = conn.execute(
            "UPDATE jobs SET status = 'queued', error = NULL, updated_at = CURRENT_TIMESTAMP "
            "WHERE doc_id = ? AND status = 'failed' AND NOT EXISTS "
            "(SELECT 1 FROM chunks WHERE doc_id = ?) RETURNING id",
            (doc_id, doc_id),
        ).fetchone()
    return row["id"] if row else None


def set_job_status(
    db_path: Path, job_id: int, status: str, error: str | None = None, chunk_count: int = 0
) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE jobs SET status = ?, error = ?, chunk_count = ?, updated_at = CURRENT_TIMESTAMP "
            "WHERE id = ?",
            (status, error, chunk_count, job_id),
        )


def get_job(db_path: Path, job_id: int) -> dict | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return dict(row) if row else None


def list_documents(db_path: Path) -> list[dict]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT d.id, d.name, d.created_at, j.status, j.error, COUNT(c.id) AS chunk_count "
            "FROM documents d LEFT JOIN chunks c ON c.doc_id = d.id "
            "JOIN jobs j ON j.doc_id = d.id "
            "GROUP BY d.id ORDER BY d.id"
        ).fetchall()
    return [dict(r) for r in rows]


def delete_document(db_path: Path, doc_id: int) -> bool:
    with connect(db_path) as conn:
        deleted = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,)).rowcount
    return deleted > 0


def insert_chunks(
    conn: sqlite3.Connection, doc_id: int, pages: list[int], texts: list[str], vectors: np.ndarray
) -> list[int]:
    """Takes a connection so the caller controls the transaction (and the index lock around it)."""
    ids = []
    for page, text, vec in zip(pages, texts, vectors, strict=True):
        cur = conn.execute(
            "INSERT INTO chunks (doc_id, page, text, embedding) VALUES (?, ?, ?, ?)",
            (doc_id, page, text, vec.astype(np.float32).tobytes()),
        )
        assert cur.lastrowid is not None
        ids.append(cur.lastrowid)
    return ids


def load_all_chunks(db_path: Path, dim: int) -> tuple[list[int], np.ndarray, list[str]]:
    """Everything needed to rebuild FAISS and BM25: ids, an (n, dim) float32 matrix, texts."""
    with connect(db_path) as conn:
        rows = conn.execute("SELECT id, text, embedding FROM chunks ORDER BY id").fetchall()
    ids = [r["id"] for r in rows]
    texts = [r["text"] for r in rows]
    if not rows:
        return ids, np.zeros((0, dim), dtype=np.float32), texts
    vectors = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    return ids, vectors, texts


def get_chunks(db_path: Path, ids: list[int]) -> dict[int, ChunkRow]:
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT c.id, c.doc_id, d.name AS doc_name, c.page, c.text "
            f"FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE c.id IN ({placeholders})",
            ids,
        ).fetchall()
    return {r["id"]: ChunkRow(**dict(r)) for r in rows}
