from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import LLMError
from app.main import create_app
from app.state import build_state
from tests.conftest import FakeEmbedder, FakeReranker, make_pdf

PDF = make_pdf(
    [
        "The Eiffel Tower is in Paris. It was completed in 1889.",
        "Mount Fuji is the tallest mountain in Japan.",
    ]
)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    app = create_app(lambda: build_state(settings, embedder=FakeEmbedder(), reranker=FakeReranker()))
    with TestClient(app) as c:  # `with` runs the lifespan (startup) handler
        yield c


def _upload(client: TestClient, data: bytes = PDF, name: str = "facts.pdf") -> dict:
    resp = client.post("/documents", files={"file": (name, data, "application/pdf")})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_happy_path_upload_job_ask(client: TestClient) -> None:
    up = _upload(client)
    assert up["duplicate"] is False
    # TestClient runs BackgroundTasks before returning, so the job is already finished.
    job = client.get(f"/jobs/{up['job_id']}").json()
    assert job["status"] == "done" and job["chunk_count"] == 2

    resp = client.post("/ask", json={"question": "When was the Eiffel Tower completed?"}).json()
    assert resp["abstained"] is False
    assert resp["grounded"] is True
    assert resp["provider"] == "extractive"
    assert "[1]" in resp["answer"]
    assert resp["citations"][0]["page"] == 1
    assert resp["citations"][0]["doc_name"] == "facts.pdf"
    assert set(resp["timings_ms"]) == {"retrieve", "rerank", "generate", "total"}


def test_duplicate_upload_is_detected_by_hash(client: TestClient) -> None:
    first = _upload(client)
    second = _upload(client, name="renamed.pdf")  # same bytes, different name
    assert second == {"doc_id": first["doc_id"], "job_id": None, "duplicate": True}
    assert len(client.get("/documents").json()) == 1


def test_unrelated_question_abstains_but_returns_chunks(client: TestClient) -> None:
    _upload(client)
    resp = client.post("/ask", json={"question": "zebra xylophone quokka"}).json()
    assert resp["abstained"] is True
    assert resp["answer"] == "I don't know based on the uploaded documents."
    assert len(resp["citations"]) > 0  # still shown for transparency


def test_delete_rebuilds_index(client: TestClient) -> None:
    up = _upload(client)
    assert client.get("/health").json()["chunks"] == 2
    assert client.delete(f"/documents/{up['doc_id']}").status_code == 200
    assert client.get("/health").json()["chunks"] == 0
    assert client.delete(f"/documents/{up['doc_id']}").status_code == 404


def test_rejects_non_pdf(client: TestClient) -> None:
    resp = client.post("/documents", files={"file": ("x.pdf", b"hello", "application/pdf")})
    assert resp.status_code == 400


def test_failed_job_records_error(client: TestClient) -> None:
    up = _upload(client, data=b"%PDF-1.4 this is not really a pdf")
    job = client.get(f"/jobs/{up['job_id']}").json()
    assert job["status"] == "failed" and job["error"]


def test_no_searchable_pages_gives_actionable_error(client: TestClient) -> None:
    resp = client.post("/ask", json={"question": "What is the capital?"})
    assert resp.status_code == 409
    assert "Upload a PDF" in resp.json()["detail"]


def test_mixed_pdf_retries_failed_ocr_without_duplicating_pages(client: TestClient, monkeypatch) -> None:
    pdf = make_pdf(["The library is closed on Sundays.", ""])
    calls = []

    def scan(data, pages):
        assert data == pdf and pages == [2]
        calls.append(pages)
        if len(calls) == 1:
            raise RuntimeError("OCR unavailable")
        return {2: "Mount Fuji is in Japan."}

    monkeypatch.setattr("app.ocr.read_scans", scan)
    first = _upload(client, pdf)
    failed = client.get("/documents").json()[0]
    assert failed["status"] == "failed" and "OCR unavailable" in failed["error"]
    retry = _upload(client, pdf)
    assert not retry["duplicate"] and retry["doc_id"] == first["doc_id"]
    assert _upload(client, pdf)["duplicate"]
    docs = client.get("/documents").json()
    assert len(docs) == 1 and docs[0]["status"] == "done" and docs[0]["chunk_count"] == 2
    assert docs[0]["error"] is None and len(calls) == 2
    answer = client.post("/ask", json={"question": "Where is Mount Fuji?"}).json()
    assert answer["grounded"] and answer["citations"][0]["page"] == 2


def test_llm_failure_falls_back_to_extractive(client: TestClient) -> None:
    class BrokenLLM:
        name = "openai-compatible"

        def generate(self, prompt: str) -> str:
            raise LLMError("timeout")

    client.app.state.app_state.llm = BrokenLLM()  # type: ignore[attr-defined]
    _upload(client)
    resp = client.post("/ask", json={"question": "tallest mountain in Japan"}).json()
    assert resp["provider"] == "extractive-fallback"
    assert resp["grounded"] is True


def test_index_survives_restart(settings: Settings) -> None:
    def factory():
        return build_state(settings, embedder=FakeEmbedder(), reranker=FakeReranker())

    with TestClient(create_app(factory)) as c:
        _upload(c)
    assert settings.faiss_path.exists()
    with TestClient(create_app(factory)) as c:  # "restart": loads FAISS from disk, BM25 from SQLite
        assert c.get("/health").json()["chunks"] == 2
        assert c.post("/ask", json={"question": "Mount Fuji", "mode": "bm25"}).json()["citations"]
