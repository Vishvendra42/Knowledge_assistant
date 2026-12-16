from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest

from tests.conftest import make_pdf


def test_upload_indexes_once_and_waits_for_ready_document(monkeypatch) -> None:
    docs = []
    uploads = []

    def send(self, request, **kwargs):
        assert request.url.path == "/documents"
        if request.method == "POST":
            uploads.append(request.read())
            docs.append({"id": 1, "name": "notes.pdf", "chunk_count": 0, "status": "processing"})
            return httpx.Response(200, json={"doc_id": 1, "job_id": 1, "duplicate": False}, request=request)
        if request.method == "DELETE":
            docs.clear()
        return httpx.Response(200, json=docs, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "ui" / "streamlit_app.py")).run()

    def ask_disabled():
        assert not app.exception
        return next(button.disabled for button in app.button if button.label == "Ask")

    assert ask_disabled()
    pdf = make_pdf(["The library closes at noon."])
    app.file_uploader[0].upload("notes.pdf", pdf, "application/pdf").run()
    assert ask_disabled() and len(uploads) == 1 and pdf in uploads[0]
    assert "Indexing" in app.info[0].value
    docs[0].update(status="failed", error="No readable text")
    app.run()
    assert ask_disabled() and "No readable text" in app.error[0].value
    docs[0].update(status="done", chunk_count=1, error=None)
    app.run()
    assert not ask_disabled() and "notes.pdf" in app.caption[0].value
    assert len(uploads) == 1
