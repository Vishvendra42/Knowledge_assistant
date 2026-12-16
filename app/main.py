"""FastAPI app: routes and startup. All logic lives in the other modules; this file is wiring."""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Request, UploadFile

from app import db
from app.answer import answer_question
from app.config import Settings
from app.ingest import process_document, register_upload, remove_document
from app.schemas import AskRequest, AskResponse, DocumentOut, JobResponse, UploadResponse
from app.state import AppState, build_state

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(state_factory: Callable[[], AppState] | None = None) -> FastAPI:
    """Tests pass a factory that builds AppState with fake models; production uses real ones."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load models and indexes once, before serving traffic, not on the first request.
        app.state.app_state = state_factory() if state_factory else build_state(Settings())
        yield

    app = FastAPI(title="RAG Document Q&A", version="1.0.0", lifespan=lifespan)

    def get_state(request: Request) -> AppState:
        return request.app.state.app_state

    State = Annotated[AppState, Depends(get_state)]  # inject AppState into any route that declares it

    # Routes are plain `def`, not `async def`: FastAPI runs them in a thread pool, so CPU-bound work
    # (embedding the question, reranking) doesn't block the event loop for other requests.

    @app.get("/health")
    def health(state: State) -> dict:
        return {"status": "ok", "chunks": state.index.size, "llm": state.settings.llm_enabled}

    @app.post("/documents", response_model=UploadResponse)
    def upload_document(
        background: BackgroundTasks, file: Annotated[UploadFile, File()], state: State
    ) -> UploadResponse:
        data = file.file.read(state.settings.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > state.settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"file larger than {state.settings.max_upload_mb} MB")
        if not data.startswith(b"%PDF"):  # check magic bytes; the client-sent content-type can lie
            raise HTTPException(400, "file is not a PDF")
        doc_id, job_id, duplicate = register_upload(state, file.filename or "upload.pdf", data)
        if job_id is not None:
            background.add_task(process_document, state, doc_id, job_id, data)
        return UploadResponse(doc_id=doc_id, job_id=job_id, duplicate=duplicate)

    @app.get("/documents", response_model=list[DocumentOut])
    def list_documents(state: State) -> list[dict]:
        return db.list_documents(state.settings.db_path)

    @app.delete("/documents/{doc_id}")
    def delete_document(doc_id: int, state: State) -> dict:
        if not remove_document(state, doc_id):
            raise HTTPException(404, "document not found")
        return {"deleted": doc_id}

    @app.get("/jobs/{job_id}", response_model=JobResponse)
    def get_job(job_id: int, state: State) -> JobResponse:
        job = db.get_job(state.settings.db_path, job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return JobResponse(
            job_id=job["id"],
            doc_id=job["doc_id"],
            status=job["status"],
            error=job["error"],
            chunk_count=job["chunk_count"],
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, state: State) -> AskResponse:
        if state.index.size == 0:
            raise HTTPException(
                409, "No searchable documents yet. Upload a PDF and wait for indexing to finish."
            )
        return answer_question(state, req.question, top_k=req.top_k, mode=req.mode, rerank=req.rerank)

    return app


app = create_app()
