"""Pydantic request/response models: the API contract, validated at the edge."""

from typing import Literal

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    doc_id: int
    job_id: int | None  # None when the file was a duplicate and no job was created
    duplicate: bool


class JobResponse(BaseModel):
    job_id: int
    doc_id: int
    status: Literal["queued", "processing", "done", "failed"]
    error: str | None
    chunk_count: int


class DocumentOut(BaseModel):
    id: int
    name: str
    created_at: str
    chunk_count: int
    status: Literal["queued", "processing", "done", "failed"]
    error: str | None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    rerank: bool = True


class Citation(BaseModel):
    n: int  # the [n] marker used in the prompt and answer
    doc_name: str
    page: int
    score: float
    text: str
    cited: bool  # did the answer actually reference this chunk?


class Timings(BaseModel):
    retrieve: float
    rerank: float
    generate: float
    total: float


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    grounded: bool
    provider: str  # "openai-compatible" | "extractive" | "extractive-fallback" | "none" (abstained)
    citations: list[Citation]
    timings_ms: Timings
