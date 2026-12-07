"""All tunable settings in one place, read from environment variables or `.env`."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Storage
    data_dir: Path = Path("data")
    max_upload_mb: int = 25

    # Models. CPU keeps results identical across laptops/CI (GPU/MPS kernels can differ slightly).
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device: str = "cpu"
    embed_batch_size: int = 32

    # Chunking
    chunk_chars: int = 800
    chunk_overlap_sentences: int = 1

    # Retrieval
    candidate_k: int = 20  # how many results each retriever contributes before fusion/rerank
    rrf_k: int = 60  # the constant from the original RRF paper; damps the weight of rank 1 vs rank 2

    # Answering. Placeholder default: run `make eval` and paste the recommended value into .env.
    abstain_threshold: float = 0.35

    # LLM (any OpenAI-compatible endpoint). Leave the key empty to use the offline extractive answerer.
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_s: float = 30.0

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def faiss_path(self) -> Path:
        return self.data_dir / "faiss.index"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key and self.llm_base_url and self.llm_model)
