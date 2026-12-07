"""Helpers shared by the eval scripts: build a fresh pipeline over a PDF folder, seeding, versions."""

import platform
import random
from importlib.metadata import version
from pathlib import Path

import numpy as np

from app.config import Settings
from app.ingest import ingest_file
from app.state import AppState, build_state


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)


def normalize(text: str) -> str:
    """Lowercase + collapse whitespace. Used by the relevance rule so PDF line breaks don't matter."""
    return " ".join(text.lower().split())


def build_eval_state(pdf_dir: Path, data_dir: Path, use_llm: bool = False) -> AppState:
    """Ingest every PDF in pdf_dir into a *fresh* data_dir, so the report always reflects the
    current chunking/embedding config rather than whatever happened to be in the app's database."""
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {pdf_dir}/. Put your corpus there first.")
    overrides: dict = {"data_dir": data_dir}
    if not use_llm:
        overrides["llm_api_key"] = ""  # offline + reproducible by default
    state = build_state(Settings(**overrides))
    for pdf in pdfs:
        print(f"  ingesting {pdf.name}")
        try:
            ingest_file(state, pdf)
        except RuntimeError as e:
            # One unreadable PDF (e.g. a scan with no text layer) shouldn't abort the whole eval.
            print(f"  WARNING skipped {e}")
    return state


def library_versions() -> dict[str, str]:
    libs = ["numpy", "faiss-cpu", "torch", "sentence-transformers", "transformers", "rank-bm25", "pypdf"]
    return {"python": platform.python_version(), **{lib: version(lib) for lib in libs}}
