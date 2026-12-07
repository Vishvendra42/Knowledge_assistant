"""Embedding model wrapper. Everything else depends on the `Embedder` protocol, so tests can inject a fake."""

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 matrix whose rows have L2 norm 1."""
        ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32) -> None:
        # Imported here, not at module top, so tests (which use a fake) never pay torch's import cost.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device)
        self._batch_size = batch_size
        dim = self._model.get_embedding_dimension()
        assert dim is not None
        self.dim: int = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        # normalize_embeddings=True is what lets FAISS inner product act as cosine similarity.
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32).reshape(len(texts), self.dim)
