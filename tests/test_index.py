from pathlib import Path

from app.index import SearchIndex
from tests.conftest import FakeEmbedder

TEXTS = ["cats purr and sleep", "dogs bark loudly", "faiss does vector search"]


def _index() -> tuple[SearchIndex, FakeEmbedder]:
    emb = FakeEmbedder()
    idx = SearchIndex(emb.dim)
    idx.add([10, 20, 30], emb.encode(TEXTS), TEXTS)
    return idx, emb


def test_dense_returns_chunk_ids_and_cosine() -> None:
    idx, emb = _index()
    hits = idx.dense_search(emb.encode(["dogs bark loudly"])[0], 3)
    assert hits[0][0] == 20
    assert abs(hits[0][1] - 1.0) < 1e-5  # identical normalized vectors -> cosine 1


def test_bm25_finds_keyword() -> None:
    idx, _ = _index()
    assert idx.bm25_search("faiss", 3)[0][0] == 30


def test_rebuild_and_save_load_roundtrip(tmp_path: Path) -> None:
    idx, emb = _index()
    idx.rebuild([10, 30], emb.encode([TEXTS[0], TEXTS[2]]), [TEXTS[0], TEXTS[2]])
    assert idx.size == 2
    idx.save(tmp_path / "f.index")
    fresh = SearchIndex(emb.dim)
    fresh.load_faiss(tmp_path / "f.index")
    assert fresh.dense_search(emb.encode(["vector search"])[0], 1)[0][0] == 30


def test_empty_index_is_safe() -> None:
    idx = SearchIndex(8)
    assert idx.bm25_search("anything", 5) == []
