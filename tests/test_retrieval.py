import pytest

from app.config import Settings
from app.ingest import ingest_file
from app.retrieval import retrieve, rrf_fuse
from app.state import AppState, build_state
from tests.conftest import FakeEmbedder, FakeReranker, make_pdf


def test_rrf_hand_computed() -> None:
    # dense ranks: 1, 2, 3   |   bm25 ranks: 3, 1, 4   |   k = 60
    # doc 1: 1/61 + 1/62 = 0.032523    doc 3: 1/63 + 1/61 = 0.032266
    # doc 2: 1/62        = 0.016129    doc 4: 1/63        = 0.015873
    fused = rrf_fuse([[1, 2, 3], [3, 1, 4]], k=60)
    assert [doc for doc, _ in fused] == [1, 3, 2, 4]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1][1] == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_rewards_agreement_over_single_first_place() -> None:
    # Doc 9 is first in one list only; doc 5 is second in both -> doc 5 wins.
    fused = rrf_fuse([[9, 5], [7, 5]], k=60)
    assert fused[0][0] == 5


@pytest.fixture
def state(settings: Settings, tmp_path) -> AppState:
    st = build_state(settings, embedder=FakeEmbedder(), reranker=FakeReranker())
    pdf = tmp_path / "zoo.pdf"
    pdf.write_bytes(
        make_pdf(["Penguins live in Antarctica.", "Kangaroos live in Australia.", "Faiss indexes vectors."])
    )
    ingest_file(st, pdf)
    return st


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
@pytest.mark.parametrize("rerank", [False, True])
def test_every_mode_finds_the_right_page(state: AppState, mode: str, rerank: bool) -> None:
    result = retrieve(state, "where do kangaroos live", mode=mode, rerank=rerank, top_k=2)  # type: ignore[arg-type]
    assert result.chunks[0].page == 2
    assert result.chunks[0].doc_name == "zoo.pdf"
    assert 0 < result.best_dense <= 1.0001
