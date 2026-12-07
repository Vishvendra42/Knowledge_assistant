from app.chunking import build_chunks, chunk_pages, split_sentences


def _sentences(n: int) -> list[str]:
    return [f"Sentence number {i} talks about topic {i} in some detail." for i in range(n)]


def test_split_sentences_basic() -> None:
    text = "RAG is useful. It reduces hallucination!\nDoes it work? Yes, e.g. the eval shows it."
    assert split_sentences(text) == [
        "RAG is useful.",
        "It reduces hallucination!",
        "Does it work?",
        "Yes, e.g. the eval shows it.",
    ]


def test_bullets_and_paragraphs_become_sentences() -> None:
    text = "Intro line\n\n• first point\n• second point"
    assert split_sentences(text) == ["Intro line", "first point", "second point"]


def test_chunker_never_splits_a_sentence() -> None:
    sentences = _sentences(40)
    chunks = build_chunks(sentences, max_chars=200, overlap=1)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 200
        # Rebuilding the chunk from whole sentences must reproduce it exactly.
        parts = [s for s in sentences if s in chunk]
        assert " ".join(parts) == chunk


def test_chunker_applies_one_sentence_overlap() -> None:
    chunks = build_chunks(_sentences(40), max_chars=200, overlap=1)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        last_sentence_of_prev = split_sentences(prev)[-1]
        assert nxt.startswith(last_sentence_of_prev)


def test_every_sentence_appears_somewhere() -> None:
    sentences = _sentences(25)
    joined = " ".join(build_chunks(sentences, max_chars=300))
    assert all(s in joined for s in sentences)


def test_overlong_sentence_is_wrapped() -> None:
    long_line = " ".join(["word"] * 400)  # ~2000 chars, no punctuation (e.g. a table)
    assert all(len(s) <= 800 for s in split_sentences(long_line, max_chars=800))


def test_chunk_pages_keeps_page_numbers() -> None:
    out = chunk_pages([(1, "Page one text."), (2, "Page two text.")])
    assert out == [(1, "Page one text."), (2, "Page two text.")]
