from app.answer import IDK, build_prompt, should_abstain, validate_citations
from app.llm import ExtractiveProvider


def test_abstention_boundary() -> None:
    assert should_abstain(0.2999, threshold=0.30) is True
    assert should_abstain(0.30, threshold=0.30) is False  # equal -> answer
    assert should_abstain(0.3001, threshold=0.30) is False


def test_citation_validation_drops_out_of_range() -> None:
    answer, valid = validate_citations("Paris is the capital [2]. It is big [9].", n_chunks=5)
    assert valid == [2]
    assert "[9]" not in answer
    assert answer == "Paris is the capital [2]. It is big."


def test_citation_validation_no_valid_citations() -> None:
    answer, valid = validate_citations("Made up [0] and [6].", n_chunks=5)
    assert valid == []
    assert answer == "Made up and."


def test_citation_validation_dedupes_in_order() -> None:
    _, valid = validate_citations("a [3] b [1] c [3][1]", n_chunks=5)
    assert valid == [3, 1]


def test_prompt_numbers_chunks_and_mentions_idk() -> None:
    prompt = build_prompt("q?", ["alpha", "beta"])
    assert "[1] alpha" in prompt and "[2] beta" in prompt and IDK in prompt


def test_extractive_cites_matching_sentence() -> None:
    chunks = ["Cats purr. Dogs bark loudly.", "Fish swim in water."]
    answer = ExtractiveProvider().answer("Why do dogs bark?", chunks)
    assert answer.startswith("Dogs bark loudly. [1]")


def test_extractive_says_idk_without_overlap() -> None:
    assert ExtractiveProvider().answer("quantum chromodynamics", ["Cats purr."]) == IDK


def test_explanation_keeps_the_following_sentence_and_its_source() -> None:
    chunks = [
        "The model describes growth. Investment has two effects. It raises demand and capacity.",
        "Investment has critics. Investment has also been studied elsewhere.",
    ]
    answer = ExtractiveProvider().answer("Explain investment", chunks)
    assert "raises demand and capacity" in answer and "[1]" in answer
    assert "critics" not in answer
