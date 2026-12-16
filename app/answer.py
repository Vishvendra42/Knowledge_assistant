"""Turns retrieved chunks into a grounded answer: abstain, prompt, generate, validate citations."""

import logging
import re
import time
from typing import TYPE_CHECKING

from app.llm import ExtractiveProvider, LLMError
from app.retrieval import Mode, retrieve
from app.schemas import AskResponse, Citation, Timings

if TYPE_CHECKING:
    from app.state import AppState

log = logging.getLogger(__name__)

IDK = "I don't know based on the uploaded documents."
_CITATION = re.compile(r"\[(\d+)\]")


def should_abstain(best_similarity: float, threshold: float) -> bool:
    """Abstain when even the closest chunk is not similar enough to the question.

    We gate on *dense cosine* rather than BM25 or reranker scores because cosine has a fixed
    range (-1..1) and comparable meaning across queries, so one threshold works for all of them.
    Strictly below abstains; equal to the threshold answers.
    """
    return best_similarity < threshold


def build_prompt(question: str, chunks: list[str]) -> str:
    context = "\n\n".join(f"[{n}] {text}" for n, text in enumerate(chunks, start=1))
    return (
        "Answer the question using ONLY the numbered context passages below.\n"
        "- Cite every claim with the passage number in square brackets, e.g. [2]. "
        "For several sources write [1][3].\n"
        f'- If the passages do not contain the answer, reply exactly: "{IDK}"\n'
        "- Be concise.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def validate_citations(answer: str, n_chunks: int) -> tuple[str, list[int]]:
    """Remove [n] markers that don't point to a provided chunk (models sometimes invent [9] when
    given 5 passages). Returns the cleaned answer and the valid citation numbers in order of use."""
    valid: list[int] = []

    def keep_or_drop(match: re.Match[str]) -> str:
        n = int(match.group(1))
        if 1 <= n <= n_chunks:
            if n not in valid:
                valid.append(n)
            return match.group(0)
        return ""

    cleaned = _CITATION.sub(keep_or_drop, answer)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)  # tidy "foo [9]." -> "foo ." -> "foo."
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, valid


def answer_question(
    state: "AppState", question: str, top_k: int = 5, mode: Mode = "hybrid", rerank: bool = True
) -> AskResponse:
    t_start = time.perf_counter()
    result = retrieve(state, question, mode=mode, rerank=rerank, top_k=top_k)
    texts = [c.text for c in result.chunks]

    abstained = not texts or should_abstain(result.best_dense, state.settings.abstain_threshold)
    t_gen = time.perf_counter()
    if abstained:
        answer, provider, cited = IDK, "none", []
    else:
        answer, provider = _generate(state, question, texts)
        answer, cited = validate_citations(answer, len(texts))
        abstained = answer == IDK
    generate_ms = (time.perf_counter() - t_gen) * 1000

    citations = [
        Citation(
            n=n, doc_name=c.doc_name, page=c.page, score=round(c.score, 4), text=c.text, cited=n in cited
        )
        for n, c in enumerate(result.chunks, start=1)
    ]
    timings = Timings(
        retrieve=round(result.retrieve_ms, 2),
        rerank=round(result.rerank_ms, 2),
        generate=round(generate_ms, 2),
        total=round((time.perf_counter() - t_start) * 1000, 2),
    )
    return AskResponse(
        answer=answer,
        abstained=abstained,
        grounded=bool(cited),
        provider=provider,
        citations=citations,
        timings_ms=timings,
    )


def _generate(state: "AppState", question: str, texts: list[str]) -> tuple[str, str]:
    if state.llm is None:
        return ExtractiveProvider().answer(question, texts), "extractive"
    try:
        return state.llm.generate(build_prompt(question, texts)), state.llm.name
    except LLMError as e:
        # Degrade instead of failing the request: a cited extractive answer beats a 500.
        log.warning("primary LLM failed, using extractive fallback: %s", e)
        return ExtractiveProvider().answer(question, texts), "extractive-fallback"
