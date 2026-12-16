"""Provider-neutral LLM layer: any OpenAI-compatible HTTP API, plus an offline extractive answerer."""

from typing import TYPE_CHECKING, Protocol

import httpx

from app.chunking import split_sentences, tokenize

if TYPE_CHECKING:
    from app.config import Settings

SYSTEM_PROMPT = "You answer questions strictly from the provided context and cite sources like [1]."

# Words that match almost every sentence and would drown out the real overlap signal.
_STOPWORDS = frozenset(
    "a an and are as at be by do does for from how in is it of on or that the this to was "
    "what when where which who why with can i you".split()
)


class LLMError(RuntimeError):
    pass


class LLMProvider(Protocol):
    name: str

    def generate(self, prompt: str) -> str: ...


class OpenAICompatibleProvider:
    """Works with Groq, OpenRouter, Gemini, Together, a local vLLM/Ollama server... anything that
    speaks POST {base_url}/chat/completions. Switching vendor is a .env change, not a code change."""

    name = "openai-compatible"

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 30.0) -> None:
        self.model = model
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
        )

    @classmethod
    def from_settings(cls, s: "Settings") -> "OpenAICompatibleProvider":
        return cls(s.llm_base_url, s.llm_api_key, s.llm_model, s.llm_timeout_s)

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0,  # we want faithful extraction, not creativity
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        last_error: Exception | None = None
        for _attempt in range(2):  # one retry: smooths over a blip without doubling worst-case latency
            try:
                resp = self._client.post("/chat/completions", json=payload)
                resp.raise_for_status()
                return str(resp.json()["choices"][0]["message"]["content"]).strip()
            except httpx.HTTPStatusError as e:
                last_error = e
                # 4xx (bad key, unknown model) won't fix itself on retry; 429 and 5xx might.
                if e.response.status_code < 500 and e.response.status_code != 429:
                    break
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
                last_error = e
        raise LLMError(f"LLM call failed: {last_error!r}") from last_error


class ExtractiveProvider:
    """No network, no model: picks the 2-3 sentences from the top chunks that share the most words
    with the question, and cites each one. This keeps the whole system and the evaluation runnable
    offline, and gives a safe fallback when the LLM provider is down.

    It takes structured chunks rather than a prompt string, because it must know which sentence
    came from which chunk to attach the right [n] citation.
    """

    name = "extractive"

    def answer(self, question: str, chunks: list[str], max_sentences: int = 3, top_chunks: int = 3) -> str:
        q_terms = set(tokenize(question)) - _STOPWORDS
        scored: list[tuple[int, int, int, str]] = []  # (-overlap, chunk_n, position, sentence)
        for n, chunk in enumerate(chunks[:top_chunks], start=1):
            for pos, sentence in enumerate(split_sentences(chunk)):
                overlap = len(q_terms & set(tokenize(sentence)))
                if overlap:
                    scored.append((-overlap, n, pos, sentence))
        if not scored:
            return "I don't know based on the uploaded documents."
        # For explanations, keep the surrounding thought together. The sentence
        # after a definition often explains it without repeating the subject.
        if q_terms & {"explain", "describe", "summarize", "summarise"}:
            _, n, pos, _ = min(scored, key=lambda item: (item[1], item[0], item[2]))
            sentences = split_sentences(chunks[n - 1])
            start = max(0, min(pos - 1, len(sentences) - max_sentences))
            return " ".join(sentences[start : start + max_sentences]) + f" [{n}]"
        best = sorted(scored)[:max_sentences]
        return " ".join(f"{sentence} [{n}]" for _, n, _, sentence in best)
