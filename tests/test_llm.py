import httpx
import pytest

from app.llm import LLMError, OpenAICompatibleProvider


def _provider(statuses: list[int]) -> tuple[OpenAICompatibleProvider, list[int]]:
    """Provider whose HTTP calls return the given status codes in order (no network)."""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        status = statuses[len(calls)]
        calls.append(status)
        body = {"choices": [{"message": {"content": " Paris [1] "}}]} if status == 200 else {}
        return httpx.Response(status, json=body)

    p = OpenAICompatibleProvider("https://example.test/v1", "key", "some-model")
    p._client = httpx.Client(base_url="https://example.test/v1", transport=httpx.MockTransport(handler))
    return p, calls


def test_success_parses_content() -> None:
    p, calls = _provider([200])
    assert p.generate("q") == "Paris [1]"
    assert calls == [200]


def test_retries_once_on_server_error() -> None:
    p, calls = _provider([503, 200])
    assert p.generate("q") == "Paris [1]"
    assert calls == [503, 200]


def test_does_not_retry_bad_key() -> None:
    p, calls = _provider([401, 200])
    with pytest.raises(LLMError):
        p.generate("q")
    assert calls == [401]
