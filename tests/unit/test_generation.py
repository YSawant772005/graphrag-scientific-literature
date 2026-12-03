"""Tests for evidence-grounded LLM answer generation."""

from __future__ import annotations

import json
from typing import Any, Literal
from urllib.error import HTTPError

import pytest
from pydantic import SecretStr

from sci_graphrag.config.settings import Settings
from sci_graphrag.generation import (
    AnswerGenerator,
    GenerationConfigurationError,
    GenerationError,
    GenerationResponseError,
)


class Evidence:
    def __init__(
        self,
        chunk_id: str = "1:semantic:0000",
        article_id: str = "pmid:1",
        text: str = "Retrieved biomedical evidence.",
    ) -> None:
        self.chunk_id = chunk_id
        self.article_id = article_id
        self.text = text


class FakeResponse:
    def __init__(self, body: dict[str, Any]) -> None:
        self.body = json.dumps(body).encode()

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def _settings(
    provider: Literal["openai", "ollama", "tgi"] = "openai",
    *,
    api_key: str | None = "test-key",
) -> Settings:
    settings = Settings(_env_file=None)
    settings.llm.provider = provider
    settings.llm.api_key = SecretStr(api_key) if api_key else None
    return settings


def _response(
    *,
    answer: str = "The retrieved evidence supports the finding.",
    sufficient: bool = True,
    citations: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "answer": answer,
                            "sufficient_evidence": sufficient,
                            "citation_chunk_ids": citations or ["1:semantic:0000"],
                        }
                    )
                }
            }
        ]
    }


def test_generation_uses_configured_provider_and_validates_evidence_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[Any] = []

    def fake_urlopen(request: Any, *, timeout: float) -> FakeResponse:
        requests.append((request, timeout))
        return FakeResponse(_response())

    monkeypatch.setattr("sci_graphrag.generation.answer.urlopen", fake_urlopen)
    generator = AnswerGenerator(_settings())

    answer = generator.generate("What is known?", [Evidence()])

    request, timeout = requests[0]
    body = json.loads(request.data)
    prompt = "\n".join(message["content"] for message in body["messages"])
    assert request.full_url == "https://api.openai.com/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer test-key"
    assert timeout == generator.settings.llm.timeout_seconds
    assert "What is known?" in prompt
    assert "Retrieved biomedical evidence." in prompt
    assert answer.citations[0].article_id == "pmid:1"
    assert answer.citations[0].chunk_id == "1:semantic:0000"


@pytest.mark.parametrize(
    ("provider", "expected_url", "expected_model"),
    [
        ("ollama", "http://localhost:11434/api/chat", "llama3.1"),
        ("tgi", "http://localhost:8080/v1/chat/completions", "tgi"),
    ],
)
def test_ollama_and_tgi_use_their_configured_compatible_endpoints(
    provider: Literal["ollama", "tgi"],
    expected_url: str,
    expected_model: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[Any] = []
    content = json.dumps(
        {
            "answer": "Evidence supports this result.",
            "sufficient_evidence": True,
            "citation_chunk_ids": ["1:semantic:0000"],
        }
    )

    def fake_urlopen(request: Any, *, timeout: float) -> FakeResponse:
        requests.append(request)
        if provider == "ollama":
            return FakeResponse({"message": {"content": content}})
        return FakeResponse({"choices": [{"message": {"content": content}}]})

    monkeypatch.setattr("sci_graphrag.generation.answer.urlopen", fake_urlopen)
    generator = AnswerGenerator(_settings(provider))

    answer = generator.generate("question", [Evidence()])

    request = requests[0]
    body = json.loads(request.data)
    assert request.full_url == expected_url
    assert body["model"] == expected_model
    assert answer.provider == provider
    if provider == "ollama":
        assert body["format"] == "json"
        assert body["stream"] is False
    else:
        assert body["response_format"] == {"type": "json_object"}


def test_missing_context_returns_abstention_without_calling_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_urlopen(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Provider should not be called for empty evidence.")

    monkeypatch.setattr("sci_graphrag.generation.answer.urlopen", fail_urlopen)
    generator = AnswerGenerator(_settings("openai", api_key=None))

    answer = generator.generate("Question without evidence", [])

    assert not answer.sufficient_evidence
    assert "insufficient" in answer.answer.lower()
    assert answer.citations == ()


def test_missing_provider_configuration_and_unknown_citations_fail_explicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "sci_graphrag.generation.answer.urlopen",
        lambda *args, **kwargs: FakeResponse(_response(citations=["9:semantic:9999"])),
    )
    with pytest.raises(GenerationConfigurationError, match="OPENAI_API_KEY"):
        AnswerGenerator(_settings("openai", api_key=None)).generate("question", [Evidence()])

    with pytest.raises(GenerationResponseError, match="not supplied as evidence"):
        AnswerGenerator(_settings()).generate("question", [Evidence()])


def test_insufficient_model_response_is_explicit_and_http_errors_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "sci_graphrag.generation.answer.urlopen",
        lambda *args, **kwargs: FakeResponse(
            _response(answer="No reliable result.", sufficient=False, citations=[])
        ),
    )
    answer = AnswerGenerator(_settings()).generate("question", [Evidence()])
    assert "insufficient" in answer.answer.lower()
    assert not answer.sufficient_evidence

    def raise_http_error(*args: Any, **kwargs: Any) -> None:
        raise HTTPError("https://provider.invalid", 503, "unavailable", None, None)

    monkeypatch.setattr("sci_graphrag.generation.answer.urlopen", raise_http_error)
    with pytest.raises(GenerationError, match="HTTP 503"):
        AnswerGenerator(_settings()).generate("question", [Evidence()])

    def raise_timeout(*args: Any, **kwargs: Any) -> None:
        raise TimeoutError

    monkeypatch.setattr("sci_graphrag.generation.answer.urlopen", raise_timeout)
    with pytest.raises(GenerationError, match="timed out"):
        AnswerGenerator(_settings()).generate("question", [Evidence()])
