"""Tests for evidence-grounded LLM answer generation."""

from __future__ import annotations

import json
from typing import Any, Literal
from urllib.error import HTTPError

import pytest
from pydantic import SecretStr

from sci_graphrag.config.settings import LLMSettings, Settings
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
        self.source = "vector"
        self.similarity_score = 0.91
        self.vector_rank = 1
        self.graph_distance = 0
        self.shared_entities = ()
        self.source_seed_ids = (chunk_id,)
        self.rerank_score = 0.87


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
                            "citation_chunk_ids": (
                                citations if citations is not None else ["1:semantic:0000"]
                            ),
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
    calls = []

    def fake_urlopen(*args: Any, **kwargs: Any) -> FakeResponse:
        calls.append((args, kwargs))
        return FakeResponse(_response(citations=["9:semantic:9999"]))

    monkeypatch.setattr(
        "sci_graphrag.generation.answer.urlopen",
        fake_urlopen,
    )
    with pytest.raises(GenerationConfigurationError, match="OPENAI_API_KEY"):
        AnswerGenerator(_settings("openai", api_key=None)).generate("question", [Evidence()])
    assert calls == []

    with pytest.raises(GenerationResponseError, match="not supplied as evidence"):
        AnswerGenerator(_settings()).generate("question", [Evidence()])


def test_insufficient_model_response_is_explicit_and_http_errors_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "sci_graphrag.generation.answer.urlopen",
        lambda *args, **kwargs: FakeResponse(
            _response(
                answer="The retrieved evidence is insufficient to answer this question.",
                sufficient=False,
                citations=[],
            )
        ),
    )
    answer = AnswerGenerator(_settings()).generate("question", [Evidence()])
    assert "insufficient" in answer.answer.lower()
    assert not answer.sufficient_evidence

    monkeypatch.setattr(
        "sci_graphrag.generation.answer.urlopen",
        lambda *args, **kwargs: FakeResponse(
            _response(
                answer=(
                    "The retrieved evidence is insufficient for a reliable answer. "
                    "Family physicians do not know the costs of medical care."
                ),
                sufficient=False,
                citations=[],
            )
        ),
    )
    with pytest.raises(GenerationResponseError, match="may only state"):
        AnswerGenerator(_settings()).generate("question", [Evidence()])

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


def test_context_deduplicates_chunks_and_preserves_titles_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[Any] = []

    def fake_urlopen(request: Any, *, timeout: float) -> FakeResponse:
        requests.append(request)
        return FakeResponse(_response())

    monkeypatch.setattr("sci_graphrag.generation.answer.urlopen", fake_urlopen)
    evidence = Evidence()
    answer = AnswerGenerator(_settings()).generate(
        "What is known?",
        [evidence, evidence],
        article_titles={"pmid:1": "A scientific article"},
    )

    request = requests[0]
    messages = json.loads(request.data)["messages"]
    user_message = messages[1]["content"]
    records = json.loads(user_message.rsplit("\n", 1)[-1])

    assert len(records) == 1
    assert records[0]["pmid"] == "pmid:1"
    assert records[0]["article_title"] == "A scientific article"
    assert records[0]["chunk_id"] == "1:semantic:0000"
    assert records[0]["source_text"] == evidence.text
    assert records[0]["metadata"]["similarity_score"] == 0.91
    assert answer.citations[0].article_title == "A scientific article"
    assert answer.citations[0].source_text == evidence.text


def test_context_is_bounded_and_passages_are_truncated_when_needed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[Any] = []

    def fake_urlopen(request: Any, *, timeout: float) -> FakeResponse:
        requests.append(request)
        return FakeResponse(_response())

    monkeypatch.setattr("sci_graphrag.generation.answer.urlopen", fake_urlopen)
    settings = _settings()
    settings.llm = LLMSettings(
        provider="openai",
        api_key=SecretStr("test-key"),
        context_window_tokens=2048,
        max_tokens=128,
    )
    generator = AnswerGenerator(settings)
    generator.generate("What is known?", [Evidence(text="evidence " * 5000)])

    messages = json.loads(requests[0].data)["messages"]
    records = json.loads(messages[1]["content"].rsplit("\n", 1)[-1])

    assert records[0]["source_text"].endswith("[passage truncated for context limit]")
    assert (
        sum(generator._estimate_tokens(message["content"]) for message in messages)
        + settings.llm.max_tokens
        < settings.llm.context_window_tokens
    )


def test_scientific_prompt_requires_grounding_conflict_handling_and_causality_caution() -> None:
    messages, _ = AnswerGenerator(_settings())._messages("Does X cause Y?", [Evidence()])
    system_prompt = messages[0]["content"].lower()

    assert "only the retrieved evidence" in system_prompt
    assert "identify conflicting evidence" in system_prompt
    assert "correlation as causation" in system_prompt
    assert "if the supplied evidence is insufficient" in system_prompt
    assert "chunk_id strings" in system_prompt


@pytest.mark.parametrize(
    ("answer_text", "citation_ids"),
    [
        ("The result is PMID 999999.", ["1:semantic:0000"]),
        ("The result is [1].", ["1:semantic:0000"]),
        ("The result cites 9:semantic:0000.", ["1:semantic:0000"]),
        ("The result is supported.", ["1:semantic:0000", "1:semantic:0000"]),
    ],
)
def test_unverified_or_malformed_citations_are_rejected(
    answer_text: str,
    citation_ids: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "sci_graphrag.generation.answer.urlopen",
        lambda *_args, **_kwargs: FakeResponse(
            _response(answer=answer_text, citations=citation_ids)
        ),
    )

    with pytest.raises(GenerationResponseError, match="citation"):
        AnswerGenerator(_settings()).generate("question", [Evidence()])


def test_response_with_unexpected_fields_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = _response()
    content = json.loads(response["choices"][0]["message"]["content"])
    content["pmid"] = "999999"
    response["choices"][0]["message"]["content"] = json.dumps(content)
    monkeypatch.setattr(
        "sci_graphrag.generation.answer.urlopen",
        lambda *_args, **_kwargs: FakeResponse(response),
    )

    with pytest.raises(GenerationResponseError, match="exactly the required"):
        AnswerGenerator(_settings()).generate("question", [Evidence()])


def test_json_generation_respects_configured_context_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_urlopen(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Provider should not be called for an oversized prompt.")

    monkeypatch.setattr("sci_graphrag.generation.answer.urlopen", fail_urlopen)
    settings = _settings()
    settings.llm = LLMSettings(
        provider="openai",
        api_key=SecretStr("test-key"),
        context_window_tokens=1024,
        max_tokens=256,
    )

    with pytest.raises(GenerationConfigurationError, match="context window"):
        AnswerGenerator(settings).generate_json([{"role": "user", "content": "question " * 2_000}])


def test_ollama_qwen3_disables_thinking_for_fast_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_urlopen(request: Any, *, timeout: float) -> FakeResponse:
        _ = timeout
        captured.append(json.loads(request.data))
        return FakeResponse(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "answer": "Evidence supports the finding.",
                            "sufficient_evidence": True,
                            "citation_chunk_ids": ["1:semantic:0000"],
                        }
                    )
                }
            }
        )

    monkeypatch.setattr("sci_graphrag.generation.answer.urlopen", fake_urlopen)
    settings = _settings("ollama", api_key=None)
    settings.llm.ollama_model = "qwen3:8b"

    answer = AnswerGenerator(settings).generate("What is known?", [Evidence()])

    assert captured[0]["model"] == "qwen3:8b"
    assert captured[0]["think"] is False
    assert answer.model == "qwen3:8b"


def test_ollama_cloud_gemma4_uses_bearer_auth_and_strips_thought_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[tuple[Any, dict[str, Any]]] = []

    def fake_urlopen(request: Any, *, timeout: float) -> FakeResponse:
        _ = timeout
        requests.append((request, json.loads(request.data)))
        payload = json.dumps(
            {
                "answer": "Evidence supports the finding.",
                "sufficient_evidence": True,
                "citation_chunk_ids": ["1:semantic:0000"],
            }
        )
        return FakeResponse(
            {"message": {"content": f"<|channel>thought\nreasoning\n<channel|>{payload}"}}
        )

    monkeypatch.setattr("sci_graphrag.generation.answer.urlopen", fake_urlopen)
    settings = _settings("ollama", api_key="ollama-cloud-secret")
    settings.llm.ollama_base_url = "https://ollama.com"
    settings.llm.ollama_model = "gemma4:31b"

    answer = AnswerGenerator(settings).generate("What is known?", [Evidence()])

    req, body = requests[0]
    assert req.full_url == "https://ollama.com/api/chat"
    assert req.get_header("Authorization") == "Bearer ollama-cloud-secret"
    assert body["model"] == "gemma4:31b"
    assert body["think"] is False
    assert answer.model == "gemma4:31b"


def test_ollama_cloud_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sci_graphrag.generation.answer.urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("should not call")),
    )
    settings = _settings("ollama", api_key=None)
    settings.llm.ollama_base_url = "https://ollama.com"
    settings.llm.ollama_model = "gemma4:31b"

    with pytest.raises(GenerationConfigurationError, match="OLLAMA_API_KEY"):
        AnswerGenerator(settings).generate("What is known?", [Evidence()])
