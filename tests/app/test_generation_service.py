"""Tests for the application generation service and provider status checks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError

import pytest
from pydantic import SecretStr

from app.services.generation_service import (
    GenerationService,
    check_provider_availability,
    provider_endpoint,
    provider_model,
)
from sci_graphrag.config import get_settings
from sci_graphrag.config.settings import GraphSettings, LLMSettings
from sci_graphrag.generation import (
    AnswerCitation,
    GeneratedAnswer,
    GenerationConfigurationError,
    GenerationError,
    GenerationResponseError,
)
from tests.app.helpers import make_chunk


class _ProviderResponse:
    def __init__(self, value: object) -> None:
        self.payload = json.dumps(value).encode("utf-8")

    def __enter__(self) -> _ProviderResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, _limit: int = -1) -> bytes:
        return self.payload


def _answer() -> GeneratedAnswer:
    return GeneratedAnswer(
        answer="The retrieved evidence supports the association.",
        sufficient_evidence=True,
        citations=(AnswerCitation(article_id="40000001", chunk_id="chunk-a"),),
        provider="ollama",
        model="llama3.1",
    )


@dataclass
class FakeGenerator:
    answer: GeneratedAnswer | None = None
    error: Exception | None = None
    calls: list[tuple[str, int]] = field(default_factory=list)

    def generate(self, question, evidence, *, article_titles=None):
        self.calls.append((question, len(evidence)))
        if self.error is not None:
            raise self.error
        assert self.answer is not None
        return self.answer


def test_generation_success_returns_validated_answer() -> None:
    generator = FakeGenerator(answer=_answer())
    outcome = GenerationService(get_settings(), generator=generator).generate(
        "  does evidence support it?  ",
        [make_chunk("chunk-a")],
    )
    assert outcome.has_answer is True
    assert outcome.sufficient_evidence is True
    assert outcome.message == ""
    assert generator.calls == [("does evidence support it?", 1)]


def test_empty_evidence_is_explicit_and_does_not_call_provider() -> None:
    generator = FakeGenerator(answer=_answer())
    outcome = GenerationService(get_settings(), generator=generator).generate("question", [])
    assert outcome.attempted is False
    assert outcome.has_answer is False
    assert "No retrieved evidence" in outcome.message
    assert generator.calls == []


def test_empty_passage_does_not_call_provider() -> None:
    generator = FakeGenerator(answer=_answer())
    outcome = GenerationService(get_settings(), generator=generator).generate(
        "question",
        [make_chunk(text="  ")],
    )

    assert outcome.attempted is False
    assert outcome.has_answer is False
    assert "passage is empty" in outcome.message
    assert generator.calls == []


def test_provider_unavailable_is_not_fabricated() -> None:
    generator = FakeGenerator(error=GenerationError("connection refused"))
    outcome = GenerationService(get_settings(), generator=generator).generate(
        "question", [make_chunk()]
    )
    assert outcome.has_answer is False
    assert outcome.provider_available is False
    assert "unavailable or failed" in outcome.message
    assert "evidence remains available" in outcome.message.lower()


def test_configuration_error_is_reported() -> None:
    generator = FakeGenerator(error=GenerationConfigurationError("API key missing"))
    outcome = GenerationService(get_settings(), generator=generator).generate(
        "question", [make_chunk()]
    )
    assert outcome.provider_available is False
    assert "not configured correctly" in outcome.message


def test_invalid_provider_response_is_reported_without_answer() -> None:
    generator = FakeGenerator(error=GenerationResponseError("bad JSON"))
    outcome = GenerationService(get_settings(), generator=generator).generate(
        "question", [make_chunk()]
    )
    assert outcome.has_answer is False
    assert outcome.provider_available is True
    assert "failed validation" in outcome.message


def test_ollama_reachability_probe_uses_configured_endpoint() -> None:
    calls: list[tuple[str, int, float]] = []

    def probe(host: str, port: int, timeout: float) -> None:
        calls.append((host, port, timeout))

    settings = get_settings().model_copy(update={"llm": LLMSettings(provider="ollama")})
    status = check_provider_availability(settings, probe=probe)
    assert status.available is True
    assert calls == [("localhost", 11434, 1.0)]
    assert "reachable" in status.message


def test_unreachable_provider_is_reported() -> None:
    def probe(host: str, port: int, timeout: float) -> None:
        raise OSError("refused")

    settings = get_settings().model_copy(update={"llm": LLMSettings(provider="ollama")})
    status = check_provider_availability(settings, probe=probe)
    assert status.available is False
    assert "not reachable" in status.message
    assert "ollama" in status.message.lower()


def test_provider_status_does_not_expose_url_credentials_or_path() -> None:
    settings = get_settings().model_copy(
        update={
            "llm": LLMSettings(
                provider="ollama",
                ollama_base_url="http://user:secret@localhost:11434/api?token=hidden",
            )
        }
    )
    status = check_provider_availability(settings, probe=lambda *_: None)

    assert status.available is True
    assert status.endpoint == "http://localhost:11434"
    assert "secret" not in status.message
    assert "hidden" not in status.message
    assert "/api" not in status.message


def test_invalid_provider_url_is_reported_without_raising() -> None:
    settings = get_settings().model_copy(
        update={"llm": LLMSettings(provider="ollama", ollama_base_url="http://host:99999")}
    )
    status = check_provider_availability(settings)

    assert status.available is False
    assert status.endpoint == "Invalid endpoint"
    assert "not a valid URL" in status.message


def test_openai_without_key_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GRAPHRAG_LLM__API_KEY", raising=False)
    monkeypatch.setattr("sci_graphrag.config.settings.dotenv_values", lambda _path: {})
    settings = get_settings().model_copy(update={"llm": LLMSettings(provider="openai")})
    status = check_provider_availability(settings)
    assert status.available is False
    assert "OPENAI_API_KEY" in status.message


def test_openai_with_key_checks_model_availability_without_generation_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings().model_copy(
        update={
            "llm": LLMSettings(
                provider="openai",
                api_key=SecretStr("test-key"),
                openai_model="gpt-4o-mini",
            )
        }
    )

    def fake_urlopen(request, *, timeout):
        assert request.full_url == "https://api.openai.com/v1/models"
        assert request.get_header("Authorization") == "Bearer test-key"
        assert timeout == 1.0
        return _ProviderResponse({"data": [{"id": "gpt-4o-mini"}]})

    monkeypatch.setattr("app.services.generation_service.urlopen", fake_urlopen)
    status = check_provider_availability(settings)

    assert status.available is True
    assert "does not submit a billable generation request" in status.message
    assert "test-key" not in status.message


def test_tgi_health_check_uses_root_health_path_without_generation_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings().model_copy(
        update={
            "llm": LLMSettings(
                provider="tgi",
                tgi_base_url="http://localhost:8080/v1",
                api_key=SecretStr("tgi-test-key"),
            )
        }
    )
    requests = []

    def fake_urlopen(request, *, timeout):
        requests.append(request)
        return _ProviderResponse({"status": "ok"})

    monkeypatch.setattr("app.services.generation_service.urlopen", fake_urlopen)

    status = check_provider_availability(settings)

    assert status.available is True
    assert requests[0].full_url == "http://localhost:8080/health"
    assert requests[0].get_header("Authorization") == "Bearer tgi-test-key"
    assert "tgi-test-key" not in status.message


def test_openai_configured_model_must_be_present_in_model_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings().model_copy(
        update={
            "llm": LLMSettings(
                provider="openai",
                api_key=SecretStr("test-key"),
                openai_model="unavailable-model",
            )
        }
    )
    monkeypatch.setattr(
        "app.services.generation_service.urlopen",
        lambda *_args, **_kwargs: _ProviderResponse({"data": [{"id": "another-model"}]}),
    )

    status = check_provider_availability(settings)

    assert status.available is False
    assert "unavailable-model" in status.message
    assert "not available" in status.message


def test_ollama_reachable_but_missing_model_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings().model_copy(
        update={
            "llm": LLMSettings(
                provider="ollama",
                ollama_model="not-installed",
                ollama_base_url="http://localhost:11434",
            )
        }
    )
    monkeypatch.setattr(
        "app.services.generation_service.urlopen",
        lambda *_args, **_kwargs: _ProviderResponse({"models": [{"name": "another-model:latest"}]}),
    )

    status = check_provider_availability(settings)

    assert status.available is False
    assert "not-installed" in status.message
    assert "not installed" in status.message


def test_ollama_invalid_model_list_is_reported_without_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings().model_copy(update={"llm": LLMSettings(provider="ollama")})
    monkeypatch.setattr(
        "app.services.generation_service.urlopen",
        lambda *_args, **_kwargs: _ProviderResponse({"unexpected": "private-response"}),
    )

    status = check_provider_availability(settings)

    assert status.available is False
    assert "invalid model-list response" in status.message
    assert "private-response" not in status.message


def test_provider_status_hides_api_error_body_and_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings().model_copy(
        update={
            "llm": LLMSettings(
                provider="openai",
                api_key=SecretStr("private-test-key"),
            )
        }
    )

    def fail_with_http_error(*_args, **_kwargs):
        raise HTTPError("https://provider.invalid", 401, "private-test-key", None, None)

    monkeypatch.setattr("app.services.generation_service.urlopen", fail_with_http_error)

    status = check_provider_availability(settings)

    assert status.available is False
    assert "HTTP 401" in status.message
    assert "private-test-key" not in status.message


def test_provider_status_reports_connection_failures_without_raw_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings().model_copy(
        update={"llm": LLMSettings(provider="ollama", ollama_base_url="http://localhost:11434")}
    )
    monkeypatch.setattr(
        "app.services.generation_service.urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(URLError("private detail")),
    )

    status = check_provider_availability(settings)

    assert status.available is False
    assert "unavailable" in status.message
    assert "private detail" not in status.message


@pytest.mark.parametrize(
    ("provider", "expected_model", "expected_endpoint"),
    [
        ("ollama", "llama3.1", "http://localhost:11434"),
        ("tgi", "tgi", "http://localhost:8080"),
    ],
)
def test_provider_labels(provider: str, expected_model: str, expected_endpoint: str) -> None:
    settings = get_settings().model_copy(update={"llm": LLMSettings(provider=provider)})
    assert provider_model(settings) == expected_model
    assert provider_endpoint(settings) == expected_endpoint


def test_neo4j_status_does_not_expose_uri_credentials() -> None:
    from app.services.runtime import probe_neo4j

    settings = get_settings().model_copy(
        update={
            "graph": GraphSettings(
                uri="bolt://neo-user:secret@localhost:7687/database?token=hidden"
            )
        }
    )
    status = probe_neo4j(settings, probe=lambda *_: None)

    assert status.available is True
    assert status.endpoint == "bolt://localhost:7687"
    assert "secret" not in status.message
    assert "hidden" not in status.message
    assert "/database" not in status.message


def test_ollama_cloud_availability_uses_bearer_auth_and_requires_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_key = get_settings().model_copy(
        update={
            "llm": LLMSettings(
                provider="ollama",
                ollama_base_url="https://ollama.com",
                ollama_model="gemma4:31b",
                api_key=None,
            )
        }
    )
    missing = check_provider_availability(no_key)
    assert missing.available is False
    assert "OLLAMA_API_KEY" in missing.message

    seen_headers: list[tuple[str, str | None]] = []

    def fake_urlopen(request: object, *, timeout: float) -> _ProviderResponse:
        _ = timeout
        seen_headers.append((request.full_url, request.get_header("Authorization")))
        return _ProviderResponse({"models": [{"name": "gemma4:31b"}]})

    monkeypatch.setattr("app.services.generation_service.urlopen", fake_urlopen)
    with_key = get_settings().model_copy(
        update={
            "llm": LLMSettings(
                provider="ollama",
                ollama_base_url="https://ollama.com",
                ollama_model="gemma4:31b",
                api_key=SecretStr("cloud-key"),
            )
        }
    )
    ok = check_provider_availability(with_key)
    assert ok.available is True
    assert seen_headers == [("https://ollama.com/api/tags", "Bearer cloud-key")]
