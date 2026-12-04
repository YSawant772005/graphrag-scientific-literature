"""Tests for the application generation service and provider status checks."""

from __future__ import annotations

from dataclasses import dataclass, field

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

    def generate(self, question, evidence):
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

    status = check_provider_availability(get_settings(), probe=probe)
    assert status.available is True
    assert calls == [("localhost", 11434, 1.0)]
    assert "reachable" in status.message


def test_unreachable_provider_is_reported() -> None:
    def probe(host: str, port: int, timeout: float) -> None:
        raise OSError("refused")

    status = check_provider_availability(get_settings(), probe=probe)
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


def test_openai_without_key_is_unavailable() -> None:
    settings = get_settings().model_copy(update={"llm": LLMSettings(provider="openai")})
    status = check_provider_availability(settings)
    assert status.available is False
    assert "OPENAI_API_KEY" in status.message


def test_openai_with_key_is_available() -> None:
    settings = get_settings().model_copy(
        update={"llm": LLMSettings(provider="openai", api_key=SecretStr("test-key"))}
    )
    status = check_provider_availability(settings)
    assert status.available is True
    assert "credentials are configured" in status.message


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
