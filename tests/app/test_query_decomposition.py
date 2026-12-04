"""Tests for provider-backed scientific query decomposition."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from app.services.query_decomposition import (
    ProviderBackedQueryDecomposer,
    QueryDecompositionError,
    QueryDecompositionUnavailable,
    validate_decomposition,
)
from sci_graphrag.config import get_settings
from sci_graphrag.generation import GenerationError

QUESTION = (
    "What are the effects of aspirin treatment on cardiovascular mortality, "
    "and do outcomes vary by age?"
)
SUBQUESTIONS = [
    "What cardiovascular mortality effects are associated with aspirin treatment?",
    "Do aspirin treatment outcomes vary across different age groups?",
]


@dataclass
class FakeDecompositionGenerator:
    payload: dict[str, Any]
    calls: list[list[dict[str, str]]] = field(default_factory=list)
    error: Exception | None = None

    def generate_json(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return self.payload


def _available_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "app.services.query_decomposition.check_provider_availability",
        lambda _settings: type(
            "ProviderStatusStub",
            (),
            {
                "available": True,
                "provider": "ollama",
                "model": "existing-model",
                "message": "ready",
            },
        )(),
    )


def test_provider_decides_when_complex_query_needs_decomposition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _available_provider(monkeypatch)
    generator = FakeDecompositionGenerator(
        {"use_decomposition": True, "subquestions": SUBQUESTIONS}
    )
    decomposer = ProviderBackedQueryDecomposer(get_settings(), generator=generator)

    result = decomposer.decompose(QUESTION)

    assert result.used is True
    assert result.original_question == QUESTION
    assert result.subquestions == tuple(SUBQUESTIONS)
    assert "2 validated subquestions" in result.message
    assert generator.calls[0][1]["content"] == f"Original question:\n{QUESTION}"
    assert "simple, single-aspect questions" in generator.calls[0][0]["content"]


def test_provider_can_decline_decomposition_for_simple_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _available_provider(monkeypatch)
    generator = FakeDecompositionGenerator({"use_decomposition": False, "subquestions": []})
    result = ProviderBackedQueryDecomposer(get_settings(), generator=generator).decompose(
        "What is aspirin?"
    )

    assert result.used is False
    assert result.subquestions == ()
    assert "does not need decomposition" in result.message


def test_decomposition_is_unavailable_without_a_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.services.query_decomposition.check_provider_availability",
        lambda _settings: type(
            "ProviderStatusStub",
            (),
            {
                "available": False,
                "provider": "ollama",
                "model": "existing-model",
                "message": "provider is not reachable",
            },
        )(),
    )
    generator = FakeDecompositionGenerator({})
    decomposer = ProviderBackedQueryDecomposer(get_settings(), generator=generator)

    assert decomposer.status().available is False
    with pytest.raises(QueryDecompositionUnavailable, match="provider is not reachable"):
        decomposer.decompose(QUESTION)
    assert generator.calls == []


def test_provider_generation_errors_are_not_replaced_or_silenced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _available_provider(monkeypatch)
    generator = FakeDecompositionGenerator({}, error=GenerationError("provider timed out"))

    with pytest.raises(GenerationError, match="timed out"):
        ProviderBackedQueryDecomposer(get_settings(), generator=generator).decompose(QUESTION)


@pytest.mark.parametrize(
    "payload",
    [
        {"use_decomposition": True, "subquestions": [SUBQUESTIONS[0]]},
        {"use_decomposition": True, "subquestions": SUBQUESTIONS + [SUBQUESTIONS[0]]},
        {"use_decomposition": True, "subquestions": [SUBQUESTIONS[0], SUBQUESTIONS[0]]},
        {
            "use_decomposition": True,
            "subquestions": [SUBQUESTIONS[0], SUBQUESTIONS[0].rstrip("?")],
        },
        {"use_decomposition": False, "subquestions": SUBQUESTIONS},
        {"use_decomposition": True, "subquestions": [SUBQUESTIONS[0], "Explain diabetes studies"]},
        {
            "use_decomposition": True,
            "subquestions": SUBQUESTIONS,
            "answer": "ignored extra field",
        },
    ],
)
def test_invalid_or_irrelevant_subquestions_are_rejected(payload: dict[str, Any]) -> None:
    with pytest.raises(QueryDecompositionError):
        validate_decomposition(payload, QUESTION, max_subquestions=4)


def test_subquestion_limit_is_configurable_and_bounded() -> None:
    accepted = {
        "use_decomposition": True,
        "subquestions": SUBQUESTIONS
        + ["How does aspirin affect cardiovascular outcomes in older patients?"],
    }

    assert len(validate_decomposition(accepted, QUESTION, max_subquestions=3)) == 3
    with pytest.raises(QueryDecompositionError, match="between 2 and 2"):
        validate_decomposition(accepted, QUESTION, max_subquestions=2)


def test_decomposition_cannot_claim_relevance_without_original_question_terms() -> None:
    payload = {"use_decomposition": True, "subquestions": SUBQUESTIONS}

    with pytest.raises(QueryDecompositionError, match="no meaningful terms"):
        validate_decomposition(payload, "Why?", max_subquestions=4)
