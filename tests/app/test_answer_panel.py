"""Tests for honest answer-generation failure and retry states."""

from __future__ import annotations

import pytest

from app.components import answer_panel
from app.services.generation_service import GenerationOutcome
from app.services.retrieval_service import RetrievalOptions, RetrievalOutcome
from tests.app.helpers import make_chunk, make_result


def test_generation_failure_preserves_evidence_and_offers_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: list[tuple[str, str]] = []
    chunk = make_chunk()
    retrieval = RetrievalOutcome(
        result=make_result([chunk]),
        options=RetrievalOptions(),
        elapsed_seconds=0.1,
        duplicates_removed=0,
    )
    generation = GenerationOutcome(
        answer=None,
        provider_available=False,
        message=("Generation provider 'ollama' timed out. Retrieved evidence remains available."),
        provider="ollama",
        model="llama3.1",
    )

    monkeypatch.setattr(answer_panel.st, "subheader", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        answer_panel.st,
        "warning",
        lambda value, **_kwargs: messages.append(("warning", value)),
    )
    monkeypatch.setattr(
        answer_panel.st,
        "info",
        lambda value, **_kwargs: messages.append(("info", value)),
    )
    monkeypatch.setattr(
        answer_panel.st,
        "caption",
        lambda value, **_kwargs: messages.append(("caption", value)),
    )
    monkeypatch.setattr(
        answer_panel.st,
        "markdown",
        lambda value, **_kwargs: messages.append(("answer", value)),
    )
    monkeypatch.setattr(answer_panel.st, "button", lambda *_args, **_kwargs: True)

    retry_requested = answer_panel.render_answer(generation, retrieval)

    assert retry_requested is True
    assert any("timed out" in message for _, message in messages)
    assert any("Provider: ollama" in message for _, message in messages)
    assert not any(kind == "answer" for kind, _ in messages)
