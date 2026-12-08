"""Tests for honest answer-generation failure and retry states."""

from __future__ import annotations

from contextlib import nullcontext

import pytest

from app.components import answer_panel
from app.services.generation_service import GenerationOutcome
from app.services.retrieval_service import RetrievalOptions, RetrievalOutcome
from sci_graphrag.generation import (
    AnswerCitation,
    AnswerClaim,
    GeneratedAnswer,
    build_verification_summary,
)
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
    assert any("temporarily unavailable" in message for _, message in messages)
    assert not any("Provider:" in message for _, message in messages)
    assert not any(kind == "answer" for kind, _ in messages)


def test_answer_panel_renders_claim_verification_badges_and_exclusions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    chunk = make_chunk("1:semantic:0", article_id="1")
    retrieval = RetrievalOutcome(
        result=make_result([chunk]),
        options=RetrievalOptions(),
        elapsed_seconds=0.1,
        duplicates_removed=0,
    )
    claims = (
        AnswerClaim(
            claim_text="Supported scientific claim.",
            supporting_chunk_ids=("1:semantic:0",),
            verification_status="SUPPORTED",
            explanation="Consistent with cited text.",
        ),
        AnswerClaim(
            claim_text="Contradicted scientific claim.",
            supporting_chunk_ids=("1:semantic:0",),
            verification_status="CONTRADICTED",
            contradicting_chunk_ids=("1:semantic:0",),
            explanation="Polarity conflict.",
        ),
    )
    summary = build_verification_summary(claims)
    answer = GeneratedAnswer(
        answer=summary.verified_answer,
        sufficient_evidence=True,
        citations=(AnswerCitation(article_id="1", chunk_id="1:semantic:0"),),
        provider="ollama",
        model="llama3.1",
        claims=claims,
        verification_summary=summary,
    )
    generation = GenerationOutcome(
        answer=answer,
        provider_available=True,
        message="",
        provider="ollama",
        model="llama3.1",
    )

    class _Col:
        def metric(self, label, value) -> None:
            events.append(("metric", f"{label}={value}"))

        def markdown(self, msg, **_kwargs) -> None:
            events.append(("markdown", msg))

        def caption(self, msg, **_kwargs) -> None:
            events.append(("caption", msg))

        def button(self, *_args, **_kwargs) -> bool:
            return False

    monkeypatch.setattr(answer_panel.st, "subheader", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        answer_panel.st,
        "columns",
        lambda spec: [_Col() for _ in range(spec if isinstance(spec, int) else len(spec))],
    )
    monkeypatch.setattr(answer_panel.st, "container", lambda **_kwargs: nullcontext())
    monkeypatch.setattr(
        answer_panel.st, "success", lambda msg, **_kwargs: events.append(("success", msg))
    )
    monkeypatch.setattr(
        answer_panel.st, "error", lambda msg, **_kwargs: events.append(("error", msg))
    )
    monkeypatch.setattr(
        answer_panel.st, "warning", lambda msg, **_kwargs: events.append(("warning", msg))
    )
    monkeypatch.setattr(
        answer_panel.st, "markdown", lambda msg, **_kwargs: events.append(("markdown", msg))
    )
    monkeypatch.setattr(
        answer_panel.st, "caption", lambda msg, **_kwargs: events.append(("caption", msg))
    )
    monkeypatch.setattr(
        answer_panel.st, "text", lambda msg, **_kwargs: events.append(("text", msg))
    )
    monkeypatch.setattr(answer_panel.st, "button", lambda *_args, **_kwargs: False)

    retry_requested = answer_panel.render_answer(generation, retrieval)

    assert retry_requested is False
    assert ("metric", "Supported claims=1") in events
    assert ("metric", "Contradicted claims=1") in events
    assert any(kind == "error" and "Conflicting or contradicted" in msg for kind, msg in events)
    assert any(
        kind == "warning" and "Excluded from established findings (CONTRADICTED)" in msg
        for kind, msg in events
    )
