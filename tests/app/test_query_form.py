"""Tests for submitted question normalization."""

from __future__ import annotations

import pytest
import streamlit as st

from app.components.query_form import build_query_submission, render_retrieval_configuration
from app.services.retrieval_service import RetrievalOptions


def test_query_submission_trims_question_and_preserves_options() -> None:
    submission = build_query_submission(
        "  statins and mortality  ",
        "(choose an example)",
        generate_answer=False,
        compare_strategies=True,
    )

    assert submission is not None
    assert submission.query == "statins and mortality"
    assert submission.generate_answer is False
    assert submission.compare_strategies is True
    assert submission.decompose_query is False


def test_query_submission_uses_example_only_for_blank_question() -> None:
    submission = build_query_submission(
        " ",
        "Example question",
        generate_answer=True,
        compare_strategies=False,
    )

    assert submission is not None
    assert submission.query == "Example question"


def test_query_submission_rejects_blank_question_without_example() -> None:
    assert (
        build_query_submission(
            " ",
            "(choose an example)",
            generate_answer=True,
            compare_strategies=False,
        )
        is None
    )


def test_query_decomposition_is_opt_in() -> None:
    submission = build_query_submission(
        "A complex question?",
        "(choose an example)",
        generate_answer=False,
        compare_strategies=False,
        decompose_query=True,
    )

    assert submission is not None
    assert submission.decompose_query is True


@pytest.mark.parametrize(
    ("mode", "top_k", "expected"),
    [
        ("vector", 5, RetrievalOptions()),
        ("graph", 8, RetrievalOptions(mode="graph", top_k=8)),
    ],
)
def test_retrieval_configuration_builds_validated_options(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    top_k: int,
    expected: RetrievalOptions,
) -> None:
    monkeypatch.setattr(st, "subheader", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(st, "radio", lambda *_args, **_kwargs: mode)
    monkeypatch.setattr(st, "slider", lambda *_args, **_kwargs: top_k)
    monkeypatch.setattr(st, "caption", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(st, "warning", lambda *_args, **_kwargs: None)

    assert render_retrieval_configuration() == expected
