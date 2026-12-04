"""Tests for evidence citation validation and Streamlit session-state helpers."""

from __future__ import annotations

from app.services.generation_service import GenerationOutcome
from app.services.graph_service import GraphSubgraph
from app.services.query_decomposition import QueryDecompositionResult
from app.services.retrieval_service import RetrievalOptions, RetrievalOutcome
from app.utils.formatting import (
    build_citation_summary,
    deduplicate_display_chunks,
    format_pmid,
)
from app.utils.state import (
    clear_results,
    ensure_session_state,
    has_results,
    restore_search_history,
    set_evidence_focus,
    store_search_error,
    store_search_results,
)
from sci_graphrag.generation import AnswerCitation, GeneratedAnswer
from tests.app.helpers import make_chunk, make_result


def test_citations_resolve_only_to_matching_retrieved_chunks() -> None:
    chunk = make_chunk("40000001:semantic:0", article_id="40000001")
    answer = GeneratedAnswer(
        answer="Evidence-based response.",
        sufficient_evidence=True,
        citations=(
            AnswerCitation(article_id="40000001", chunk_id=chunk.chunk_id),
            AnswerCitation(article_id="40000002", chunk_id=chunk.chunk_id),
            AnswerCitation(article_id="40000001", chunk_id="not-retrieved"),
        ),
        provider="ollama",
        model="llama3.1",
    )

    summary = build_citation_summary(answer, [chunk])

    assert len(summary.verified) == 1
    assert summary.verified[0].chunk == chunk
    assert summary.unverified_count == 2
    assert summary.verified[0].citation.article_id == "40000001"


def test_citation_source_text_must_match_the_retrieved_passage() -> None:
    chunk = make_chunk("40000001:semantic:0", article_id="40000001")
    answer = GeneratedAnswer(
        answer="Evidence-based response.",
        sufficient_evidence=True,
        citations=(
            AnswerCitation(
                article_id="40000001",
                chunk_id=chunk.chunk_id,
                article_title="A verified title",
                source_text="A different passage.",
            ),
        ),
        provider="ollama",
        model="llama3.1",
    )

    summary = build_citation_summary(answer, [chunk])

    assert summary.verified == ()
    assert summary.unverified_count == 1


def test_display_deduplication_preserves_first_retrieved_occurrence() -> None:
    first = make_chunk("duplicate")
    later = make_chunk("duplicate", text="Different duplicate text")
    unique, removed = deduplicate_display_chunks([first, later])

    assert unique == (first,)
    assert removed == 1


def test_session_state_initialization_preserves_existing_question() -> None:
    state = {"question_text": "My existing query"}
    ensure_session_state(state)

    assert state["question_text"] == "My existing query"
    assert state["retrieval_outcome"] is None


def test_stored_search_results_and_error_clear_stale_evidence() -> None:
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
        message="provider unavailable",
        provider="ollama",
        model="llama3.1",
    )
    state: dict[str, object] = {}
    ensure_session_state(state)

    store_search_results(
        state,
        query="question",
        options=RetrievalOptions(),
        retrieval=retrieval,
        generation=generation,
        subgraph=GraphSubgraph(),
    )
    assert has_results(state)
    assert state["last_query"] == "question"

    store_search_error(state, "Neo4j unavailable")
    assert not has_results(state)
    assert state["retrieval_outcome"] is None
    assert state["generation_outcome"] is None
    assert state["search_error"] == "Neo4j unavailable"

    clear_results(state)
    assert state["search_error"] is None


def test_search_history_is_capped_and_restores_results_without_retrieval() -> None:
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
        message="provider unavailable",
        provider="ollama",
        model="llama3.1",
    )
    state: dict[str, object] = {}
    ensure_session_state(state)

    for index in range(12):
        store_search_results(
            state,
            query=f"question {index}",
            options=RetrievalOptions(),
            retrieval=retrieval,
            generation=generation,
        )

    history = state["search_history"]
    assert len(history) == 10
    entry = history[-1]
    restore_search_history(state, entry)

    assert state["last_query"] == "question 2"
    assert state["retrieval_outcome"] is retrieval
    assert state["generation_outcome"] is generation
    assert state["question_text"] == "question 2"


def test_decomposition_details_are_preserved_in_search_history() -> None:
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
        message="provider unavailable",
        provider="ollama",
        model="llama3.1",
    )
    decomposition = QueryDecompositionResult(
        original_question="Original question?",
        used=True,
        subquestions=("Focused question one?", "Focused question two?"),
        message="Decomposition used.",
    )
    state: dict[str, object] = {}
    ensure_session_state(state)

    store_search_results(
        state,
        query=decomposition.original_question,
        options=RetrievalOptions(),
        retrieval=retrieval,
        generation=generation,
        decomposition=decomposition,
    )
    entry = state["search_history"][0]
    restore_search_history(state, entry)

    assert state["decomposition_result"] == decomposition
    assert state["decompose_query"] is True


def test_evidence_focus_accepts_only_currently_retrieved_chunks() -> None:
    chunk = make_chunk()
    retrieval = RetrievalOutcome(
        result=make_result([chunk]),
        options=RetrievalOptions(),
        elapsed_seconds=0.1,
        duplicates_removed=0,
    )
    state: dict[str, object] = {"retrieval_outcome": retrieval}

    assert set_evidence_focus(state, chunk.chunk_id) is True
    assert state["evidence_focus_chunk_id"] == chunk.chunk_id
    assert set_evidence_focus(state, "not-retrieved") is False


def test_history_panel_uses_on_click_callback_for_restore(monkeypatch) -> None:
    from contextlib import nullcontext

    from app.components import history_panel

    chunk = make_chunk()
    retrieval = RetrievalOutcome(
        result=make_result([chunk]),
        options=RetrievalOptions(mode="graph", top_k=7),
        elapsed_seconds=0.1,
        duplicates_removed=0,
    )
    generation = GenerationOutcome(
        answer=None,
        provider_available=False,
        message="unavailable",
        provider="ollama",
        model="llama3.1",
    )
    state: dict[str, object] = {}
    ensure_session_state(state)
    store_search_results(
        state,
        query="Test question",
        options=RetrievalOptions(mode="graph", top_k=7),
        retrieval=retrieval,
        generation=generation,
    )

    button_calls: list[dict[str, object]] = []

    monkeypatch.setattr(history_panel.st, "expander", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(history_panel.st, "markdown", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(history_panel.st, "caption", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        history_panel.st,
        "button",
        lambda label, **kwargs: button_calls.append({"label": label, **kwargs}) or False,
    )

    history_panel.render_search_history(state)

    assert len(button_calls) == 1
    assert button_calls[0]["on_click"] is restore_search_history
    assert button_calls[0]["args"] == (state, state["search_history"][0])


def test_format_pmid_avoids_duplicate_prefix() -> None:
    assert format_pmid("pmid:21881325") == "PMID 21881325"
    assert format_pmid("PMID:21881325") == "PMID 21881325"
    assert format_pmid("21881325") == "PMID 21881325"
