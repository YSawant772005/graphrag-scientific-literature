"""Tests for the application retrieval service."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.services.retrieval_service import (
    RetrievalOptions,
    RetrievalService,
    RetrievalServiceError,
    merge_retrieval_outcomes,
)
from sci_graphrag.graph.neo4j import Neo4jConnectionError
from sci_graphrag.retrieval import RetrievalError, RetrievalResult
from tests.app.helpers import make_chunk, make_result


@dataclass
class FakeRetriever:
    result: RetrievalResult | None = None
    error: Exception | None = None
    calls: list[dict[str, object]] | None = None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        expand_graph: bool = True,
    ) -> RetrievalResult:
        if self.calls is None:
            self.calls = []
        self.calls.append({"query": query, "top_k": top_k, "expand_graph": expand_graph})
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


def test_search_uses_vector_only_by_default() -> None:
    chunk = make_chunk()
    retriever = FakeRetriever(result=make_result([chunk]))
    outcome = RetrievalService(retriever).search("  statins and mortality  ")

    assert retriever.calls == [
        {"query": "statins and mortality", "top_k": 5, "expand_graph": False}
    ]
    assert outcome.chunks == (chunk,)
    assert outcome.article_count == 1
    assert outcome.duplicates_removed == 0
    assert outcome.elapsed_seconds >= 0.0


def test_graph_mode_enables_expansion() -> None:
    retriever = FakeRetriever(result=make_result([make_chunk()]))
    RetrievalService(retriever).search(
        "question",
        RetrievalOptions(mode="graph", top_k=3),
    )
    assert retriever.calls is not None
    assert retriever.calls[0]["expand_graph"] is True
    assert retriever.calls[0]["top_k"] == 3


def test_comparison_runs_both_existing_strategies_independently() -> None:
    chunk = make_chunk()
    retriever = FakeRetriever(result=make_result([chunk]))

    comparison = RetrievalService(retriever).compare("question", top_k=7)

    assert retriever.calls == [
        {"query": "question", "top_k": 7, "expand_graph": False},
        {"query": "question", "top_k": 7, "expand_graph": True},
    ]
    assert comparison.vector_only.options.mode == "vector"
    assert comparison.graph_expanded.options.mode == "graph"
    assert comparison.selected("vector") is comparison.vector_only
    assert comparison.selected("graph") is comparison.graph_expanded


def test_duplicate_chunks_are_removed_for_display() -> None:
    first = make_chunk("chunk-a")
    duplicate = make_chunk("chunk-a", rerank=0.1)
    second = make_chunk("chunk-b", article_id="40000002")
    result = make_result(
        [first, duplicate, second, duplicate],
        vector=[first, duplicate, second],
        graph=[second, duplicate],
    )
    outcome = RetrievalService(FakeRetriever(result=result)).search("question")

    assert [chunk.chunk_id for chunk in outcome.chunks] == ["chunk-a", "chunk-b"]
    assert outcome.duplicates_removed == 3


def test_query_results_merge_in_order_and_deduplicate_without_reranking() -> None:
    first = make_chunk("chunk-a")
    shared = make_chunk("chunk-b", article_id="40000002")
    duplicate_shared = make_chunk("chunk-b", article_id="40000002", rerank=0.01)
    last = make_chunk("chunk-c", article_id="40000003")
    options = RetrievalOptions(mode="vector", top_k=3)
    first_outcome = RetrievalService(FakeRetriever(result=make_result([first, shared]))).search(
        "first subquestion", options
    )
    second_outcome = RetrievalService(
        FakeRetriever(result=make_result([duplicate_shared, last]))
    ).search("second subquestion", options)

    merged = merge_retrieval_outcomes(
        [first_outcome, second_outcome],
        original_query="original scientific question",
        options=options,
    )

    assert merged.result.query == "original scientific question"
    assert [chunk.chunk_id for chunk in merged.chunks] == ["chunk-a", "chunk-b", "chunk-c"]
    assert merged.chunks[1] is shared
    assert merged.duplicates_removed == 1


def test_empty_result_is_reported_without_error() -> None:
    outcome = RetrievalService(FakeRetriever(result=make_result([]))).search("question")
    assert outcome.is_empty is True
    assert outcome.article_count == 0
    assert outcome.chunks == ()


@pytest.mark.parametrize("query", ["", "   ", None])
def test_empty_query_is_rejected(query: object) -> None:
    with pytest.raises(RetrievalServiceError, match="non-empty"):
        RetrievalService(FakeRetriever(result=make_result([]))).search(query)  # type: ignore[arg-type]


def test_overlong_query_is_rejected() -> None:
    with pytest.raises(RetrievalServiceError, match="2,000"):
        RetrievalService(FakeRetriever(result=make_result([]))).search("x" * 2_001)


def test_retrieval_error_is_translated() -> None:
    retriever = FakeRetriever(error=RetrievalError("Could not encode the retrieval query."))
    with pytest.raises(RetrievalServiceError, match="Retrieval failed"):
        RetrievalService(retriever).search("question")


def test_neo4j_error_is_translated_to_connection_guidance() -> None:
    retriever = FakeRetriever(error=Neo4jConnectionError("boom"))
    with pytest.raises(RetrievalServiceError, match="Neo4j is unavailable"):
        RetrievalService(retriever).search("question")


def test_unexpected_error_does_not_leak_internal_message() -> None:
    retriever = FakeRetriever(error=RuntimeError("secret internal detail"))
    with pytest.raises(RetrievalServiceError) as error:
        RetrievalService(retriever).search("question")
    assert "secret internal detail" not in str(error.value)
    assert "unexpectedly" in str(error.value)
