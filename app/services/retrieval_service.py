"""Application-level retrieval orchestration on top of the production retriever.

This module does not re-implement vector search, graph expansion, or ranking. It
validates user input, calls :class:`sci_graphrag.retrieval.GraphRAGRetriever`, removes
duplicate display rows, and translates expected failures into safe messages for the UI.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from app.utils.config import DEFAULT_TOP_K, validate_top_k
from sci_graphrag.graph.neo4j import Neo4jConnectionError
from sci_graphrag.retrieval import RetrievalError, RetrievalResult, RetrievedChunk

RetrievalMode = Literal["vector", "graph"]

MODE_LABELS: dict[RetrievalMode, str] = {
    "vector": "Semantic search (recommended)",
    "graph": "Graph-expanded (experimental)",
}
MAX_QUERY_LENGTH = 2_000


class RetrievalServiceError(RuntimeError):
    """Raised when a user query cannot be answered by the configured retriever."""


@dataclass(frozen=True)
class RetrievalOptions:
    """Validated user-facing retrieval settings.

    The default is vector-only because Phase 4 evaluation showed that the current
    production graph reranker reduces ranking quality. Graph-expanded retrieval stays
    available for inspection but is explicitly labelled experimental.
    """

    mode: RetrievalMode = "vector"
    top_k: int = DEFAULT_TOP_K

    def __post_init__(self) -> None:
        if self.mode not in MODE_LABELS:
            raise ValueError("Retrieval mode must be 'vector' or 'graph'.")
        validate_top_k(self.top_k)

    @property
    def expand_graph(self) -> bool:
        """Return whether the existing graph-expansion path should be enabled."""
        return self.mode == "graph"

    @property
    def label(self) -> str:
        """Return a display label for the selected strategy."""
        return MODE_LABELS[self.mode]

    @property
    def is_experimental(self) -> bool:
        """Return whether the selected strategy is the experimental graph path."""
        return self.mode == "graph"


@dataclass(frozen=True)
class RetrievalOutcome:
    """A retrieval response plus display-safe metadata."""

    result: RetrievalResult
    options: RetrievalOptions
    elapsed_seconds: float
    duplicates_removed: int

    @property
    def chunks(self) -> tuple[RetrievedChunk, ...]:
        """Return the final ranked chunks."""
        return self.result.ranked_results

    @property
    def article_count(self) -> int:
        """Return the number of distinct Articles represented in the ranked chunks."""
        return len({chunk.article_id for chunk in self.chunks})

    @property
    def is_empty(self) -> bool:
        """Return whether retrieval produced no ranked evidence."""
        return not self.chunks


@dataclass(frozen=True)
class RetrievalComparison:
    """Independent production-pipeline outcomes for both supported strategies."""

    vector_only: RetrievalOutcome
    graph_expanded: RetrievalOutcome

    def selected(self, mode: RetrievalMode) -> RetrievalOutcome:
        """Return the outcome selected for answer generation and graph context."""
        return self.vector_only if mode == "vector" else self.graph_expanded


def merge_retrieval_outcomes(
    outcomes: Sequence[RetrievalOutcome],
    *,
    original_query: str,
    options: RetrievalOptions,
) -> RetrievalOutcome:
    """Merge sequential query results in retrieval order without applying new ranking."""
    if not outcomes:
        raise ValueError("At least one retrieval outcome is required.")
    if any(outcome.options != options for outcome in outcomes):
        raise ValueError("Merged retrieval outcomes must use the same strategy and top-k.")

    raw_ranked = tuple(chunk for outcome in outcomes for chunk in outcome.chunks)
    ranked, cross_query_duplicates = _deduplicate_chunks(raw_ranked)
    vector_results, _ = _deduplicate_chunks(
        tuple(chunk for outcome in outcomes for chunk in outcome.result.vector_results)
    )
    graph_results, _ = _deduplicate_chunks(
        tuple(chunk for outcome in outcomes for chunk in outcome.result.graph_expanded_results)
    )
    merged_result = replace(
        outcomes[0].result,
        query=original_query,
        vector_results=vector_results,
        graph_expanded_results=graph_results,
        ranked_results=ranked,
    )
    return RetrievalOutcome(
        result=merged_result,
        options=options,
        elapsed_seconds=sum(outcome.elapsed_seconds for outcome in outcomes),
        duplicates_removed=sum(outcome.duplicates_removed for outcome in outcomes)
        + cross_query_duplicates,
    )


class RetrieverProtocol(Protocol):
    """The subset of the production retriever used by the application."""

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        expand_graph: bool = True,
    ) -> RetrievalResult: ...


def _deduplicate_chunks(
    chunks: tuple[RetrievedChunk, ...],
) -> tuple[tuple[RetrievedChunk, ...], int]:
    seen: set[str] = set()
    unique: list[RetrievedChunk] = []
    removed = 0
    for chunk in chunks:
        if chunk.chunk_id in seen:
            removed += 1
            continue
        seen.add(chunk.chunk_id)
        unique.append(chunk)
    return tuple(unique), removed


def _normalize_result(result: RetrievalResult) -> tuple[RetrievalResult, int]:
    vector_results, vector_removed = _deduplicate_chunks(result.vector_results)
    graph_results, graph_removed = _deduplicate_chunks(result.graph_expanded_results)
    ranked_results, ranked_removed = _deduplicate_chunks(result.ranked_results)
    normalized = replace(
        result,
        vector_results=vector_results,
        graph_expanded_results=graph_results,
        ranked_results=ranked_results,
    )
    return normalized, vector_removed + graph_removed + ranked_removed


def _safe_error_message(exc: Exception) -> str:
    if isinstance(exc, Neo4jConnectionError):
        return (
            "Neo4j is unavailable. Check that the database is running, the Bolt endpoint "
            "is correct, and credentials are configured."
        )
    if isinstance(exc, RetrievalError):
        return f"Retrieval failed: {exc}"
    if isinstance(exc, ValueError):
        return str(exc)
    return "Retrieval failed unexpectedly. Check the application logs for details."


class RetrievalService:
    """Validate queries and invoke the injected production retriever."""

    def __init__(self, retriever: RetrieverProtocol) -> None:
        self.retriever = retriever

    def search(
        self,
        query: str,
        options: RetrievalOptions | None = None,
    ) -> RetrievalOutcome:
        """Retrieve evidence for a non-empty scientific question."""
        active_options = options or RetrievalOptions()
        if not isinstance(query, str) or not query.strip():
            raise RetrievalServiceError("Enter a non-empty scientific question.")
        normalized_query = query.strip()
        if len(normalized_query) > MAX_QUERY_LENGTH:
            raise RetrievalServiceError("The question must be 2,000 characters or fewer.")

        started = time.perf_counter()
        try:
            result = self.retriever.retrieve(
                normalized_query,
                top_k=active_options.top_k,
                expand_graph=active_options.expand_graph,
            )
        except (Neo4jConnectionError, RetrievalError, ValueError, RuntimeError) as exc:
            raise RetrievalServiceError(_safe_error_message(exc)) from exc
        elapsed = time.perf_counter() - started

        normalized_result, removed = _normalize_result(result)
        return RetrievalOutcome(
            result=normalized_result,
            options=active_options,
            elapsed_seconds=elapsed,
            duplicates_removed=removed,
        )

    def compare(self, query: str, *, top_k: int = DEFAULT_TOP_K) -> RetrievalComparison:
        """Run both existing strategies independently without changing their ranking."""
        return RetrievalComparison(
            vector_only=self.search(query, RetrievalOptions(mode="vector", top_k=top_k)),
            graph_expanded=self.search(query, RetrievalOptions(mode="graph", top_k=top_k)),
        )


__all__ = [
    "MODE_LABELS",
    "MAX_QUERY_LENGTH",
    "RetrievalMode",
    "RetrievalComparison",
    "RetrievalOptions",
    "RetrievalOutcome",
    "RetrievalService",
    "RetrievalServiceError",
    "RetrieverProtocol",
    "merge_retrieval_outcomes",
]
