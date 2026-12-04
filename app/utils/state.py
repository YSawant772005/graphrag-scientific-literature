"""Streamlit-independent session-state helpers.

The functions accept any mutable mapping so they can be unit-tested without importing
Streamlit or starting a browser session.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass, replace
from typing import Any

from app.services.generation_service import GenerationOutcome
from app.services.graph_service import GraphSubgraph
from app.services.query_decomposition import QueryDecompositionResult
from app.services.retrieval_service import (
    RetrievalComparison,
    RetrievalOptions,
    RetrievalOutcome,
)
from app.utils.config import DEFAULT_TOP_K

MAX_SEARCH_HISTORY = 10


@dataclass(frozen=True)
class SearchHistoryEntry:
    """One successful search and its in-session result snapshot."""

    query: str
    options: RetrievalOptions
    retrieval: RetrievalOutcome
    generation: GenerationOutcome
    subgraph: GraphSubgraph | None
    graph_error: str | None
    comparison: RetrievalComparison | None
    decomposition: QueryDecompositionResult | None = None


STATE_DEFAULTS: dict[str, Any] = {
    "question_text": "",
    "last_query": "",
    "retrieval_options": None,
    "retrieval_outcome": None,
    "retrieval_comparison": None,
    "decomposition_result": None,
    "generation_outcome": None,
    "graph_subgraph": None,
    "graph_error": None,
    "search_error": None,
    "search_history": None,
    "evidence_focus_chunk_id": None,
    "graph_focus_chunk": "All retrieved chunks",
    "graph_selected_node": None,
    "retrieval_mode": "vector",
    "top_k": DEFAULT_TOP_K,
    "compare_strategies": False,
    "decompose_query": False,
}


def ensure_session_state(state: MutableMapping[str, Any]) -> None:
    """Populate missing application keys without overwriting existing values."""
    for key, value in STATE_DEFAULTS.items():
        if key not in state:
            state[key] = [] if key == "search_history" else value


def store_search_results(
    state: MutableMapping[str, Any],
    *,
    query: str,
    options: RetrievalOptions,
    retrieval: RetrievalOutcome,
    generation: GenerationOutcome,
    subgraph: GraphSubgraph | None = None,
    graph_error: str | None = None,
    comparison: RetrievalComparison | None = None,
    decomposition: QueryDecompositionResult | None = None,
) -> None:
    """Store one complete search result in session state."""
    state["last_query"] = query
    state["retrieval_options"] = options
    state["retrieval_outcome"] = retrieval
    state["retrieval_comparison"] = comparison
    state["decomposition_result"] = decomposition
    state["generation_outcome"] = generation
    state["graph_subgraph"] = subgraph
    state["graph_error"] = graph_error
    state["search_error"] = None
    state["evidence_focus_chunk_id"] = None
    state["graph_focus_chunk"] = "All retrieved chunks"
    state["graph_selected_node"] = None
    history = list(state.get("search_history", []))
    key = (
        query.strip().casefold(),
        options.mode,
        options.top_k,
        comparison is not None,
        decomposition is not None,
    )
    history = [
        entry
        for entry in history
        if (
            entry.query.strip().casefold(),
            entry.options.mode,
            entry.options.top_k,
            entry.comparison is not None,
            entry.decomposition is not None,
        )
        != key
    ]
    history.insert(
        0,
        SearchHistoryEntry(
            query=query,
            options=options,
            retrieval=retrieval,
            generation=generation,
            subgraph=subgraph,
            graph_error=graph_error,
            comparison=comparison,
            decomposition=decomposition,
        ),
    )
    state["search_history"] = history[:MAX_SEARCH_HISTORY]


def restore_search_history(
    state: MutableMapping[str, Any],
    entry: SearchHistoryEntry,
) -> None:
    """Restore a prior in-session result without repeating retrieval or generation."""
    state["question_text"] = entry.query
    state["last_query"] = entry.query
    state["retrieval_options"] = entry.options
    state["retrieval_mode"] = entry.options.mode
    state["top_k"] = entry.options.top_k
    state["compare_strategies"] = entry.comparison is not None
    state["decompose_query"] = entry.decomposition is not None
    state["retrieval_outcome"] = entry.retrieval
    state["retrieval_comparison"] = entry.comparison
    state["decomposition_result"] = entry.decomposition
    state["generation_outcome"] = entry.generation
    state["graph_subgraph"] = entry.subgraph
    state["graph_error"] = entry.graph_error
    state["search_error"] = None
    state["evidence_focus_chunk_id"] = None
    state["graph_focus_chunk"] = "All retrieved chunks"
    state["graph_selected_node"] = None


def store_generation_outcome(
    state: MutableMapping[str, Any],
    generation: GenerationOutcome,
) -> None:
    """Update the active result and matching history snapshot after generation retry."""
    state["generation_outcome"] = generation
    query = state.get("last_query")
    options = state.get("retrieval_options")
    comparison = state.get("retrieval_comparison")
    decomposition = state.get("decomposition_result")
    if not isinstance(query, str) or not isinstance(options, RetrievalOptions):
        return
    key = (
        query.strip().casefold(),
        options.mode,
        options.top_k,
        comparison is not None,
        decomposition is not None,
    )
    history = list(state.get("search_history", []))
    for index, entry in enumerate(history):
        entry_key = (
            entry.query.strip().casefold(),
            entry.options.mode,
            entry.options.top_k,
            entry.comparison is not None,
            entry.decomposition is not None,
        )
        if entry_key == key:
            history[index] = replace(entry, generation=generation)
            break
    state["search_history"] = history


def set_evidence_focus(
    state: MutableMapping[str, Any],
    chunk_id: str,
) -> bool:
    """Focus only a Chunk present in the current retrieved evidence."""
    retrieval = state.get("retrieval_outcome")
    if not isinstance(retrieval, RetrievalOutcome):
        return False
    if not any(chunk.chunk_id == chunk_id for chunk in retrieval.chunks):
        return False
    state["evidence_focus_chunk_id"] = chunk_id
    return True


def store_search_error(state: MutableMapping[str, Any], message: str) -> None:
    """Store a safe error message and clear prior results."""
    clear_results(state)
    state["search_error"] = message


def clear_results(state: MutableMapping[str, Any]) -> None:
    """Reset result-bearing keys while preserving the user's question text."""
    state["last_query"] = ""
    state["retrieval_options"] = None
    state["retrieval_outcome"] = None
    state["retrieval_comparison"] = None
    state["decomposition_result"] = None
    state["generation_outcome"] = None
    state["graph_subgraph"] = None
    state["graph_error"] = None
    state["search_error"] = None
    state["evidence_focus_chunk_id"] = None
    state["graph_focus_chunk"] = "All retrieved chunks"
    state["graph_selected_node"] = None


def has_results(state: MutableMapping[str, Any]) -> bool:
    """Return whether the session currently holds a retrieval result."""
    return isinstance(state.get("retrieval_outcome"), RetrievalOutcome)


__all__ = [
    "STATE_DEFAULTS",
    "MAX_SEARCH_HISTORY",
    "SearchHistoryEntry",
    "clear_results",
    "ensure_session_state",
    "has_results",
    "restore_search_history",
    "set_evidence_focus",
    "store_generation_outcome",
    "store_search_error",
    "store_search_results",
]
