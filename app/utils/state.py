"""Streamlit-independent session-state helpers.

The functions accept any mutable mapping so they can be unit-tested without importing
Streamlit or starting a browser session.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

from app.services.generation_service import GenerationOutcome
from app.services.graph_service import GraphSubgraph
from app.services.retrieval_service import RetrievalOptions, RetrievalOutcome

STATE_DEFAULTS: dict[str, Any] = {
    "question_text": "",
    "last_query": "",
    "retrieval_options": None,
    "retrieval_outcome": None,
    "generation_outcome": None,
    "graph_subgraph": None,
    "graph_error": None,
    "search_error": None,
}


def ensure_session_state(state: MutableMapping[str, Any]) -> None:
    """Populate missing application keys without overwriting existing values."""
    for key, value in STATE_DEFAULTS.items():
        state.setdefault(key, value)


def store_search_results(
    state: MutableMapping[str, Any],
    *,
    query: str,
    options: RetrievalOptions,
    retrieval: RetrievalOutcome,
    generation: GenerationOutcome,
    subgraph: GraphSubgraph | None = None,
    graph_error: str | None = None,
) -> None:
    """Store one complete search result in session state."""
    state["last_query"] = query
    state["retrieval_options"] = options
    state["retrieval_outcome"] = retrieval
    state["generation_outcome"] = generation
    state["graph_subgraph"] = subgraph
    state["graph_error"] = graph_error
    state["search_error"] = None


def store_search_error(state: MutableMapping[str, Any], message: str) -> None:
    """Store a safe error message and clear prior results."""
    clear_results(state)
    state["search_error"] = message


def clear_results(state: MutableMapping[str, Any]) -> None:
    """Reset result-bearing keys while preserving the user's question text."""
    state["last_query"] = ""
    state["retrieval_options"] = None
    state["retrieval_outcome"] = None
    state["generation_outcome"] = None
    state["graph_subgraph"] = None
    state["graph_error"] = None
    state["search_error"] = None


def has_results(state: MutableMapping[str, Any]) -> bool:
    """Return whether the session currently holds a retrieval result."""
    return isinstance(state.get("retrieval_outcome"), RetrievalOutcome)


__all__ = [
    "STATE_DEFAULTS",
    "clear_results",
    "ensure_session_state",
    "has_results",
    "store_search_error",
    "store_search_results",
]
