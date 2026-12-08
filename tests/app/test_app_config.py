"""Tests for app configuration and retrieval-option validation."""

from __future__ import annotations

import pytest

from app.services.retrieval_service import RetrievalOptions
from app.utils.config import MAX_TOP_K, MIN_TOP_K, safe_endpoint, validate_top_k


def test_default_retrieval_is_vector_only() -> None:
    options = RetrievalOptions()
    assert options.mode == "vector"
    assert options.top_k == 5
    assert options.expand_graph is False
    assert options.is_experimental is False
    assert "Semantic search" in options.label


def test_graph_option_is_experimental_and_enables_expansion() -> None:
    options = RetrievalOptions(mode="graph", top_k=10)
    assert options.expand_graph is True
    assert options.is_experimental is True
    assert "experimental" in options.label.lower()


@pytest.mark.parametrize("value", [MIN_TOP_K, 5, MAX_TOP_K])
def test_validate_top_k_accepts_bounds(value: int) -> None:
    assert validate_top_k(value) == value


@pytest.mark.parametrize("value", [0, MAX_TOP_K + 1, -1, True, 5.0, "5"])
def test_validate_top_k_rejects_invalid_values(value: object) -> None:
    with pytest.raises(ValueError):
        validate_top_k(value)


def test_retrieval_options_reject_invalid_mode_and_top_k() -> None:
    with pytest.raises(ValueError):
        RetrievalOptions(mode="hybrid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RetrievalOptions(top_k=0)


def test_safe_endpoint_removes_credentials_path_and_query() -> None:
    assert (
        safe_endpoint("http://user:secret@localhost:11434/api?token=hidden#fragment")
        == "http://localhost:11434"
    )


@pytest.mark.parametrize("endpoint", ["localhost:11434", "http://host:99999", "not a url"])
def test_safe_endpoint_does_not_echo_invalid_configuration(endpoint: str) -> None:
    assert safe_endpoint(endpoint) == "Invalid endpoint"


def test_flatten_streamlit_secrets_maps_sections_and_top_level_keys() -> None:
    from app.utils.config import _flatten_secrets

    flattened = _flatten_secrets(
        {
            "OLLAMA_API_KEY": "secret-ollama",
            "NEO4J_PASSWORD": "secret-neo4j",
            "graph": {"uri": "neo4j+s://example.databases.neo4j.io"},
            "llm": {"provider": "ollama", "ollama_model": "gemma4:31b"},
        }
    )

    assert flattened["OLLAMA_API_KEY"] == "secret-ollama"
    assert flattened["NEO4J_PASSWORD"] == "secret-neo4j"
    assert flattened["GRAPHRAG_GRAPH__URI"] == "neo4j+s://example.databases.neo4j.io"
    assert flattened["GRAPHRAG_LLM__PROVIDER"] == "ollama"
    assert flattened["GRAPHRAG_LLM__OLLAMA_MODEL"] == "gemma4:31b"
