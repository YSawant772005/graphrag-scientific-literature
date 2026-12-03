"""Tests for Phase 3 vector retrieval, graph expansion, and ranking."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sci_graphrag.config.settings import Settings
from sci_graphrag.graph.neo4j import Neo4jConnectionError
from sci_graphrag.retrieval import GraphRAGRetriever, RetrievalError


class FakeEncoder:
    def __init__(self, vector: np.ndarray | None = None, error: Exception | None = None) -> None:
        self.vector = vector if vector is not None else np.ones((1, 384), dtype=np.float32)
        self.error = error
        self.queries: list[str] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.queries.extend(texts)
        if self.error:
            raise self.error
        return self.vector


class FakeStore:
    def __init__(
        self,
        vector_rows: list[dict[str, Any]] | None = None,
        expansion_rows: list[dict[str, Any]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.vector_rows = vector_rows or []
        self.expansion_rows = expansion_rows or []
        self.error = error
        self.vector_calls: list[tuple[list[float], int]] = []
        self.expansion_calls: list[tuple[list[str], int]] = []

    def vector_search(self, embedding: list[float], *, top_k: int) -> list[dict[str, Any]]:
        self.vector_calls.append((embedding, top_k))
        if self.error:
            raise self.error
        return self.vector_rows

    def expand_chunks_by_entities(
        self,
        seed_chunk_ids: list[str],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        self.expansion_calls.append((seed_chunk_ids, limit))
        return self.expansion_rows


def _vector_row(chunk_id: str, *, article_id: str | None = None) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "article_id": article_id or f"pmid:{chunk_id.split(':')[0]}",
        "text": f"Text for {chunk_id}",
        "embedding": [1.0] * 384,
        "score": 1.0,
    }


def _graph_row(
    chunk_id: str,
    *,
    entities: list[str] | None = None,
    seeds: list[str] | None = None,
    distance: int = 2,
) -> dict[str, Any]:
    return {
        **_vector_row(chunk_id),
        "score": None,
        "shared_entities": entities or ["entity"],
        "source_seed_ids": seeds or ["1:semantic:0000"],
        "shared_entity_count": len(entities or ["entity"]),
        "graph_distance": distance,
    }


def _retriever(
    store: FakeStore,
    *,
    encoder: FakeEncoder | None = None,
    max_depth: int = 2,
) -> tuple[GraphRAGRetriever, FakeEncoder]:
    settings = Settings(_env_file=None)
    settings.graph.max_traversal_depth = max_depth
    settings.graph.max_expanded_chunks = 7
    active_encoder = encoder or FakeEncoder()
    return GraphRAGRetriever(settings, active_encoder, store), active_encoder


def test_query_embedding_vector_search_and_graph_candidates_are_separate() -> None:
    store = FakeStore(
        vector_rows=[_vector_row("1:semantic:0000")],
        expansion_rows=[_graph_row("2:semantic:0000")],
    )
    retriever, encoder = _retriever(store)

    result = retriever.retrieve("  What is the treatment?  ", top_k=2)

    assert encoder.queries == ["What is the treatment?"]
    assert store.vector_calls[0][1] == 2
    assert store.expansion_calls == [(["1:semantic:0000"], 7)]
    assert [chunk.chunk_id for chunk in result.vector_results] == ["1:semantic:0000"]
    assert [chunk.chunk_id for chunk in result.graph_expanded_results] == ["2:semantic:0000"]
    assert {chunk.chunk_id for chunk in result.ranked_results} == {
        "1:semantic:0000",
        "2:semantic:0000",
    }


def test_graph_expansion_respects_maximum_depth() -> None:
    store = FakeStore(vector_rows=[_vector_row("1:semantic:0000")])
    retriever, _ = _retriever(store, max_depth=1)

    result = retriever.retrieve("question")

    assert result.graph_expanded_results == ()
    assert store.expansion_calls == []


def test_duplicate_chunks_are_removed_and_shared_provenance_is_merged() -> None:
    store = FakeStore(
        vector_rows=[
            _vector_row("1:semantic:0000"),
            _vector_row("1:semantic:0000"),
            _vector_row("2:semantic:0000"),
        ],
        expansion_rows=[
            _graph_row(
                "3:semantic:0000",
                entities=["cancer"],
                seeds=["1:semantic:0000"],
            ),
            _graph_row(
                "3:semantic:0000",
                entities=["treatment"],
                seeds=["2:semantic:0000"],
            ),
            _graph_row("1:semantic:0000"),
        ],
    )
    retriever, _ = _retriever(store)

    result = retriever.retrieve("question", top_k=5)

    assert [chunk.chunk_id for chunk in result.vector_results] == [
        "1:semantic:0000",
        "2:semantic:0000",
    ]
    assert len(result.graph_expanded_results) == 1
    expanded = result.graph_expanded_results[0]
    assert expanded.shared_entities == ("cancer", "treatment")
    assert expanded.source_seed_ids == ("1:semantic:0000", "2:semantic:0000")
    assert len({chunk.chunk_id for chunk in result.ranked_results}) == 3


def test_rerank_score_uses_documented_normalized_components() -> None:
    store = FakeStore(
        vector_rows=[_vector_row("1:semantic:0000")],
        expansion_rows=[_graph_row("2:semantic:0000", entities=["a", "b"])],
    )
    retriever, _ = _retriever(store)

    result = retriever.retrieve("question", top_k=2)

    seed = next(chunk for chunk in result.ranked_results if chunk.source == "vector")
    expanded = next(chunk for chunk in result.ranked_results if chunk.source == "graph")
    assert seed.rerank_score == pytest.approx((1.0 + 1.0 + 0.0) / 3.0)
    assert expanded.rerank_score == pytest.approx((1.0 + (1.0 / 3.0) + (2.0 / 3.0)) / 3.0)


def test_retrieval_rejects_bad_query_and_surfaces_encoder_or_database_errors() -> None:
    store = FakeStore()
    retriever, _ = _retriever(store)
    with pytest.raises(ValueError, match="non-empty"):
        retriever.retrieve(" ")

    encoder = FakeEncoder(error=RuntimeError("model unavailable"))
    retriever, _ = _retriever(store, encoder=encoder)
    with pytest.raises(RetrievalError, match="Could not encode"):
        retriever.retrieve("question")

    store = FakeStore(error=Neo4jConnectionError("database unavailable"))
    retriever, _ = _retriever(store)
    with pytest.raises(Neo4jConnectionError, match="database unavailable"):
        retriever.retrieve("question")


def test_invalid_embedding_values_and_expansion_depth_are_rejected() -> None:
    encoder = FakeEncoder(np.full((1, 384), np.nan, dtype=np.float32))
    retriever, _ = _retriever(FakeStore(), encoder=encoder)
    with pytest.raises(RetrievalError, match="non-finite"):
        retriever.retrieve("question")

    store = FakeStore(
        vector_rows=[_vector_row("1:semantic:0000")],
        expansion_rows=[_graph_row("2:semantic:0000", distance=3)],
    )
    retriever, _ = _retriever(store)
    with pytest.raises(RetrievalError, match="traversal depth"):
        retriever.retrieve("question")
