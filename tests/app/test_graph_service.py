"""Tests for bounded, read-only Neo4j subgraph retrieval."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from app.services.graph_service import GraphService, GraphServiceError
from app.utils.formatting import article_titles_from_subgraph
from sci_graphrag.graph.neo4j import Neo4jConnectionError


class FakeSession:
    def __init__(self, *, title: str = "A study") -> None:
        self.calls: list[tuple[str, Mapping[str, Any] | None]] = []
        self.title = title

    def __enter__(self) -> FakeSession:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def run(self, query: str, parameters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        self.calls.append((query, parameters))
        if "c.article_id AS chunk_article_id" in query:
            return [
                {
                    "chunk_id": "chunk-a",
                    "chunk_article_id": "40000001",
                    "text_preview": "Evidence passage",
                    "article_id": "40000001",
                    "title": self.title,
                    "pub_date": "2024",
                },
                {
                    "chunk_id": "chunk-b",
                    "chunk_article_id": "40000002",
                    "text_preview": "Another passage",
                    "article_id": "40000002",
                    "title": "Another study",
                    "pub_date": "2023",
                },
            ]
        if "e.name AS name" in query:
            return [
                {"chunk_id": "chunk-a", "name": "Condition A", "type": "ENTITY"},
                {"chunk_id": "chunk-b", "name": "Condition A", "type": "ENTITY"},
            ]
        if "r.cosine_similarity AS similarity" in query:
            return [{"source": "chunk-a", "target": "chunk-b", "similarity": 0.91}]
        raise AssertionError(f"Unexpected query: {query}")


class FakeConnection:
    def __init__(self, session: FakeSession | None = None, error: Exception | None = None) -> None:
        self.session = session or FakeSession()
        self.error = error

    def read_session(self) -> FakeSession:
        if self.error is not None:
            raise self.error
        return self.session


def test_fetch_subgraph_maps_only_persisted_relationships() -> None:
    session = FakeSession()
    subgraph = GraphService(FakeConnection(session)).fetch_subgraph(
        ["chunk-a", "chunk-a", "chunk-b"]
    )

    assert subgraph.counts_by_kind() == {"article": 2, "chunk": 2, "entity": 1}
    assert subgraph.counts_by_relationship() == {
        "HAS_CHUNK": 2,
        "MENTIONS": 2,
        "SEMANTIC_SIMILAR": 1,
    }
    assert subgraph.node_count == 5
    assert subgraph.edge_count == 5
    assert len(session.calls) == 3
    assert all(
        not any(token in query.upper() for token in ("CREATE ", "MERGE ", "DELETE ", "SET "))
        for query, _ in session.calls
    )
    assert session.calls[0][1] == {"chunk_ids": ["chunk-a", "chunk-b"]}


def test_full_persisted_article_title_is_preserved_for_generation_context() -> None:
    title = "A long scientific article title that exceeds the graph display label limit"
    subgraph = GraphService(FakeConnection(FakeSession(title=title))).fetch_subgraph(["chunk-a"])
    article_node = next(node for node in subgraph.nodes if node.kind == "article")

    assert len(article_node.label) < len(title)
    assert article_node.article_title == title
    assert article_titles_from_subgraph(subgraph)["40000001"] == title


def test_empty_chunk_list_does_not_open_neo4j_session() -> None:
    subgraph = GraphService(FakeConnection(error=Neo4jConnectionError("offline"))).fetch_subgraph(
        []
    )
    assert subgraph.is_empty


def test_neo4j_unavailable_is_reported_as_graph_service_error() -> None:
    service = GraphService(FakeConnection(error=Neo4jConnectionError("offline")))
    with pytest.raises(GraphServiceError, match="could not connect"):
        service.fetch_subgraph(["chunk-a"])


def test_subgraph_query_and_bounds_are_validated() -> None:
    service = GraphService(FakeConnection())
    with pytest.raises(ValueError, match="At most 50"):
        service.fetch_subgraph([f"chunk-{index}" for index in range(51)])
    with pytest.raises(ValueError, match="max_entities"):
        service.fetch_subgraph(["chunk-a"], max_entities=0)


def test_subgraph_marks_entity_limit_as_truncated() -> None:
    subgraph = GraphService(FakeConnection()).fetch_subgraph(["chunk-a"], max_entities=2)
    assert subgraph.truncated is True
