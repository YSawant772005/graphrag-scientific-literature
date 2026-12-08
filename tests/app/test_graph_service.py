"""Tests for bounded, read-only Neo4j subgraph retrieval and exploration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from app.services.graph_service import (
    GraphEdge,
    GraphNode,
    GraphService,
    GraphServiceError,
    GraphSubgraph,
    filter_subgraph,
    isolated_node_ids,
    merge_subgraphs,
)
from app.utils.formatting import article_titles_from_subgraph
from sci_graphrag.graph.neo4j import Neo4jConnectionError


class FakeSession:
    def __init__(self, *, title: str = "A study", article_present: bool = True) -> None:
        self.calls: list[tuple[str, Mapping[str, Any] | None]] = []
        self.title = title
        self.article_present = article_present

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
                    "article_id": "40000001" if self.article_present else None,
                    "title": self.title if self.article_present else None,
                    "pub_date": "2024" if self.article_present else None,
                },
                {
                    "chunk_id": "chunk-b",
                    "chunk_article_id": "40000002",
                    "text_preview": "Another passage",
                    "article_id": "40000002" if self.article_present else None,
                    "title": "Another study" if self.article_present else None,
                    "pub_date": "2023" if self.article_present else None,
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


class SearchSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Mapping[str, Any] | None]] = []

    def __enter__(self) -> SearchSession:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def run(self, query: str, parameters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        self.calls.append((query, parameters))
        if "toLower(a.title)" in query:
            return [
                {
                    "article_id": "pmid:1",
                    "title": "Vaccine storage in the cold chain",
                    "pub_date": "1992-03-21",
                }
            ]
        if "toLower(e.name)" in query:
            return [{"name": "vaccine", "type": "ENTITY"}]
        if "STARTS WITH" in query:
            return [
                {
                    "chunk_id": "1571683:semantic:0000",
                    "chunk_article_id": "pmid:1571683",
                    "text_preview": "OBJECTIVE: To assess storage.",
                    "article_id": "pmid:1571683",
                    "title": "Storage of vaccines",
                    "pub_date": "1992",
                }
            ]
        raise AssertionError(f"Unexpected query: {query}")


class ExpandSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Mapping[str, Any] | None]] = []

    def __enter__(self) -> ExpandSession:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def run(self, query: str, parameters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        self.calls.append((query, parameters))
        keys = set((parameters or {}).keys())
        if keys == {"article_id", "neighbor_limit"}:
            return [
                {
                    "chunk_id": "chunk-a",
                    "chunk_article_id": "pmid:1",
                    "text_preview": "First passage",
                    "chunk_text": "First passage full text",
                    "article_id": "pmid:1",
                    "title": "Article one",
                    "pub_date": "2024",
                },
                {
                    "chunk_id": "chunk-b",
                    "chunk_article_id": "pmid:1",
                    "text_preview": "Second passage",
                    "chunk_text": "Second passage full text",
                    "article_id": "pmid:1",
                    "title": "Article one",
                    "pub_date": "2024",
                },
            ]
        if keys == {"chunk_ids", "entity_limit"}:
            return [
                {"chunk_id": "chunk-a", "name": "Condition A", "type": "ENTITY"},
                {"chunk_id": "chunk-b", "name": "Condition B", "type": "ENTITY"},
            ]
        if keys == {"chunk_ids", "edge_limit"}:
            return [{"source": "chunk-a", "target": "chunk-b", "similarity": 0.8}]
        if keys == {"entity_name", "entity_type", "neighbor_limit"}:
            return [
                {
                    "chunk_id": "chunk-a",
                    "chunk_article_id": "pmid:1",
                    "text_preview": "First passage",
                    "article_id": "pmid:1",
                    "title": "Article one",
                    "pub_date": "2024",
                }
            ]
        if keys == {"chunk_id", "neighbor_limit"} and "startNode(r)" in query:
            return [
                {
                    "chunk_id": "chunk-b",
                    "chunk_article_id": "pmid:2",
                    "text_preview": "Neighbour passage",
                    "article_id": "pmid:2",
                    "title": "Article two",
                    "pub_date": "2023",
                    "source": "chunk-a",
                    "target": "chunk-b",
                    "similarity": 0.8,
                }
            ]
        if keys == {"chunk_id", "neighbor_limit"} and "MENTIONS" in query:
            return [{"name": "Condition A", "type": "ENTITY"}]
        if keys == {"chunk_id"}:
            return [
                {
                    "chunk_id": "chunk-a",
                    "chunk_article_id": "pmid:1",
                    "text_preview": "First passage",
                    "chunk_text": "First passage full text",
                    "article_id": "pmid:1",
                    "title": "Article one",
                    "pub_date": "2024",
                }
            ]
        raise AssertionError(f"Unexpected query: {query}")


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
    assert article_node.article_id == "40000001"
    assert article_titles_from_subgraph(subgraph)["40000001"] == title


def test_missing_article_row_does_not_fabricate_a_has_chunk_edge() -> None:
    subgraph = GraphService(FakeConnection(FakeSession(article_present=False))).fetch_subgraph(
        ["chunk-a"]
    )

    assert subgraph.counts_by_kind()["article"] == 0
    assert subgraph.counts_by_relationship()["HAS_CHUNK"] == 0
    assert any(node.kind == "chunk" and node.article_id == "40000001" for node in subgraph.nodes)
    assert all(edge.relationship != "HAS_CHUNK" for edge in subgraph.edges)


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


def test_search_nodes_returns_bounded_persisted_matches_and_uses_read_only_queries() -> None:
    session = SearchSession()
    nodes = GraphService(FakeConnection(session)).search_nodes("vacc", limit=3)

    assert [node.kind for node in nodes] == ["article", "chunk", "entity"]
    assert nodes[0].article_id == "pmid:1"
    assert nodes[1].chunk_id == "1571683:semantic:0000"
    assert nodes[2].entity_name == "vaccine"
    assert all(
        not any(token in query.upper() for token in ("CREATE ", "MERGE ", "DELETE ", "SET "))
        for query, _ in session.calls
    )
    assert all(parameters["result_limit"] == 3 for _, parameters in session.calls)


def test_search_nodes_validates_query_and_bounds() -> None:
    service = GraphService(FakeConnection(SearchSession()))
    with pytest.raises(ValueError, match="non-empty"):
        service.search_nodes("  ")
    with pytest.raises(ValueError, match="between 1 and"):
        service.search_nodes("vacc", limit=0)
    with pytest.raises(ValueError, match="Unknown node kind"):
        service.search_nodes("vacc", kinds=("study",))  # type: ignore[arg-type]


def test_expand_article_loads_only_its_persisted_neighbourhood() -> None:
    node = GraphNode("article:pmid:1", "article", "Article one", article_id="pmid:1")
    subgraph = GraphService(FakeConnection(ExpandSession())).expand_node(node, max_neighbors=10)

    assert subgraph.counts_by_kind() == {"article": 1, "chunk": 2, "entity": 2}
    assert subgraph.counts_by_relationship() == {
        "HAS_CHUNK": 2,
        "MENTIONS": 2,
        "SEMANTIC_SIMILAR": 1,
    }
    assert all(edge.source != edge.target for edge in subgraph.edges)


def test_expand_chunk_adds_parent_entities_and_semantic_neighbours() -> None:
    node = GraphNode(
        "chunk:chunk-a",
        "chunk",
        "First passage",
        chunk_id="chunk-a",
        article_id="pmid:1",
        chunk_text="First passage full text",
    )
    subgraph = GraphService(FakeConnection(ExpandSession())).expand_node(node, max_neighbors=10)

    kinds = subgraph.counts_by_kind()
    assert kinds["article"] == 2
    assert kinds["chunk"] == 2
    assert kinds["entity"] == 1
    assert subgraph.counts_by_relationship()["SEMANTIC_SIMILAR"] == 1
    assert any(
        edge.source == "chunk:chunk-a" and edge.target == "chunk:chunk-b" for edge in subgraph.edges
    )


def test_expand_entity_links_only_the_selected_entity() -> None:
    node = GraphNode(
        "entity:ENTITY:Condition A",
        "entity",
        "Condition A",
        entity_name="Condition A",
        entity_type="ENTITY",
    )
    subgraph = GraphService(FakeConnection(ExpandSession())).expand_node(node, max_neighbors=10)

    assert subgraph.counts_by_kind()["entity"] == 1
    assert [node.node_id for node in subgraph.nodes if node.kind == "entity"] == [
        "entity:ENTITY:Condition A"
    ]
    assert any(
        edge.relationship == "MENTIONS" and edge.target == node.node_id for edge in subgraph.edges
    )
    assert any(edge.relationship == "HAS_CHUNK" for edge in subgraph.edges)


def test_expand_requires_the_raw_identifier_for_the_selected_kind() -> None:
    service = GraphService(FakeConnection(ExpandSession()))
    with pytest.raises(ValueError, match="no Article identifier"):
        service.expand_node(GraphNode("article:x", "article", "x"))
    with pytest.raises(ValueError, match="A graph node"):
        service.expand_node("not-a-node")  # type: ignore[arg-type]


def test_merge_subgraphs_deduplicates_and_enforces_strict_limits() -> None:
    article = GraphNode("article:1", "article", "Article 1")
    chunk = GraphNode("chunk:1", "chunk", "Passage", chunk_id="1")
    entities = tuple(
        GraphNode(f"entity:ENTITY:E{index}", "entity", f"E{index}") for index in range(30)
    )
    edges = (GraphEdge("article:1", "chunk:1", "HAS_CHUNK"),) + tuple(
        GraphEdge("chunk:1", node.node_id, "MENTIONS") for node in entities
    )
    first = GraphSubgraph(nodes=(article, chunk, *entities), edges=edges)
    merged = merge_subgraphs(first, first, max_nodes=10, max_edges=5)

    assert merged.node_count == 10
    assert merged.edge_count == 5
    assert merged.truncated is True
    assert any(node.kind == "article" for node in merged.nodes)
    assert any(node.kind == "chunk" for node in merged.nodes)
    assert len({node.node_id for node in merged.nodes}) == merged.node_count
    assert len({(edge.source, edge.target, edge.relationship) for edge in merged.edges}) == 5


def test_filter_subgraph_keeps_selected_kinds_and_explains_isolated_nodes() -> None:
    subgraph = GraphSubgraph(
        nodes=(
            GraphNode("article:1", "article", "Article 1"),
            GraphNode("chunk:1", "chunk", "Passage"),
            GraphNode("entity:ENTITY:A", "entity", "A"),
        ),
        edges=(
            GraphEdge("article:1", "chunk:1", "HAS_CHUNK"),
            GraphEdge("chunk:1", "entity:ENTITY:A", "MENTIONS"),
        ),
    )
    chunks_only = filter_subgraph(subgraph, kinds=("chunk",), relationships=("MENTIONS",))

    assert [node.kind for node in chunks_only.nodes] == ["chunk"]
    assert chunks_only.edges == ()
    assert isolated_node_ids(chunks_only) == ("chunk:1",)


def test_filter_subgraph_rejects_unknown_values() -> None:
    with pytest.raises(ValueError, match="Unknown node kind"):
        filter_subgraph(GraphSubgraph(), kinds=("study",))
    with pytest.raises(ValueError, match="Unknown relationship"):
        filter_subgraph(GraphSubgraph(), relationships=("LINKED_TO",))
