"""Tests for converting the bounded Neo4j subgraph into an interactive figure."""

from __future__ import annotations

from app.services.graph_service import GraphEdge, GraphNode, GraphSubgraph
from app.visualization.graph_view import build_network, create_figure


def test_graph_view_uses_only_provided_nodes_and_edges() -> None:
    subgraph = GraphSubgraph(
        nodes=(
            GraphNode("article:1", "article", "PMID 1"),
            GraphNode("chunk:1", "chunk", "Chunk 1"),
            GraphNode("entity:ENTITY:A", "entity", "A"),
        ),
        edges=(
            GraphEdge("article:1", "chunk:1", "HAS_CHUNK"),
            GraphEdge("chunk:1", "entity:ENTITY:A", "MENTIONS"),
            GraphEdge("chunk:1", "unprovided", "MENTIONS"),
        ),
    )

    graph = build_network(subgraph)
    figure = create_figure(subgraph)

    assert graph.number_of_nodes() == 3
    assert graph.number_of_edges() == 2
    assert figure is not None
    assert len(figure.data) >= 3
    edge_trace = next(trace for trace in figure.data if trace.name == "HAS_CHUNK")
    assert len(edge_trace.x) == len(edge_trace.text)


def test_graph_view_handles_empty_and_filtered_subgraphs() -> None:
    empty = GraphSubgraph()
    isolated = GraphSubgraph(nodes=(GraphNode("article:1", "article", "PMID 1"),))

    assert create_figure(empty) is None
    figure = create_figure(isolated, visible_relationships=[])
    assert figure is not None
    assert len(figure.data) == 1


def test_focused_chunk_highlights_its_neighbors() -> None:
    subgraph = GraphSubgraph(
        nodes=(
            GraphNode("chunk:1", "chunk", "Chunk 1"),
            GraphNode("entity:ENTITY:A", "entity", "A"),
            GraphNode("chunk:2", "chunk", "Chunk 2"),
        ),
        edges=(GraphEdge("chunk:1", "entity:ENTITY:A", "MENTIONS"),),
    )

    figure = create_figure(subgraph, focused_node_id="chunk:1")

    assert figure is not None
    chunk_trace = next(trace for trace in figure.data if trace.name == "Chunk")
    assert list(chunk_trace.marker.opacity) == [1.0, 0.22]
