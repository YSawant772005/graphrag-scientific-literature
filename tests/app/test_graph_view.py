"""Tests for converting the bounded Neo4j subgraph into an interactive figure."""

from __future__ import annotations

from app.services.graph_service import GraphEdge, GraphNode, GraphSubgraph
from app.visualization.graph_view import (
    RELATIONSHIP_DASHES,
    build_network,
    create_figure,
    layered_positions,
    node_id_from_selection,
    short_label,
)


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


def test_layered_layout_places_articles_chunks_and_entities_in_columns() -> None:
    subgraph = GraphSubgraph(
        nodes=(
            GraphNode("article:1", "article", "Article one"),
            GraphNode("chunk:1", "chunk", "Passage one"),
            GraphNode("entity:ENTITY:A", "entity", "Entity A"),
        ),
        edges=(
            GraphEdge("article:1", "chunk:1", "HAS_CHUNK"),
            GraphEdge("chunk:1", "entity:ENTITY:A", "MENTIONS"),
        ),
    )

    positions = layered_positions(build_network(subgraph))

    assert positions["article:1"][0] < positions["chunk:1"][0] < positions["entity:ENTITY:A"][0]
    assert layered_positions(build_network(subgraph)) == positions


def test_labels_are_hidden_by_default_and_kept_when_requested() -> None:
    subgraph = GraphSubgraph(
        nodes=(
            GraphNode("article:1", "article", "Article one"),
            GraphNode("chunk:1", "chunk", "Passage one"),
        ),
        edges=(GraphEdge("article:1", "chunk:1", "HAS_CHUNK"),),
    )

    hidden = create_figure(subgraph)
    shown = create_figure(subgraph, show_labels=True)
    selected = create_figure(subgraph, selected_node_id="chunk:1")

    assert hidden is not None and shown is not None and selected is not None
    chunk_hidden = next(trace for trace in hidden.data if trace.name == "Chunk")
    chunk_shown = next(trace for trace in shown.data if trace.name == "Chunk")
    chunk_selected = next(trace for trace in selected.data if trace.name == "Chunk")
    assert list(chunk_hidden.text) == [""]
    assert list(chunk_shown.text) == ["Passage one"]
    assert list(chunk_selected.text) == ["Passage one"]


def test_relationship_traces_use_distinct_dash_styles_and_colors() -> None:
    subgraph = GraphSubgraph(
        nodes=(
            GraphNode("article:1", "article", "Article one"),
            GraphNode("chunk:1", "chunk", "Passage one"),
            GraphNode("chunk:2", "chunk", "Passage two"),
            GraphNode("entity:ENTITY:A", "entity", "Entity A"),
        ),
        edges=(
            GraphEdge("article:1", "chunk:1", "HAS_CHUNK"),
            GraphEdge("chunk:1", "entity:ENTITY:A", "MENTIONS"),
            GraphEdge("chunk:1", "chunk:2", "SEMANTIC_SIMILAR"),
        ),
    )

    figure = create_figure(subgraph)

    assert figure is not None
    edge_traces = {trace.name: trace for trace in figure.data if trace.name in RELATIONSHIP_DASHES}
    assert set(edge_traces) == set(RELATIONSHIP_DASHES)
    assert {name: trace.line.dash for name, trace in edge_traces.items()} == RELATIONSHIP_DASHES
    assert len({trace.line.color for trace in edge_traces.values()}) == 3


def test_short_label_hides_internal_chunk_ids_and_truncates_long_text() -> None:
    label = short_label(
        "chunk",
        "1571683:semantic:0000",
        chunk_text="A long passage " * 20,
        limit=24,
    )

    assert "1571683:semantic:0000" not in label
    assert label.endswith("…")
    assert len(label) <= 24


def test_zoom_and_revision_are_respected_in_axis_ranges() -> None:
    subgraph = GraphSubgraph(
        nodes=(GraphNode("article:1", "article", "Article one"),),
    )

    wide = create_figure(subgraph, zoom=2.0, view_revision=3)
    close = create_figure(subgraph, zoom=0.5, view_revision=4)

    assert wide is not None and close is not None
    wide_span = wide.layout.xaxis.range[1] - wide.layout.xaxis.range[0]
    close_span = close.layout.xaxis.range[1] - close.layout.xaxis.range[0]
    assert wide_span > close_span
    assert wide.layout.uirevision == "graph-view-3"
    assert close.layout.uirevision == "graph-view-4"


def test_selection_event_yields_the_clicked_node_id() -> None:
    event = {
        "selection": {
            "points": [
                {"curve_number": 3, "customdata": ["chunk:1571683:semantic:0000"]},
            ]
        }
    }
    assert node_id_from_selection(event) == "chunk:1571683:semantic:0000"
    assert node_id_from_selection({"selection": {"points": []}}) is None
    assert node_id_from_selection(None) is None
    assert node_id_from_selection({"selection": {"points": [{}]}}) is None
