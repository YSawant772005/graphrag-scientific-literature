"""NetworkX layout and Plotly rendering for the query-scoped knowledge graph."""

from __future__ import annotations

import math
from collections.abc import Sequence

import networkx as nx
import plotly.graph_objects as go

from app.services.graph_service import GraphSubgraph

NODE_COLORS: dict[str, str] = {
    "article": "#38BDF8",
    "chunk": "#10B981",
    "entity": "#F59E0B",
}
NODE_SIZES: dict[str, int] = {"article": 22, "chunk": 16, "entity": 11}
NODE_LABELS: dict[str, str] = {
    "article": "Article",
    "chunk": "Chunk",
    "entity": "Entity",
}
RELATIONSHIP_COLORS: dict[str, str] = {
    "HAS_CHUNK": "#64748B",
    "MENTIONS": "#38BDF8",
    "SEMANTIC_SIMILAR": "#34D399",
}
RELATIONSHIP_DASHES: dict[str, str] = {
    "HAS_CHUNK": "solid",
    "MENTIONS": "dot",
    "SEMANTIC_SIMILAR": "dash",
}
RELATIONSHIPS = tuple(RELATIONSHIP_COLORS)


def build_network(subgraph: GraphSubgraph) -> nx.Graph:
    """Build an in-memory graph containing only the supplied nodes and edges."""
    graph = nx.Graph()
    for node in subgraph.nodes:
        graph.add_node(
            node.node_id,
            kind=node.kind,
            label=node.label,
            detail=node.detail,
        )
    for edge in subgraph.edges:
        if edge.source not in graph or edge.target not in graph:
            continue
        graph.add_edge(
            edge.source,
            edge.target,
            relationship=edge.relationship,
            detail=edge.detail,
        )
    return graph


def _positions(graph: nx.Graph) -> dict[str, tuple[float, float]]:
    if graph.number_of_nodes() == 0:
        return {}
    if graph.number_of_nodes() == 1:
        node_id = next(iter(graph.nodes))
        return {node_id: (0.0, 0.0)}
    scale = 1.2 / max(1.0, math.sqrt(graph.number_of_nodes()))
    return nx.spring_layout(graph, seed=42, k=scale, iterations=80)


def create_figure(
    subgraph: GraphSubgraph,
    *,
    visible_relationships: Sequence[str] | None = None,
    focused_node_id: str | None = None,
) -> go.Figure | None:
    """Create an interactive Plotly figure, or ``None`` for an empty subgraph."""
    if subgraph.is_empty:
        return None
    graph = build_network(subgraph)
    if graph.number_of_nodes() == 0:
        return None
    positions = _positions(graph)
    focused_nodes: set[str] = set()
    if focused_node_id in graph:
        focused_nodes = {focused_node_id, *graph.neighbors(focused_node_id)}
    visible = (
        set(visible_relationships) if visible_relationships is not None else set(RELATIONSHIPS)
    )

    figure = go.Figure()
    for relationship in RELATIONSHIPS:
        if relationship not in visible:
            continue
        x_values: list[float | None] = []
        y_values: list[float | None] = []
        hover: list[str | None] = []
        for source, target, data in graph.edges(data=True):
            if data.get("relationship") != relationship:
                continue
            source_position = positions.get(source)
            target_position = positions.get(target)
            if source_position is None or target_position is None:
                continue
            x_values.extend([source_position[0], target_position[0], None])
            y_values.extend([source_position[1], target_position[1], None])
            detail = str(data.get("detail", relationship))
            hover.extend([detail, detail, None])
        if not hover:
            continue
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines",
                line={
                    "color": RELATIONSHIP_COLORS[relationship],
                    "width": 1.6,
                    "dash": RELATIONSHIP_DASHES[relationship],
                },
                hoverinfo="text",
                text=hover,
                name=relationship,
                legendgroup="relationships",
                opacity=0.35 if focused_nodes else 0.85,
            )
        )

    for kind in ("article", "chunk", "entity"):
        node_ids = [node_id for node_id, data in graph.nodes(data=True) if data.get("kind") == kind]
        if not node_ids:
            continue
        figure.add_trace(
            go.Scatter(
                x=[positions[node_id][0] for node_id in node_ids],
                y=[positions[node_id][1] for node_id in node_ids],
                mode="markers+text",
                marker={
                    "size": [
                        NODE_SIZES[kind] + 8 if node_id == focused_node_id else NODE_SIZES[kind]
                        for node_id in node_ids
                    ],
                    "color": NODE_COLORS[kind],
                    "line": {"color": "#0F172A", "width": 1.8},
                    "opacity": [1.0 if node_id in focused_nodes else 0.22 for node_id in node_ids]
                    if focused_nodes
                    else 1.0,
                },
                text=[str(graph.nodes[node_id].get("label", node_id)) for node_id in node_ids],
                textposition="top center",
                textfont={"size": 10, "color": "#E2E8F0"},
                hovertext=[
                    str(graph.nodes[node_id].get("detail", "")) or node_id for node_id in node_ids
                ],
                hoverinfo="text",
                name=NODE_LABELS[kind],
                legendgroup="nodes",
            )
        )

    figure.update_layout(
        template="plotly_dark",
        height=540,
        margin={"l": 12, "r": 12, "t": 44, "b": 12},
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "font": {"color": "#CBD5E1", "size": 11},
        },
        hovermode="closest",
        dragmode="pan",
        xaxis={"visible": False, "fixedrange": False},
        yaxis={"visible": False, "fixedrange": False, "scaleanchor": "x", "scaleratio": 1},
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        hoverlabel={"bgcolor": "#1E293B", "font_color": "#F8FAFC", "bordercolor": "#38BDF8"},
    )
    return figure


__all__ = [
    "NODE_COLORS",
    "RELATIONSHIPS",
    "RELATIONSHIP_COLORS",
    "build_network",
    "create_figure",
]
