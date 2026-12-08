"""Layered layout and Plotly rendering for bounded knowledge-graph views.

The renderer deliberately hides most labels, uses a stable Article → Chunk → Entity
layout, and keeps node size tied to connectivity. Only the supplied subgraph is
rendered; no full-graph data is requested or embedded in the figure.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import networkx as nx
import plotly.graph_objects as go

from app.services.graph_service import GraphNode, GraphSubgraph

NODE_COLORS: dict[str, str] = {
    "article": "#3B82F6",
    "chunk": "#22C55E",
    "entity": "#F59E0B",
}
NODE_SIZES: dict[str, int] = {"article": 19, "chunk": 14, "entity": 10}
NODE_LABELS: dict[str, str] = {
    "article": "Article",
    "chunk": "Chunk",
    "entity": "Entity",
}
NODE_TEXT_POSITIONS: dict[str, str] = {
    "article": "middle right",
    "chunk": "top center",
    "entity": "middle left",
}
RELATIONSHIP_COLORS: dict[str, str] = {
    "HAS_CHUNK": "#94A3B8",
    "MENTIONS": "#38BDF8",
    "SEMANTIC_SIMILAR": "#A78BFA",
}
RELATIONSHIP_DASHES: dict[str, str] = {
    "HAS_CHUNK": "solid",
    "MENTIONS": "dot",
    "SEMANTIC_SIMILAR": "dashdot",
}
RELATIONSHIP_WIDTHS: dict[str, float] = {
    "HAS_CHUNK": 2.0,
    "MENTIONS": 1.2,
    "SEMANTIC_SIMILAR": 1.4,
}
RELATIONSHIPS = tuple(RELATIONSHIP_COLORS)
KIND_ORDER = ("article", "chunk", "entity")
_HIGHLIGHT_COLOR = "#FDE68A"
_SELECTED_COLOR = "#F8FAFC"


def build_network(subgraph: GraphSubgraph) -> nx.Graph:
    """Build an in-memory graph containing only the supplied nodes and edges."""
    graph = nx.Graph()
    for node in subgraph.nodes:
        graph.add_node(
            node.node_id,
            kind=node.kind,
            label=node.label,
            detail=node.detail,
            article_id=node.article_id,
            article_title=node.article_title,
            chunk_id=node.chunk_id,
            chunk_text=node.chunk_text,
            entity_name=node.entity_name,
            entity_type=node.entity_type,
            pub_date=node.pub_date,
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


def _node_kind(graph: nx.Graph, node_id: str) -> str:
    return str(graph.nodes[node_id].get("kind", "chunk"))


def _label(graph: nx.Graph, node_id: str) -> str:
    return str(graph.nodes[node_id].get("label", node_id))


def layered_positions(graph: nx.Graph) -> dict[str, tuple[float, float]]:
    """Return a deterministic three-layer Article → Chunk → Entity layout.

    Nodes are ordered within each layer using repeated barycentric sweeps over their
    cross-layer neighbours. This keeps connected groups close without the dense centre
    produced by an unconstrained spring layout.
    """
    if graph.number_of_nodes() == 0:
        return {}
    if graph.number_of_nodes() == 1:
        return {next(iter(graph.nodes)): (0.0, 0.0)}

    present = [kind for kind in KIND_ORDER if any(_node_kind(graph, n) == kind for n in graph)]
    layers: dict[str, list[str]] = {
        kind: sorted(
            (node for node in graph.nodes if _node_kind(graph, node) == kind),
            key=lambda node: (_label(graph, node).casefold(), node),
        )
        for kind in present
    }
    max_layer = max(len(ids) for ids in layers.values())
    step = 2.0 / max(1, max_layer - 1)

    y: dict[str, float] = {}
    for ids in layers.values():
        count = len(ids)
        top = (count - 1) * step / 2
        for index, node in enumerate(ids):
            y[node] = top - index * step

    for iteration in range(5):
        order = present if iteration % 2 == 0 else list(reversed(present))
        for kind in order:
            ids = layers[kind]
            kind_index = present.index(kind)
            adjacent = {
                candidate
                for candidate in present
                if abs(present.index(candidate) - kind_index) <= 1 and candidate != kind
            }
            scores: dict[str, float] = {}
            for node in ids:
                neighbor_values = [
                    y[neighbor]
                    for neighbor in graph.neighbors(node)
                    if neighbor in y
                    and _node_kind(graph, neighbor) in adjacent
                    and _node_kind(graph, neighbor) != kind
                ]
                scores[node] = (
                    sum(neighbor_values) / len(neighbor_values) if neighbor_values else y[node]
                )
            ids.sort(key=lambda node: (scores[node], _label(graph, node).casefold(), node))
            count = len(ids)
            top = (count - 1) * step / 2
            for index, node in enumerate(ids):
                y[node] = top - index * step

    if len(present) == 1:
        x_by_kind = {present[0]: 0.0}
    else:
        span = 1.55
        x_by_kind = {
            kind: -span + (2 * span * index / (len(present) - 1))
            for index, kind in enumerate(present)
        }
    return {node: (x_by_kind[_node_kind(graph, node)], y[node]) for node in graph.nodes}


def short_label(
    kind: str,
    label: str,
    *,
    chunk_text: str | None = None,
    limit: int | None = None,
    prefix: bool = False,
) -> str:
    """Return a concise display label without exposing internal Chunk IDs."""
    maximum = limit or {"article": 36, "chunk": 30, "entity": 24}.get(kind, 28)
    text = " ".join((chunk_text or label or "").split())
    if len(text) > maximum:
        text = text[: maximum - 1].rstrip() + "…"
    if prefix:
        return f"{kind.title()}: {text}"
    return text


def _node_hover(node: Mapping[str, Any], node_id: str) -> str:
    kind = str(node.get("kind", "node")).title()
    label = str(node.get("label") or node_id)
    detail = str(node.get("detail") or "")
    lines = [f"{kind}: {label}"]
    if detail and detail not in label:
        lines.append(detail)
    return "<br>".join(lines)


def _axis_range(values: Sequence[float], *, zoom: float) -> list[float]:
    if not values:
        return [-1.0, 1.0]
    low, high = min(values), max(values)
    if math.isclose(low, high):
        low -= 0.5
        high += 0.5
    center = (low + high) / 2
    half = max(0.45, (high - low) / 2 + 0.35) * max(0.2, min(zoom, 6.0))
    return [center - half, center + half]


def create_figure(
    subgraph: GraphSubgraph,
    *,
    visible_relationships: Sequence[str] | None = None,
    visible_kinds: Sequence[str] | None = None,
    focused_node_id: str | None = None,
    selected_node_id: str | None = None,
    emphasized_node_ids: Collection[str] = (),
    show_labels: bool = False,
    zoom: float = 1.0,
    view_revision: int = 0,
    height: int = 580,
) -> go.Figure | None:
    """Create an interactive Plotly figure, or ``None`` when nothing is visible."""
    if subgraph.is_empty:
        return None
    graph = build_network(subgraph)
    active_kinds = set(KIND_ORDER if visible_kinds is None else visible_kinds)
    graph.remove_nodes_from(
        [node for node in graph.nodes if _node_kind(graph, node) not in active_kinds]
    )
    if graph.number_of_nodes() == 0:
        return None

    positions = layered_positions(graph)
    selected = selected_node_id if selected_node_id in graph else None
    focused = focused_node_id if focused_node_id in graph else None
    active_node = selected or focused
    neighborhood: set[str] = set()
    if active_node is not None:
        neighborhood = {active_node, *graph.neighbors(active_node)}

    visible = (
        set(visible_relationships) if visible_relationships is not None else set(RELATIONSHIPS)
    )
    emphasized = {node_id for node_id in emphasized_node_ids if node_id in graph}
    degrees = dict(graph.degree)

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
            detail = str(data.get("detail") or relationship)
            label = f"{relationship} · {detail}"
            hover.extend([label, label, None])
        if not hover:
            continue
        figure.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines",
                line={
                    "color": RELATIONSHIP_COLORS[relationship],
                    "width": RELATIONSHIP_WIDTHS[relationship],
                    "dash": RELATIONSHIP_DASHES[relationship],
                },
                hoverinfo="text",
                text=hover,
                name=relationship,
                legendgroup="relationships",
                opacity=0.35 if active_node is not None else 0.75,
            )
        )

    for kind in KIND_ORDER:
        node_ids = [node_id for node_id in graph.nodes if _node_kind(graph, node_id) == kind]
        if not node_ids:
            continue
        node_ids.sort()
        sizes: list[float] = []
        line_colors: list[str] = []
        line_widths: list[float] = []
        opacities: list[float] = []
        texts: list[str] = []
        hover_text: list[str] = []
        for node_id in node_ids:
            data = graph.nodes[node_id]
            degree = degrees.get(node_id, 0)
            size = NODE_SIZES[kind] + min(11.0, 2.3 * math.sqrt(degree))
            if node_id == active_node:
                size += 6
            elif node_id in emphasized:
                size += 2
            sizes.append(size)

            if node_id == selected:
                line_colors.append(_SELECTED_COLOR)
                line_widths.append(3.0)
            elif node_id in emphasized:
                line_colors.append(_HIGHLIGHT_COLOR)
                line_widths.append(2.4)
            else:
                line_colors.append("#0F172A")
                line_widths.append(1.2)

            if active_node is not None:
                opacities.append(1.0 if node_id in neighborhood else 0.22)
            elif degree == 0:
                opacities.append(0.62)
            else:
                opacities.append(1.0)

            label = short_label(
                kind,
                str(data.get("label") or node_id),
                chunk_text=(
                    str(data["chunk_text"]) if data.get("chunk_text") is not None else None
                ),
            )
            if show_labels or node_id in {selected, focused}:
                texts.append(label)
            else:
                texts.append("")
            hover_text.append(_node_hover(data, node_id))

        figure.add_trace(
            go.Scatter(
                x=[positions[node_id][0] for node_id in node_ids],
                y=[positions[node_id][1] for node_id in node_ids],
                mode="markers+text",
                marker={
                    "size": sizes,
                    "color": NODE_COLORS[kind],
                    "line": {"color": line_colors, "width": line_widths},
                    "opacity": opacities,
                },
                text=texts,
                textposition=NODE_TEXT_POSITIONS[kind],
                textfont={"size": 11, "color": "#E2E8F0"},
                hovertext=hover_text,
                hoverinfo="text",
                customdata=[[node_id] for node_id in node_ids],
                name=NODE_LABELS[kind],
                legendgroup="nodes",
            )
        )

    x_values = [position[0] for position in positions.values()]
    y_values = [position[1] for position in positions.values()]
    figure.update_layout(
        template="plotly_dark",
        height=height,
        margin={"l": 10, "r": 10, "t": 46, "b": 10},
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "font": {"color": "#CBD5E1", "size": 11},
        },
        hovermode="closest",
        clickmode="event+select",
        dragmode="pan",
        uirevision=f"graph-view-{view_revision}",
        xaxis={
            "visible": False,
            "fixedrange": False,
            "range": _axis_range(x_values, zoom=zoom),
        },
        yaxis={
            "visible": False,
            "fixedrange": False,
            "range": _axis_range(y_values, zoom=zoom),
            "scaleanchor": "x",
            "scaleratio": 1,
            "constrain": "domain",
        },
        paper_bgcolor="#0B1220",
        plot_bgcolor="#0B1220",
        hoverlabel={
            "bgcolor": "#1E293B",
            "font_color": "#F8FAFC",
            "bordercolor": "#38BDF8",
        },
    )
    return figure


def node_id_from_selection(event: Any) -> str | None:
    """Extract the clicked node identifier from a Streamlit Plotly selection event."""
    if event is None:
        return None
    selection: Any = getattr(event, "selection", None)
    if selection is None and isinstance(event, Mapping):
        selection = event.get("selection")
    if selection is None:
        return None
    points: Any = getattr(selection, "points", None)
    if points is None and isinstance(selection, Mapping):
        points = selection.get("points")
    if not points:
        return None
    for point in points:
        customdata = (
            point.get("customdata")
            if isinstance(point, Mapping)
            else getattr(point, "customdata", None)
        )
        if isinstance(customdata, (list, tuple)):
            customdata = customdata[0] if customdata else None
        if isinstance(customdata, str) and customdata:
            return customdata
    return None


def node_from_id(subgraph: GraphSubgraph, node_id: str) -> GraphNode | None:
    """Return the node with this identifier from the supplied bounded subgraph."""
    for node in subgraph.nodes:
        if node.node_id == node_id:
            return node
    return None


__all__ = [
    "KIND_ORDER",
    "NODE_COLORS",
    "NODE_SIZES",
    "RELATIONSHIPS",
    "RELATIONSHIP_COLORS",
    "RELATIONSHIP_DASHES",
    "build_network",
    "create_figure",
    "layered_positions",
    "node_from_id",
    "node_id_from_selection",
    "short_label",
]
