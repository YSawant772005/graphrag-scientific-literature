"""Shared controls, rendering, and inspection for bounded graph views."""

from __future__ import annotations

from collections.abc import Collection

import streamlit as st

from app.services.graph_service import (
    MAX_EXPANSION_NEIGHBORS,
    NODE_KINDS,
    RELATIONSHIPS,
    GraphNode,
    GraphService,
    GraphServiceError,
    GraphSubgraph,
    filter_subgraph,
    isolated_node_ids,
)
from app.utils.state import expand_graph_view, remember_graph_nodes
from app.visualization.graph_view import (
    create_figure,
    node_id_from_selection,
    short_label,
)
from sci_graphrag.retrieval.graph_reranking import compute_local_subgraph_centrality

_KIND_LABELS = {"article": "Article (blue)", "chunk": "Chunk (green)", "entity": "Entity (orange)"}
_RELATIONSHIP_LABELS = {
    "HAS_CHUNK": "HAS_CHUNK (solid)",
    "MENTIONS": "MENTIONS (dotted)",
    "SEMANTIC_SIMILAR": "SEMANTIC_SIMILAR (dash-dot)",
}


def _zoom_in(zoom_key: str, revision_key: str) -> None:
    current = float(st.session_state.get(zoom_key) or 1.0)
    st.session_state[zoom_key] = max(0.25, round(current * 0.8, 3))
    st.session_state[revision_key] = int(st.session_state.get(revision_key) or 0) + 1


def _zoom_out(zoom_key: str, revision_key: str) -> None:
    current = float(st.session_state.get(zoom_key) or 1.0)
    st.session_state[zoom_key] = min(4.0, round(current * 1.25, 3))
    st.session_state[revision_key] = int(st.session_state.get(revision_key) or 0) + 1


def _reset_view(zoom_key: str, revision_key: str) -> None:
    st.session_state[zoom_key] = 1.0
    st.session_state[revision_key] = int(st.session_state.get(revision_key) or 0) + 1


def _clear_selection(selected_key: str, focus_key: str, clicked_key: str) -> None:
    st.session_state[selected_key] = None
    st.session_state[focus_key] = None
    st.session_state[clicked_key] = None


def _node_sort_key(node: GraphNode) -> tuple[int, str, str]:
    order = {kind: index for index, kind in enumerate(NODE_KINDS)}
    return (order[node.kind], node.label.casefold(), node.node_id)


def _node_option_label(node: GraphNode | None) -> str:
    if node is None:
        return "Choose a node"
    label = short_label(
        node.kind,
        node.label,
        chunk_text=node.chunk_text,
        limit=42,
    )
    return f"{node.kind.title()}: {label}"


def _incident_edges(subgraph: GraphSubgraph, node_id: str) -> list[tuple[str, str, str]]:
    nodes_by_id = {node.node_id: node for node in subgraph.nodes}
    rows: list[tuple[str, str, str]] = []
    for edge in subgraph.edges:
        if edge.source != node_id and edge.target != node_id:
            continue
        source = nodes_by_id.get(edge.source)
        target = nodes_by_id.get(edge.target)
        rows.append(
            (
                _node_option_label(source) if source else edge.source,
                edge.relationship,
                _node_option_label(target) if target else edge.target,
            )
        )
    return rows


def _render_node_inspection(
    node: GraphNode,
    subgraph: GraphSubgraph,
    *,
    key_prefix: str,
    graph_service: GraphService | None,
    expansion_state_key: str | None,
    selected_key: str,
    focus_key: str,
    clicked_key: str,
    revision_key: str,
    expand_error_key: str,
) -> None:
    nodes_by_id = {item.node_id: item for item in subgraph.nodes}
    node_in_view = node.node_id in nodes_by_id
    st.markdown(f"**{node.kind.title()}** · {node.label}")
    if not node_in_view:
        st.info(
            "This node is outside the current visible subgraph. Expand its neighbourhood to "
            "add only its persisted links.",
            icon="ℹ️",
        )

    if node.kind == "article":
        if node.article_title:
            st.write(node.article_title)
        st.caption(
            " · ".join(
                part
                for part in (
                    f"PMID {node.article_id.removeprefix('pmid:')}" if node.article_id else "",
                    node.pub_date or "",
                )
                if part
            )
        )
    elif node.kind == "chunk":
        parent = nodes_by_id.get(f"article:{node.article_id}") if node.article_id else None
        if parent and parent.article_title:
            st.caption(f"Parent article: {parent.article_title}")
        if node.article_id:
            st.caption(f"PMID {node.article_id.removeprefix('pmid:')} · Chunk `{node.chunk_id}`")
        if node.chunk_text:
            st.write(node.chunk_text)
        elif node.detail:
            st.caption(node.detail)
    else:
        st.write(node.entity_name or node.label)
        st.caption(f"Entity type: {node.entity_type or 'ENTITY'}")
        mentions = sum(
            1
            for edge in subgraph.edges
            if edge.target == node.node_id and edge.relationship == "MENTIONS"
        )
        st.caption(
            f"{mentions} mention relationship(s) in this bounded view."
            if mentions
            else "No mention relationship in the current filters."
        )

    incident = _incident_edges(subgraph, node.node_id)
    if incident:
        with st.expander(f"Relationships ({len(incident)})", expanded=False):
            st.dataframe(
                [
                    {"source": source, "relationship": relationship, "target": target}
                    for source, relationship, target in incident[:25]
                ],
                hide_index=True,
                width="stretch",
            )

    action_columns = st.columns([1.4, 1.0])
    if (
        graph_service is not None
        and expansion_state_key is not None
        and action_columns[0].button(
            "Expand immediate neighbourhood",
            key=f"{key_prefix}_expand",
            width="stretch",
            help="Load only this node's persisted one-hop relationships.",
        )
    ):
        with st.spinner("Loading the persisted neighbourhood…"):
            try:
                neighborhood = graph_service.expand_node(
                    node, max_neighbors=MAX_EXPANSION_NEIGHBORS
                )
            except GraphServiceError as exc:
                st.session_state[expand_error_key] = str(exc)
            else:
                before = len(subgraph.nodes)
                merged = expand_graph_view(
                    st.session_state,
                    expansion_key=expansion_state_key,
                    neighborhood=neighborhood,
                )
                added = max(0, len(merged.nodes) - before)
                if neighborhood.edge_count == 0:
                    st.session_state[f"{key_prefix}_expand_message"] = (
                        "No persisted relationships were found for this node."
                    )
                else:
                    st.session_state[f"{key_prefix}_expand_message"] = (
                        f"Added {added} node(s) and {neighborhood.edge_count} persisted "
                        "relationship(s) from the immediate neighbourhood."
                    )
                st.session_state[expand_error_key] = None
                st.session_state[revision_key] = int(st.session_state.get(revision_key) or 0) + 1
        st.rerun()

    action_columns[1].button(
        "Clear selection",
        key=f"{key_prefix}_clear",
        width="stretch",
        on_click=_clear_selection,
        args=(selected_key, focus_key, clicked_key),
    )

    expand_error = st.session_state.get(expand_error_key)
    if expand_error:
        st.warning(str(expand_error), icon="⚠️")
    expand_message = st.session_state.get(f"{key_prefix}_expand_message")
    if expand_message:
        st.caption(str(expand_message))


def _render_data_tables(subgraph: GraphSubgraph) -> None:
    with st.expander("Graph data tables", expanded=False):
        chunk_entities: dict[str, list[str]] = {
            node.node_id.removeprefix("chunk:"): []
            for node in subgraph.nodes
            if node.kind == "chunk"
        }
        nodes_by_id = {node.node_id: node for node in subgraph.nodes}
        for edge in subgraph.edges:
            if edge.relationship == "MENTIONS" and edge.source.startswith("chunk:"):
                chunk_id = edge.source.removeprefix("chunk:")
                entity_node = nodes_by_id.get(edge.target)
                if chunk_id in chunk_entities and entity_node is not None:
                    chunk_entities[chunk_id].append(entity_node.label)
        pagerank_scores = (
            compute_local_subgraph_centrality(
                chunk_entities,
                algorithm="pagerank",
                filter_generic=True,
            )
            if chunk_entities
            else {}
        )

        st.markdown("**Nodes**")
        st.dataframe(
            [
                {
                    "id": node.node_id,
                    "kind": node.kind,
                    "label": node.label,
                    "detail": node.detail,
                    "filtered_pagerank": (
                        round(pagerank_scores.get(node.node_id.removeprefix("chunk:"), 0.0), 4)
                        if node.kind == "chunk"
                        else None
                    ),
                }
                for node in subgraph.nodes
            ],
            hide_index=True,
            width="stretch",
        )
        st.markdown("**Relationships**")
        st.dataframe(
            [
                {
                    "source": edge.source,
                    "relationship": edge.relationship,
                    "target": edge.target,
                    "detail": edge.detail,
                }
                for edge in subgraph.edges
            ],
            hide_index=True,
            width="stretch",
        )


def render_graph_workspace(
    subgraph: GraphSubgraph,
    *,
    key_prefix: str,
    graph_service: GraphService | None = None,
    emphasized_node_ids: Collection[str] = (),
    expansion_state_key: str | None = None,
    caption: str | None = None,
    height: int = 580,
) -> None:
    """Render bounded graph filters, chart, selection, inspection, and expansion."""
    selected_key = f"{key_prefix}_selected"
    clicked_key = f"{key_prefix}_clicked"
    zoom_key = f"{key_prefix}_zoom"
    revision_key = f"{key_prefix}_revision"
    expand_error_key = f"{key_prefix}_expand_error"
    focus_key = f"{key_prefix}_focus"
    kinds_key = f"{key_prefix}_kinds"
    relationships_key = f"{key_prefix}_relationships"
    labels_key = f"{key_prefix}_labels"
    chart_key = f"{key_prefix}_chart"

    for key, default in (
        (selected_key, None),
        (zoom_key, 1.0),
        (revision_key, 0),
        (expand_error_key, None),
    ):
        st.session_state.setdefault(key, default)

    pending = st.session_state.pop(clicked_key, None)
    if pending is not None and pending != st.session_state.get(selected_key):
        st.session_state[selected_key] = pending
        st.session_state[focus_key] = pending

    if caption:
        st.caption(caption)

    filter_columns = st.columns([1.35, 1.45, 0.8])
    kinds = filter_columns[0].multiselect(
        "Node types",
        options=list(NODE_KINDS),
        default=list(NODE_KINDS),
        format_func=lambda value: _KIND_LABELS.get(value, value),
        key=kinds_key,
    )
    relationships = filter_columns[1].multiselect(
        "Relationships",
        options=list(RELATIONSHIPS),
        default=list(RELATIONSHIPS),
        format_func=lambda value: _RELATIONSHIP_LABELS.get(value, value),
        key=relationships_key,
    )
    show_labels = filter_columns[2].toggle(
        "Show labels",
        value=False,
        key=labels_key,
        help="Labels are hidden by default to prevent overlap. Hover still shows details.",
    )

    nodes_by_id = {node.node_id: node for node in subgraph.nodes}
    known_nodes = dict(st.session_state.get("graph_known_nodes") or {})
    option_ids = sorted(nodes_by_id, key=lambda node_id: _node_sort_key(nodes_by_id[node_id]))
    options: list[str | None] = [None, *option_ids]
    current = st.session_state.get(selected_key)
    if current not in options:
        current = None
        st.session_state[selected_key] = None
        st.session_state.pop(focus_key, None)
    if focus_key not in st.session_state:
        st.session_state[focus_key] = current

    action_columns = st.columns([2.2, 0.72, 0.72, 0.9])
    choice = action_columns[0].selectbox(
        "Inspect node",
        options=options,
        format_func=lambda node_id: _node_option_label(nodes_by_id.get(node_id)),
        key=focus_key,
        help="Choose a node, or click a node in the chart.",
    )
    if choice != st.session_state.get(selected_key):
        st.session_state[selected_key] = choice
    selected_id = st.session_state.get(selected_key)
    selected_node = nodes_by_id.get(selected_id) if selected_id else None
    if selected_node is None and selected_id:
        selected_node = known_nodes.get(selected_id)

    action_columns[1].button(
        "Zoom in",
        key=f"{key_prefix}_zoom_in",
        width="stretch",
        on_click=_zoom_in,
        args=(zoom_key, revision_key),
    )
    action_columns[2].button(
        "Zoom out",
        key=f"{key_prefix}_zoom_out",
        width="stretch",
        on_click=_zoom_out,
        args=(zoom_key, revision_key),
    )
    action_columns[3].button(
        "Reset / fit",
        key=f"{key_prefix}_reset",
        width="stretch",
        on_click=_reset_view,
        args=(zoom_key, revision_key),
    )

    filtered = filter_subgraph(
        subgraph,
        kinds=kinds,
        relationships=relationships,
    )
    if filtered.is_empty:
        st.info("No nodes match the selected node-type filter.")
        return

    if subgraph.truncated:
        st.warning(
            "This graph view reached its bounded node/relationship limit. Narrow the "
            "selection or expand one node at a time to inspect more.",
            icon="⚠️",
        )

    st.caption(
        "Blue = Article · Green = Chunk · Orange = Entity. Labels are hidden by default; "
        "hover a node for its details or select it to keep its label visible."
    )

    figure = create_figure(
        filtered,
        visible_kinds=kinds,
        visible_relationships=relationships,
        selected_node_id=selected_id,
        emphasized_node_ids=emphasized_node_ids,
        show_labels=show_labels,
        zoom=float(st.session_state.get(zoom_key) or 1.0),
        view_revision=int(st.session_state.get(revision_key) or 0),
        height=height,
    )
    if figure is None:
        st.info("No graph is visible with the current filters.")
        return

    event = st.plotly_chart(
        figure,
        key=chart_key,
        on_select="rerun",
        selection_mode="points",
        theme=None,
        config={
            "scrollZoom": True,
            "displaylogo": False,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )
    clicked = node_id_from_selection(event)
    if clicked and clicked != selected_id:
        st.session_state[clicked_key] = clicked
        st.rerun()

    isolated = isolated_node_ids(filtered)
    if isolated:
        st.caption(
            f"{len(isolated)} visible node(s) have no persisted relationship under the "
            "current filters. They are retained rather than hidden; widen the node-type or "
            "relationship filters to inspect their links."
        )

    with st.container(border=True):
        if selected_node is None:
            st.caption(
                "Select a node from the chart or the inspection list to view its identifiers, "
                "passage text, and persisted relationships."
            )
        else:
            _render_node_inspection(
                selected_node,
                filtered,
                key_prefix=key_prefix,
                graph_service=graph_service,
                expansion_state_key=expansion_state_key,
                selected_key=selected_key,
                focus_key=focus_key,
                clicked_key=clicked_key,
                revision_key=revision_key,
                expand_error_key=expand_error_key,
            )

    _render_data_tables(filtered)
    remember_graph_nodes(st.session_state, subgraph.nodes)


__all__ = ["render_graph_workspace"]
