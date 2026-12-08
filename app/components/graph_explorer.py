"""General, bounded knowledge-graph explorer independent of a research question."""

from __future__ import annotations

import streamlit as st

from app.components.graph_workspace import render_graph_workspace
from app.services.graph_service import (
    MAX_EXPANSION_NEIGHBORS,
    MAX_SEARCH_RESULTS,
    NODE_KINDS,
    GraphNode,
    GraphService,
    GraphServiceError,
    GraphSubgraph,
    merge_subgraphs,
)
from app.utils.state import remember_graph_nodes
from app.visualization.graph_view import short_label

_SEARCH_KIND_LABELS = {
    "article": "Article titles",
    "chunk": "Passage IDs",
    "entity": "Entity names",
}


def _clear_explorer(
    *,
    subgraph_key: str,
    results_key: str,
    error_key: str,
    message_key: str,
    selected_key: str,
    focus_key: str,
    clicked_key: str,
    query_key: str,
    revision_key: str,
) -> None:
    st.session_state[subgraph_key] = None
    st.session_state[results_key] = None
    st.session_state[error_key] = None
    st.session_state[message_key] = None
    st.session_state[selected_key] = None
    st.session_state[focus_key] = None
    st.session_state[clicked_key] = None
    st.session_state[query_key] = ""
    st.session_state[revision_key] = int(st.session_state.get(revision_key) or 0) + 1


_KIND_NAMES = {"article": "Article", "chunk": "Passage", "entity": "Entity"}


def _result_label(node: GraphNode) -> str:
    detail = short_label(
        node.kind,
        node.label,
        chunk_text=node.chunk_text,
        limit=52,
    )
    return f"{_KIND_NAMES.get(node.kind, node.kind.title())}: {detail}"


def _load_neighbourhood(
    graph_service: GraphService,
    node: GraphNode,
    *,
    subgraph_key: str,
    selected_key: str,
    focus_key: str,
    error_key: str,
    message_key: str,
    revision_key: str,
) -> None:
    try:
        with st.spinner("Loading the persisted immediate neighbourhood…"):
            neighborhood = graph_service.expand_node(node, max_neighbors=MAX_EXPANSION_NEIGHBORS)
    except GraphServiceError as exc:
        st.session_state[error_key] = str(exc)
        return
    st.session_state[error_key] = None
    st.session_state[subgraph_key] = merge_subgraphs(neighborhood)
    st.session_state[selected_key] = node.node_id
    st.session_state[focus_key] = node.node_id
    st.session_state[revision_key] = int(st.session_state.get(revision_key) or 0) + 1
    if neighborhood.edge_count == 0:
        st.session_state[message_key] = (
            "This node has no saved relationship in the current view. It is shown alone "
            "rather than connected with invented links."
        )
    else:
        st.session_state[message_key] = (
            f"Loaded {neighborhood.node_count} node(s) and "
            f"{neighborhood.edge_count} saved relationship(s) for this node."
        )
    remember_graph_nodes(st.session_state, neighborhood.nodes)


def render_graph_explorer(graph_service: GraphService | None) -> None:
    """Render search, bounded neighbourhood loading, and graph inspection."""
    st.caption(
        "Search an article title, entity, or passage ID, then open only that node's saved "
        "direct connections. The full graph is never loaded. A missing link is not evidence "
        "of absence in the literature."
    )

    subgraph_key = "graph_explore_subgraph"
    results_key = "graph_explore_results"
    error_key = "graph_explore_error"
    message_key = "graph_explore_message"
    selected_key = "graph_explore_selected"
    focus_key = "graph_explore_focus"
    clicked_key = "graph_explore_clicked"
    query_key = "graph_explore_query"
    revision_key = "graph_explore_revision"

    for key, default in (
        (subgraph_key, None),
        (results_key, None),
        (error_key, None),
        (selected_key, None),
        (revision_key, 0),
    ):
        st.session_state.setdefault(key, default)

    if graph_service is None:
        st.warning(
            "The knowledge graph is unavailable right now. Retrieved evidence is still "
            "available.",
            icon="⚠️",
        )
        return

    with st.form("graph_explore_search_form", clear_on_submit=False):
        search_columns = st.columns([2.4, 1.5, 0.85])
        query = search_columns[0].text_input(
            "Search the knowledge graph",
            key="graph_explore_search_term",
            placeholder="e.g. vaccine, diabetes, or 1571683:semantic",
            help=(
                "Article titles and entity names use a case-insensitive contains match. "
                "Passage search matches the beginning of a saved passage ID."
            ),
        )
        search_kinds = search_columns[1].multiselect(
            "Search in",
            options=list(NODE_KINDS),
            default=list(NODE_KINDS),
            format_func=lambda value: _SEARCH_KIND_LABELS.get(value, value),
            key="graph_explore_search_kinds",
            label_visibility="collapsed",
        )
        submitted = search_columns[2].form_submit_button(
            "Search",
            width="stretch",
            type="primary",
        )

    if submitted:
        try:
            results = graph_service.search_nodes(
                query,
                kinds=search_kinds,
                limit=MAX_SEARCH_RESULTS,
            )
        except (ValueError, GraphServiceError) as exc:
            st.session_state[results_key] = None
            st.session_state[error_key] = str(exc)
        else:
            st.session_state[results_key] = results
            st.session_state[error_key] = None
            st.session_state[query_key] = query.strip()
            st.session_state[message_key] = None
            remember_graph_nodes(st.session_state, results)

    if st.session_state.get(error_key):
        st.error(str(st.session_state[error_key]), icon="⚠️")

    results = st.session_state.get(results_key)
    if results is None:
        st.info(
            "Start with a search above. Opening a match shows only its saved direct "
            "connections."
        )
    elif not results:
        st.info(
            f"No article, passage, or entity matched {st.session_state.get(query_key)!r} in "
            "the selected search scope."
        )
    else:
        results_by_id = {node.node_id: node for node in results}
        result_ids = sorted(
            results_by_id,
            key=lambda node_id: (
                NODE_KINDS.index(results_by_id[node_id].kind),
                results_by_id[node_id].label.casefold(),
            ),
        )
        result_columns = st.columns([2.8, 1.4])
        result_key = "graph_explore_result_choice"
        if st.session_state.get(result_key) not in result_ids:
            st.session_state[result_key] = result_ids[0]
        selected_result_id = result_columns[0].selectbox(
            f"Matches ({len(result_ids)})",
            options=result_ids,
            format_func=lambda node_id: _result_label(results_by_id[node_id]),
            key=result_key,
        )
        load_clicked = result_columns[1].button(
            "Show connections",
            key="graph_explore_load",
            width="stretch",
            type="primary",
        )
        if load_clicked and selected_result_id:
            _load_neighbourhood(
                graph_service,
                results_by_id[selected_result_id],
                subgraph_key=subgraph_key,
                selected_key=selected_key,
                focus_key=focus_key,
                error_key=error_key,
                message_key=message_key,
                revision_key=revision_key,
            )
            st.rerun()

    if st.session_state.get(message_key):
        st.caption(str(st.session_state[message_key]))

    subgraph = st.session_state.get(subgraph_key)
    if isinstance(subgraph, GraphSubgraph) and not subgraph.is_empty:
        render_graph_workspace(
            subgraph,
            key_prefix="graph_explore",
            graph_service=graph_service,
            expansion_state_key=subgraph_key,
            caption=(
                "General exploration view. Every link is a saved graph relationship; a "
                "displayed path does not by itself prove a scientific claim."
            ),
        )
        st.button(
            "Clear explorer",
            key="graph_explore_clear_all",
            on_click=_clear_explorer,
            kwargs={
                "subgraph_key": subgraph_key,
                "results_key": results_key,
                "error_key": error_key,
                "message_key": message_key,
                "selected_key": selected_key,
                "focus_key": focus_key,
                "clicked_key": clicked_key,
                "query_key": query_key,
                "revision_key": revision_key,
            },
        )


__all__ = ["render_graph_explorer"]
