"""Knowledge-graph views: question-focused evidence and general exploration."""

from __future__ import annotations

import streamlit as st

from app.components.graph_explorer import render_graph_explorer
from app.components.graph_workspace import render_graph_workspace
from app.services.graph_service import (
    GraphService,
    GraphSubgraph,
    merge_subgraphs,
)
from app.services.retrieval_service import RetrievalOutcome
from app.utils.state import GRAPH_VIEW_EXPLORE, GRAPH_VIEW_QUESTION


def _prepare_question_view(subgraph: GraphSubgraph) -> None:
    """Reset question-scoped widget state when the active result changes."""
    result_key = f"{st.session_state.get('last_query')}|{subgraph.node_count}|{subgraph.edge_count}"
    if st.session_state.get("graph_question_result_key") == result_key:
        return
    st.session_state["graph_question_result_key"] = result_key
    st.session_state["graph_question_expansion"] = None
    st.session_state["graph_question_selected"] = None
    st.session_state["graph_question_focus"] = None
    st.session_state["graph_question_clicked"] = None
    st.session_state["graph_question_zoom"] = 1.0
    st.session_state["graph_question_expand_error"] = None
    st.session_state["graph_question_expand_message"] = None
    st.session_state["graph_question_revision"] = (
        int(st.session_state.get("graph_question_revision") or 0) + 1
    )


def _render_question_view(
    subgraph: GraphSubgraph,
    retrieval: RetrievalOutcome,
    graph_service: GraphService | None,
) -> None:
    _prepare_question_view(subgraph)
    expanded = st.session_state.get("graph_question_expansion")
    merged = merge_subgraphs(
        subgraph,
        expanded if isinstance(expanded, GraphSubgraph) else None,
    )

    counts = merged.counts_by_kind()
    columns = st.columns(5)
    columns[0].metric("Nodes", merged.node_count)
    columns[1].metric("Edges", merged.edge_count)
    columns[2].metric("Articles", counts["article"])
    columns[3].metric("Chunks", counts["chunk"])
    columns[4].metric("Entities", counts["entity"])

    retrieved_chunk_ids = {f"chunk:{chunk.chunk_id}" for chunk in retrieval.chunks}
    render_graph_workspace(
        merged,
        key_prefix="graph_question",
        graph_service=graph_service,
        emphasized_node_ids=retrieved_chunk_ids,
        expansion_state_key="graph_question_expansion",
        caption=(
            "Question-focused view. Chunks from the current retrieval are outlined in amber. "
            "Only persisted relationships connected to this evidence are shown; the graph "
            "does not prove a scientific claim."
        ),
    )


def render_graph_panel(
    subgraph: GraphSubgraph | None,
    graph_error: str | None,
    retrieval: RetrievalOutcome | None,
    graph_service: GraphService | None = None,
) -> None:
    """Render the question-focused subgraph or the independent general explorer."""
    mode = st.radio(
        "Knowledge graph view",
        options=[GRAPH_VIEW_QUESTION, GRAPH_VIEW_EXPLORE],
        horizontal=True,
        key="graph_view_mode",
        help=(
            "Question subgraph shows only retrieved evidence and its persisted links. "
            "Explore graph searches the whole persisted graph in bounded pieces."
        ),
    )

    if mode == GRAPH_VIEW_EXPLORE:
        render_graph_explorer(graph_service)
        return

    if retrieval is None:
        st.info("Run a search to explore the Article–Chunk–Entity subgraph.")
        return
    if graph_error:
        st.warning(graph_error, icon="⚠️")
        return
    if subgraph is None or subgraph.is_empty:
        st.info(
            "No persisted relationships were found for this result set. Switch to "
            "**Explore graph** to search the knowledge graph directly."
        )
        return

    _render_question_view(subgraph, retrieval, graph_service)


__all__ = ["render_graph_panel"]
