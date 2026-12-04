"""Interactive query-scoped knowledge-graph panel."""

from __future__ import annotations

import streamlit as st

from app.services.graph_service import GraphSubgraph
from app.services.retrieval_service import RetrievalOutcome
from app.visualization.graph_view import RELATIONSHIPS, create_figure
from sci_graphrag.retrieval.graph_reranking import compute_local_subgraph_centrality


def render_graph_panel(
    subgraph: GraphSubgraph | None,
    graph_error: str | None,
    retrieval: RetrievalOutcome | None,
) -> None:
    """Render the current result's persisted Article–Chunk–Entity subgraph."""
    st.subheader("Knowledge graph")
    if retrieval is None:
        st.info(
            "Run a search to load the Article–Chunk–Entity subgraph connected to the "
            "retrieved evidence."
        )
        return
    if graph_error:
        st.warning(graph_error, icon="⚠️")
        return
    if subgraph is None or subgraph.is_empty:
        st.info("No persisted relationships were found for this result set.")
        return

    counts = subgraph.counts_by_kind()
    columns = st.columns(5)
    columns[0].metric("Nodes", subgraph.node_count)
    columns[1].metric("Edges", subgraph.edge_count)
    columns[2].metric("Articles", counts["article"])
    columns[3].metric("Chunks", counts["chunk"])
    columns[4].metric("Entities", counts["entity"])

    chunk_node_ids = [node.node_id for node in subgraph.nodes if node.kind == "chunk"]
    focused_node_id = st.selectbox(
        "Focus a chunk",
        options=["All retrieved chunks", *chunk_node_ids],
        key="graph_focus_chunk",
        help="Highlight the selected Chunk and its directly connected nodes.",
    )
    focused_node_id = None if focused_node_id == "All retrieved chunks" else focused_node_id

    nodes_by_id = {node.node_id: node for node in subgraph.nodes}
    selected_node_id = st.selectbox(
        "Inspect a node",
        options=[None, *nodes_by_id],
        format_func=lambda node_id: (
            "Choose a node"
            if node_id is None
            else f"{nodes_by_id[node_id].kind}: {nodes_by_id[node_id].label}"
        ),
        key="graph_selected_node",
    )

    selected = st.multiselect(
        "Visible relationships",
        options=list(RELATIONSHIPS),
        default=list(RELATIONSHIPS),
        help=(
            "HAS_CHUNK links Articles to their Chunks; MENTIONS links Chunks to extracted "
            "Entities; SEMANTIC_SIMILAR links Chunks with persisted similarity edges."
        ),
    )
    figure = create_figure(
        subgraph,
        visible_relationships=selected,
        focused_node_id=focused_node_id,
    )
    if figure is None:
        st.info("No nodes are visible with the selected relationship filters.")
        return
    st.plotly_chart(figure, use_container_width=True)
    st.caption(
        "This view is query-scoped: only the current result's Articles, Chunks, Entities, "
        "and persisted relationships are shown. It never loads the full graph."
    )
    if selected_node_id is not None:
        selected_node = nodes_by_id[selected_node_id]
        st.markdown("**Selected node details**")
        st.text(f"{selected_node.kind.title()} · {selected_node.label}")
        st.code(selected_node.node_id, language=None)
        if selected_node.detail:
            st.text(selected_node.detail)
    if subgraph.truncated:
        st.caption(
            "The entity list reached the display cap. Narrow the question or reduce top-k "
            "to inspect a smaller subgraph."
        )

    with st.expander("Inspect graph data"):
        chunk_entities: dict[str, list[str]] = {
            node.node_id.removeprefix("chunk:"): []
            for node in subgraph.nodes
            if node.kind == "chunk"
        }
        for edge in subgraph.edges:
            if edge.relationship == "MENTIONS" and edge.source.startswith("chunk:"):
                cid = edge.source.removeprefix("chunk:")
                entity_node = nodes_by_id.get(edge.target)
                if cid in chunk_entities and entity_node is not None:
                    chunk_entities[cid].append(entity_node.label)
        pagerank_scores = compute_local_subgraph_centrality(
            chunk_entities,
            algorithm="pagerank",
            filter_generic=True,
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
            use_container_width=True,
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
            use_container_width=True,
        )


__all__ = ["render_graph_panel"]
