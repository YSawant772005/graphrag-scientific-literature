"""Inspectable retrieved-literature panel."""

from __future__ import annotations

import streamlit as st

from app.services.graph_service import GraphSubgraph
from app.services.retrieval_service import RetrievalComparison, RetrievalOutcome
from app.utils.formatting import format_score, group_chunks_by_article


def _article_titles(subgraph: GraphSubgraph | None) -> dict[str, str]:
    if subgraph is None:
        return {}
    return {
        node.node_id.removeprefix("article:"): node.label
        for node in subgraph.nodes
        if node.kind == "article"
        and node.node_id.startswith("article:")
        and node.label != f"PMID {node.node_id.removeprefix('article:')}"
    }


def _render_retrieval(
    retrieval: RetrievalOutcome,
    *,
    article_titles: dict[str, str],
    focused_chunk_id: str | None,
    is_selected: bool,
) -> None:
    if retrieval.is_empty:
        st.warning(
            "No evidence chunks were returned for this question. Try rephrasing the "
            "question or increasing the number of retrieved results."
        )
        return

    columns = st.columns(4)
    columns[0].metric("Chunks", len(retrieval.chunks))
    columns[1].metric("Articles", retrieval.article_count)
    columns[2].metric("Latency", f"{retrieval.elapsed_seconds:.2f}s")
    columns[3].metric("Duplicates removed", retrieval.duplicates_removed)

    if retrieval.options.is_experimental:
        st.warning(
            "Experimental graph-expanded ranking is active. Graph additions may displace "
            "stronger vector seeds; compare with vector-only retrieval before drawing "
            "conclusions.",
            icon="⚠️",
        )
    if is_selected:
        st.caption("This strategy is selected for answer generation and graph context.")

    rank_by_chunk = {chunk.chunk_id: rank for rank, chunk in enumerate(retrieval.chunks, start=1)}
    grouped = group_chunks_by_article(retrieval.chunks)
    for index, (article_id, article_chunks) in enumerate(grouped.items()):
        article_title = article_titles.get(article_id)
        with st.expander(
            f"PMID {article_id} · {len(article_chunks)} retrieved chunk(s)",
            expanded=index == 0
            or any(chunk.chunk_id == focused_chunk_id for chunk in article_chunks),
        ):
            if article_title:
                st.text(article_title)
            for chunk in article_chunks:
                rank = rank_by_chunk[chunk.chunk_id]
                st.markdown(f"**Rank {rank}** · `{chunk.chunk_id}`")
                metadata = st.columns(4)
                metadata[0].caption(f"Source: {chunk.source}")
                metadata[1].caption(f"Cosine: {format_score(chunk.similarity_score)}")
                metadata[2].caption(f"Rerank: {format_score(chunk.rerank_score)}")
                metadata[3].caption(f"Graph distance: {chunk.graph_distance}")
                if chunk.vector_index_score is not None:
                    st.caption(f"Vector index score: {format_score(chunk.vector_index_score)}")
                st.text(chunk.text)
                if chunk.chunk_id == focused_chunk_id:
                    st.success("Selected citation evidence")
                if chunk.shared_entities:
                    st.caption(
                        "Shared entities: "
                        + ", ".join(chunk.shared_entities[:12])
                        + (" …" if len(chunk.shared_entities) > 12 else "")
                    )
                if chunk.source == "graph":
                    st.caption(
                        "Graph seed chunk(s): "
                        + ", ".join(chunk.source_seed_ids[:6])
                        + (" …" if len(chunk.source_seed_ids) > 6 else "")
                    )
                st.divider()

    with st.expander("Retrieved chunk identifiers"):
        st.caption(
            "These are the exact Chunk IDs available to the answer generator and the "
            "citation validator."
        )
        st.code("\n".join(chunk.chunk_id for chunk in retrieval.chunks), language=None)


def render_evidence(
    retrieval: RetrievalOutcome | None,
    comparison: RetrievalComparison | None = None,
    subgraph: GraphSubgraph | None = None,
) -> None:
    """Render retrieved evidence, separating strategies when comparison is enabled."""
    st.subheader("Retrieved literature")
    if retrieval is None:
        st.info("Retrieved Articles and Chunks will appear here after a search.")
        return

    article_titles = _article_titles(subgraph)
    focused_chunk_id = st.session_state.get("evidence_focus_chunk_id")
    if comparison is None:
        _render_retrieval(
            retrieval,
            article_titles=article_titles,
            focused_chunk_id=focused_chunk_id,
            is_selected=True,
        )
        return

    st.caption(
        "The selected retrieval strategy supplies the answer-generation context and graph "
        "view. Each strategy is run independently; comparing them requires two retrieval passes."
    )
    tabs = st.tabs(
        [
            "Vector-only" + (" · selected" if retrieval.options.mode == "vector" else ""),
            "Graph-expanded · experimental"
            + (" · selected" if retrieval.options.mode == "graph" else ""),
        ]
    )
    with tabs[0]:
        _render_retrieval(
            comparison.vector_only,
            article_titles=article_titles,
            focused_chunk_id=focused_chunk_id,
            is_selected=retrieval.options.mode == "vector",
        )
    with tabs[1]:
        _render_retrieval(
            comparison.graph_expanded,
            article_titles=article_titles,
            focused_chunk_id=focused_chunk_id,
            is_selected=retrieval.options.mode == "graph",
        )


__all__ = ["render_evidence"]
