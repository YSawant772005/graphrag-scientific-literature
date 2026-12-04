"""Inspectable retrieved-literature panel."""

from __future__ import annotations

import streamlit as st

from app.services.graph_service import GraphSubgraph
from app.services.retrieval_service import RetrievalComparison, RetrievalOutcome
from app.utils.formatting import (
    article_titles_from_subgraph,
    format_pmid,
    format_score,
    group_chunks_by_article,
)


def _render_retrieval(
    retrieval: RetrievalOutcome,
    *,
    article_titles: dict[str, str],
    focused_chunk_id: str | None,
) -> None:
    if retrieval.is_empty:
        st.warning("No matching passages found. Try rephrasing or increasing top-k.")
        return

    if retrieval.options.is_experimental:
        st.warning("Experimental graph-expanded ranking active.", icon="⚠️")

    if focused_chunk_id:
        st.info(f"Focused citation: `{focused_chunk_id}`", icon="📌")

    rank_by_chunk = {chunk.chunk_id: rank for rank, chunk in enumerate(retrieval.chunks, start=1)}
    grouped = group_chunks_by_article(retrieval.chunks)
    for index, (article_id, article_chunks) in enumerate(grouped.items()):
        article_title = article_titles.get(article_id)
        has_focus = any(chunk.chunk_id == focused_chunk_id for chunk in article_chunks)
        pmid_label = format_pmid(article_id)
        header_title = (
            f"{pmid_label} · {article_title[:70]}…"
            if article_title and len(article_title) > 70
            else (f"{pmid_label} · {article_title}" if article_title else pmid_label)
        )
        with st.expander(
            header_title,
            expanded=(index == 0 and focused_chunk_id is None) or has_focus,
        ):
            if article_title:
                st.markdown(f"**{article_title}**")
            for chunk in article_chunks:
                rank = rank_by_chunk[chunk.chunk_id]
                is_focused = chunk.chunk_id == focused_chunk_id
                with st.container(border=True):
                    header_cols = st.columns([2.2, 1.0])
                    header_cols[0].caption(f"**Rank #{rank}** · `{chunk.chunk_id}`")
                    header_cols[1].caption(
                        f"Relevance: **{format_score(chunk.similarity_score, digits=3)}**"
                    )
                    if is_focused:
                        st.success("Selected citation evidence", icon="📌")
                    st.write(chunk.text)
                    if chunk.shared_entities:
                        st.caption(
                            "Entities: "
                            + ", ".join(chunk.shared_entities[:8])
                            + (" …" if len(chunk.shared_entities) > 8 else "")
                        )


def render_evidence(
    retrieval: RetrievalOutcome | None,
    comparison: RetrievalComparison | None = None,
    subgraph: GraphSubgraph | None = None,
) -> None:
    """Render retrieved evidence, separating strategies when comparison is enabled."""
    if retrieval is None:
        return

    article_titles = article_titles_from_subgraph(subgraph)
    focused_chunk_id = st.session_state.get("evidence_focus_chunk_id")
    if comparison is None:
        _render_retrieval(
            retrieval,
            article_titles=article_titles,
            focused_chunk_id=focused_chunk_id,
        )
        return

    tabs = st.tabs(
        [
            "Vector-only" + (" · active" if retrieval.options.mode == "vector" else ""),
            "Graph-expanded (experimental)"
            + (" · active" if retrieval.options.mode == "graph" else ""),
        ]
    )
    with tabs[0]:
        _render_retrieval(
            comparison.vector_only,
            article_titles=article_titles,
            focused_chunk_id=focused_chunk_id,
        )
    with tabs[1]:
        _render_retrieval(
            comparison.graph_expanded,
            article_titles=article_titles,
            focused_chunk_id=focused_chunk_id,
        )


__all__ = ["render_evidence"]
