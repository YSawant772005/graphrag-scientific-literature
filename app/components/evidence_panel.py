"""Inspectable retrieved-literature panel."""

from __future__ import annotations

import html

import streamlit as st

from app.services.graph_service import GraphSubgraph
from app.services.retrieval_service import (
    MODE_LABELS,
    RetrievalComparison,
    RetrievalOutcome,
)
from app.utils.formatting import (
    article_titles_from_subgraph,
    format_pmid,
    format_score,
    group_chunks_by_article,
)


def _pubmed_url(article_id: str) -> str:
    digits = "".join(ch for ch in article_id if ch.isdigit())
    return f"https://pubmed.ncbi.nlm.nih.gov/{digits}/" if digits else "https://pubmed.ncbi.nlm.nih.gov/"


def _render_entity_chips(entities: tuple[str, ...] | list[str]) -> None:
    visible = [item for item in entities[:7] if item]
    if not visible:
        return
    chips = "".join(f'<span class="sg-chip">{html.escape(item)}</span>' for item in visible)
    extra = (
        f'<span class="sg-chip sg-chip-muted">+{len(entities) - 7} more</span>'
        if len(entities) > 7
        else ""
    )
    st.markdown(f'<div class="sg-chip-row">{chips}{extra}</div>', unsafe_allow_html=True)


def _render_retrieval(
    retrieval: RetrievalOutcome,
    *,
    article_titles: dict[str, str],
    focused_chunk_id: str | None,
) -> None:
    if retrieval.is_empty:
        st.warning("No matching passages found. Try rephrasing or increasing the passage count.")
        return

    if retrieval.options.is_experimental:
        st.caption(
            "Graph-expanded search is active. Switch tabs to compare with semantic search."
        )

    if focused_chunk_id:
        st.info("Highlighted cited passage below.", icon="📌")

    rank_by_chunk = {chunk.chunk_id: rank for rank, chunk in enumerate(retrieval.chunks, start=1)}
    grouped = group_chunks_by_article(retrieval.chunks)
    for index, (article_id, article_chunks) in enumerate(grouped.items()):
        article_title = article_titles.get(article_id)
        has_focus = any(chunk.chunk_id == focused_chunk_id for chunk in article_chunks)
        pmid_label = format_pmid(article_id)
        count_tag = f"{len(article_chunks)} passage" + ("s" if len(article_chunks) != 1 else "")
        header_title = (
            f"{pmid_label} · {article_title[:68]}… ({count_tag})"
            if article_title and len(article_title) > 68
            else (
                f"{pmid_label} · {article_title} ({count_tag})"
                if article_title
                else f"{pmid_label} ({count_tag})"
            )
        )
        with st.expander(
            header_title,
            expanded=(index == 0 and focused_chunk_id is None) or has_focus,
        ):
            if article_title:
                st.markdown(
                    f"**{article_title}**  \n"
                    f"[View on PubMed ({pmid_label})]({_pubmed_url(article_id)})"
                )
            else:
                st.markdown(f"[View on PubMed ({pmid_label})]({_pubmed_url(article_id)})")
            for chunk in article_chunks:
                rank = rank_by_chunk[chunk.chunk_id]
                is_focused = chunk.chunk_id == focused_chunk_id
                with st.container(border=True):
                    header_cols = st.columns([2.2, 1.0])
                    header_cols[0].caption(f"**Passage {rank}**")
                    header_cols[1].caption(
                        f"Relevance **{format_score(chunk.similarity_score, digits=3)}**"
                    )
                    if is_focused:
                        st.success("Cited evidence passage", icon="📌")
                    st.write(chunk.text)
                    if chunk.shared_entities:
                        _render_entity_chips(chunk.shared_entities)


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
            MODE_LABELS["vector"]
            + (" · active" if retrieval.options.mode == "vector" else ""),
            MODE_LABELS["graph"]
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
