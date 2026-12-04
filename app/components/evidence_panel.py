"""Inspectable retrieved-literature panel."""

from __future__ import annotations

import streamlit as st

from app.services.retrieval_service import RetrievalOutcome
from app.utils.formatting import format_score, group_chunks_by_article


def render_evidence(retrieval: RetrievalOutcome | None) -> None:
    """Render retrieved articles and chunks in a compact, inspectable layout."""
    st.subheader("Retrieved literature")
    if retrieval is None:
        st.info("Retrieved Articles and Chunks will appear here after a search.")
        return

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

    rank_by_chunk = {chunk.chunk_id: rank for rank, chunk in enumerate(retrieval.chunks, start=1)}
    grouped = group_chunks_by_article(retrieval.chunks)
    for index, (article_id, article_chunks) in enumerate(grouped.items()):
        with st.expander(
            f"PMID {article_id} · {len(article_chunks)} retrieved chunk(s)",
            expanded=index == 0,
        ):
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


__all__ = ["render_evidence"]
