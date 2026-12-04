"""Answer, sufficiency, and citation rendering."""

from __future__ import annotations

import streamlit as st

from app.services.generation_service import GenerationOutcome
from app.services.graph_service import GraphSubgraph
from app.services.retrieval_service import RetrievalOutcome
from app.utils.formatting import build_citation_summary, format_score, safe_text
from app.utils.state import set_evidence_focus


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


def _render_citations(
    outcome: GenerationOutcome,
    retrieval: RetrievalOutcome,
    subgraph: GraphSubgraph | None,
) -> None:
    if outcome.answer is None:
        return
    summary = build_citation_summary(outcome.answer, retrieval.chunks)
    if not summary.has_citations:
        st.caption("The answer did not cite a specific retrieved chunk.")
        return

    st.markdown("**Citations**")
    article_titles = _article_titles(subgraph)
    for view in summary.verified:
        chunk = view.chunk
        if chunk is None:
            continue
        title = article_titles.get(chunk.article_id)
        st.markdown(f"**PMID {chunk.article_id}** · `{chunk.chunk_id}`")
        if title:
            st.text(safe_text(title, limit=120))
        st.caption(safe_text(chunk.text, limit=280))
        if st.button(
            f"Show passage · PMID {chunk.article_id}",
            key=f"show-citation-{chunk.chunk_id}",
        ):
            if set_evidence_focus(st.session_state, chunk.chunk_id):
                st.rerun()
    if summary.unverified_count:
        st.error(
            "The provider returned citation references that did not match the retrieved "
            "evidence. Those references are not displayed as valid citations."
        )


def render_answer(
    generation: GenerationOutcome | None,
    retrieval: RetrievalOutcome | None,
    subgraph: GraphSubgraph | None = None,
) -> bool:
    """Render the answer panel and return whether a generation retry was requested."""
    st.subheader("Answer")
    if retrieval is None:
        st.info("Ask a question to retrieve evidence and generate an answer.")
        return False

    retry_requested = False
    if generation is None:
        st.info("Retrieval is complete. Answer generation has not been attempted for this result.")
    elif generation.answer is None:
        if generation.attempted:
            st.warning(generation.message)
            st.caption(f"Provider: {generation.provider} · Model: {generation.model}")
        else:
            st.info(generation.message)
    else:
        answer = generation.answer
        if answer.sufficient_evidence:
            st.success("The model reported sufficient evidence for this answer.", icon="✅")
        else:
            st.warning(
                "The model reported that the retrieved evidence is insufficient for a "
                "reliable answer.",
                icon="⚠️",
            )
        st.markdown(answer.answer)
        st.caption(
            f"Provider: {answer.provider} · Model: {answer.model} · "
            f"Sufficient evidence: {answer.sufficient_evidence}"
        )
        _render_citations(generation, retrieval, subgraph)

    if retrieval.chunks and (generation is None or not generation.has_answer):
        retry_requested = st.button(
            "Generate answer from these chunks",
            key="generate_answer_button",
            help="Calls the configured LLM provider again using the retrieved evidence.",
        )

    if retrieval.chunks:
        st.caption(
            f"Retrieved {len(retrieval.chunks)} chunk(s) across "
            f"{retrieval.article_count} article(s) in {retrieval.elapsed_seconds:.2f}s · "
            f"Top rerank score: {format_score(retrieval.chunks[0].rerank_score)}"
        )
    return retry_requested


__all__ = ["render_answer"]
