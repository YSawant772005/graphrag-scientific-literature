"""Answer, sufficiency, claim verification, and citation rendering."""

from __future__ import annotations

import streamlit as st

from app.services.generation_service import GenerationOutcome
from app.services.graph_service import GraphSubgraph
from app.services.retrieval_service import RetrievalOutcome
from app.utils.formatting import (
    article_titles_from_subgraph,
    build_citation_summary,
    chunk_lookup,
    format_score,
    safe_text,
)
from app.utils.state import set_evidence_focus
from sci_graphrag.generation import AnswerClaim, VerificationStatus

_STATUS_BADGES: dict[VerificationStatus, str] = {
    "SUPPORTED": "✅ SUPPORTED",
    "CONTRADICTED": "⛔ CONTRADICTED",
    "NOT_ESTABLISHED": "⚠️ NOT ESTABLISHED",
}


def _render_claim_passage_buttons(
    chunk_ids: tuple[str, ...],
    *,
    claim_index: int,
    role_prefix: str,
    lookup: dict[str, object],
    article_titles: dict[str, str],
) -> None:
    for chunk_id in chunk_ids:
        chunk = lookup.get(chunk_id)
        if chunk is None:
            st.caption(f"Unverified reference: `{chunk_id}` (not in retrieved chunks)")
            continue
        article_id = getattr(chunk, "article_id", "")
        title = article_titles.get(article_id)
        label = f"Inspect {role_prefix} · PMID {article_id}"
        if title:
            st.caption(
                f"{role_prefix.title()} source: **PMID {article_id}** · `{chunk_id}` — "
                f"{safe_text(title, limit=90)}"
            )
        else:
            st.caption(f"{role_prefix.title()} source: **PMID {article_id}** · `{chunk_id}`")
        if st.button(
            label,
            key=f"inspect-{role_prefix}-{claim_index}-{chunk_id}",
        ):
            if set_evidence_focus(st.session_state, chunk_id):
                st.rerun()


def _render_claims(
    claims: tuple[AnswerClaim, ...],
    retrieval: RetrievalOutcome,
    subgraph: GraphSubgraph | None,
) -> None:
    if not claims:
        return
    lookup = chunk_lookup(retrieval.chunks)
    article_titles = article_titles_from_subgraph(subgraph)
    st.markdown("**Claim-by-claim evidence verification**")
    for index, claim in enumerate(claims, start=1):
        badge = _STATUS_BADGES.get(claim.verification_status, claim.verification_status)
        with st.container(border=True):
            st.markdown(f"**Claim {index} · {badge}**")
            if claim.verification_status == "SUPPORTED":
                st.markdown(claim.claim_text)
            else:
                st.warning(
                    f"Excluded from established findings ({claim.verification_status}): "
                    f"{claim.claim_text}"
                )
            if claim.explanation:
                st.caption(claim.explanation)
            if claim.supporting_chunk_ids:
                _render_claim_passage_buttons(
                    claim.supporting_chunk_ids,
                    claim_index=index,
                    role_prefix="supporting",
                    lookup=lookup,
                    article_titles=article_titles,
                )
            if claim.contradicting_chunk_ids:
                _render_claim_passage_buttons(
                    claim.contradicting_chunk_ids,
                    claim_index=index,
                    role_prefix="contradicting",
                    lookup=lookup,
                    article_titles=article_titles,
                )


def _render_citations(
    outcome: GenerationOutcome,
    retrieval: RetrievalOutcome,
    subgraph: GraphSubgraph | None,
) -> None:
    if outcome.answer is None:
        return
    summary = build_citation_summary(outcome.answer, retrieval.chunks)
    if not summary.has_citations:
        st.caption("The verified answer did not cite a specific retrieved chunk.")
        return

    st.markdown("**Verified source passages**")
    article_titles = article_titles_from_subgraph(subgraph)
    for view in summary.verified:
        chunk = view.chunk
        if chunk is None:
            continue
        title = view.citation.article_title or article_titles.get(chunk.article_id)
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
        verification = answer.verification_summary
        if verification is not None and verification.claims:
            if verification.overall_status == "SUPPORTED" and answer.sufficient_evidence:
                st.success(
                    f"Verified evidence: {verification.supported_count} claim(s) supported.",
                    icon="✅",
                )
            elif verification.overall_status == "CONFLICTING":
                st.error(
                    "Conflicting or contradicted claims detected. Contradicted claims are "
                    "excluded from the established answer below.",
                    icon="⛔",
                )
            elif verification.overall_status == "PARTIALLY_SUPPORTED":
                st.warning(
                    "Partial evidence support: unsupported claims were excluded from the "
                    "established answer below.",
                    icon="⚠️",
                )
            else:
                st.warning(
                    "Retrieved evidence is insufficient to establish verified factual claims.",
                    icon="⚠️",
                )
            cols = st.columns(3)
            cols[0].metric("Supported claims", verification.supported_count)
            cols[1].metric("Contradicted claims", verification.contradicted_count)
            cols[2].metric("Not established", verification.not_established_count)
        elif answer.sufficient_evidence:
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
        _render_claims(answer.claims, retrieval, subgraph)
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
