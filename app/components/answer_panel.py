"""Structured answer, sufficiency, claim verification, and citation rendering."""

from __future__ import annotations

import streamlit as st

from app.services.generation_service import GenerationOutcome
from app.services.graph_service import GraphSubgraph
from app.services.retrieval_service import RetrievalOutcome
from app.utils.formatting import (
    article_titles_from_subgraph,
    build_citation_summary,
    chunk_lookup,
    format_pmid,
    safe_text,
)
from app.utils.state import set_evidence_focus
from sci_graphrag.generation import AnswerClaim


def _format_pmid_tags(chunk_ids: tuple[str, ...], lookup: dict[str, object]) -> str:
    pmids: list[str] = []
    for cid in chunk_ids:
        chunk = lookup.get(cid)
        if chunk is not None:
            aid = getattr(chunk, "article_id", "")
            if aid and aid not in pmids:
                pmids.append(aid)
    return ", ".join(format_pmid(aid) for aid in pmids)


def _pubmed_url(article_id: str) -> str:
    digits = "".join(ch for ch in article_id if ch.isdigit())
    return f"https://pubmed.ncbi.nlm.nih.gov/{digits}/" if digits else "https://pubmed.ncbi.nlm.nih.gov/"


def _render_structured_claims(
    claims: tuple[AnswerClaim, ...],
    retrieval: RetrievalOutcome,
) -> None:
    lookup = chunk_lookup(retrieval.chunks)
    supported = [c for c in claims if c.verification_status == "SUPPORTED"]
    excluded = [c for c in claims if c.verification_status != "SUPPORTED"]

    st.markdown("#### Key Findings")
    if supported:
        for index, claim in enumerate(supported, start=1):
            pmid_tags = _format_pmid_tags(claim.supporting_chunk_ids, lookup)
            suffix = f" *({pmid_tags})*" if pmid_tags else ""
            with st.container(border=True):
                row_cols = st.columns([5.2, 1.3])
                row_cols[0].markdown(f"**{index}.** {claim.claim_text}{suffix}")
                first_cid = next(
                    (cid for cid in claim.supporting_chunk_ids if cid in lookup),
                    None,
                )
                if first_cid is not None:
                    if row_cols[1].button(
                        "Source",
                        key=f"inspect-supporting-{index}-{first_cid}",
                        width="stretch",
                        help="Highlight supporting passage in Sources",
                    ):
                        if set_evidence_focus(st.session_state, first_cid):
                            st.rerun()
    else:
        st.info(
            "No factual claims could be verified from the retrieved abstracts for this question."
        )

    if excluded:
        st.markdown("#### Excluded or Conflicting Claims")
        for index, claim in enumerate(excluded, start=1):
            with st.container(border=True):
                st.warning(
                    f"Excluded from established findings ({claim.verification_status}): "
                    f"{claim.claim_text}"
                )
                if claim.explanation:
                    st.caption(claim.explanation)
                inspect_ids = claim.contradicting_chunk_ids or claim.supporting_chunk_ids
                first_cid = next((cid for cid in inspect_ids if cid in lookup), None)
                if first_cid is not None:
                    if st.button(
                        "Inspect passage",
                        key=f"inspect-excluded-{index}-{first_cid}",
                    ):
                        if set_evidence_focus(st.session_state, first_cid):
                            st.rerun()


def _render_sources(
    outcome: GenerationOutcome,
    retrieval: RetrievalOutcome,
    subgraph: GraphSubgraph | None,
) -> None:
    if outcome.answer is None:
        return
    summary = build_citation_summary(outcome.answer, retrieval.chunks)
    if not summary.has_citations:
        return

    st.markdown("#### Sources Cited")
    article_titles = article_titles_from_subgraph(subgraph)
    seen_articles: set[str] = set()
    for view in summary.verified:
        chunk = view.chunk
        if chunk is None or chunk.article_id in seen_articles:
            continue
        seen_articles.add(chunk.article_id)
        title = view.citation.article_title or article_titles.get(chunk.article_id)
        label = safe_text(title, limit=95) if title else f"Article {chunk.article_id}"
        pmid_text = format_pmid(chunk.article_id)
        with st.container(border=True):
            src_cols = st.columns([5.2, 1.3])
            src_cols[0].markdown(
                f"**{label}** · [{pmid_text}]({_pubmed_url(chunk.article_id)})"
            )
            if src_cols[1].button(
                "Read",
                key=f"show-citation-{chunk.chunk_id}",
                width="stretch",
                help="Open this passage in the Sources panel",
            ):
                if set_evidence_focus(st.session_state, chunk.chunk_id):
                    st.rerun()

    if summary.unverified_count:
        st.error(
            f"{summary.unverified_count} unverified citation reference(s) were filtered out "
            "because they did not match the retrieved abstracts."
        )


def render_answer(
    generation: GenerationOutcome | None,
    retrieval: RetrievalOutcome | None,
    subgraph: GraphSubgraph | None = None,
) -> bool:
    """Render a clean, structured scientific answer without internal system diagnostics."""
    st.subheader("Verified Answer")
    if retrieval is None:
        return False

    retry_requested = False
    if generation is None:
        st.info("Evidence passages are ready. Click below to synthesize a verified answer.")
    elif generation.answer is None:
        if generation.attempted:
            st.warning(
                "Automated summary is temporarily unavailable. You can still read all matching "
                "PubMed passages and explore connected concepts on the right."
            )
        else:
            st.info(
                "Summary synthesis was turned off for this search. Matching PubMed passages are "
                "shown on the right."
            )
    else:
        answer = generation.answer
        verification = answer.verification_summary
        if verification is not None and verification.claims:
            if verification.overall_status == "SUPPORTED" and answer.sufficient_evidence:
                st.success(
                    f"Verified against retrieved PubMed evidence "
                    f"({verification.supported_count} claim(s) supported).",
                    icon="✅",
                )
            elif verification.overall_status == "CONFLICTING":
                st.error(
                    "Conflicting or contradicted claims detected. Excluded claims are shown below.",
                    icon="⛔",
                )
            elif verification.overall_status == "PARTIALLY_SUPPORTED":
                st.warning(
                    "Partial support: unverified claims were excluded from Key Findings.",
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
            _render_structured_claims(answer.claims, retrieval)
        else:
            if answer.sufficient_evidence:
                st.success("Supported by retrieved PubMed evidence.", icon="✅")
            else:
                st.warning("Insufficient evidence in the retrieved abstracts.", icon="⚠️")
            st.markdown(answer.answer)

        _render_sources(generation, retrieval, subgraph)

    if retrieval.chunks and (generation is None or not generation.has_answer):
        retry_requested = st.button(
            "Generate answer from these passages",
            key="generate_answer_button",
            type="primary",
        )

    return retry_requested


__all__ = ["render_answer"]
