"""Application scope, limitations, and query-decomposition configuration."""

from __future__ import annotations

import streamlit as st

from app.services.generation_service import provider_model
from app.services.query_decomposition import ProviderBackedQueryDecomposer
from app.utils.config import safe_endpoint
from sci_graphrag.config import Settings


def render_about(settings: Settings) -> None:
    """Render pipeline overview, limitations, and decomposition readiness."""
    st.markdown("**Pipeline overview**")
    st.markdown(
        """
1. Embed the question with `all-MiniLM-L6-v2` (384 dimensions).
2. Retrieve vector seeds from the Neo4j `chunk_embedding` cosine index.
3. Optionally expand through persisted Chunk–Entity–Chunk `MENTIONS` paths.
4. Generate atomic factual claims with the configured LLM provider.
5. Verify every claim (`SUPPORTED`, `CONTRADICTED`, `NOT_ESTABLISHED`) for citation
   existence, polarity conflicts, quantitative grounding, and causal overreach.
6. Inspect only the current result's persisted Neo4j subgraph.
        """
    )
    st.markdown("**Known limitations**")
    st.markdown(
        "- Vector-only retrieval is the default (Phase 4.2 MRR `0.964` vs graph-expanded "
        "`0.459`).\n"
        "- The corpus contains 5,000 selected PubMed abstracts, not all of PubMed.\n"
        "- PubMedQA reference answers are evaluation-only and never passed to retrieval or "
        "generation.\n"
        "- Automated claim verification flags contradictions and missing numbers, but always "
        "verify critical findings against the cited abstract."
    )
    provider = settings.llm.provider
    model = settings.llm.ollama_model if provider == "ollama" else provider_model(settings)
    st.caption(
        f"Provider: {provider} · Model: {model} · Neo4j: {safe_endpoint(settings.graph.uri)}"
    )

    st.divider()
    st.markdown("**Optional query decomposition**")
    status = ProviderBackedQueryDecomposer(settings).status()
    if status.available:
        st.info(status.message)
    else:
        st.warning(status.message)
    st.caption(
        "When enabled, the configured provider decides whether to split complex questions "
        "into bounded subquestions before merging and deduplicating retrieval results."
    )


__all__ = ["render_about"]
