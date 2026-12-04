"""Application scope, limitations, and optional query-decomposition placeholder."""

from __future__ import annotations

import streamlit as st

from app.services.generation_service import provider_model
from app.services.query_decomposition import ProviderBackedQueryDecomposer
from app.utils.config import safe_endpoint
from sci_graphrag.config import Settings


def render_about(settings: Settings) -> None:
    """Render scope, limitations, and the reserved query-decomposition interface."""
    with st.expander("About this application and its limits"):
        st.markdown(
            """
**Pipeline.** The app reuses the project's existing components end to end:

1. Embed the question with the configured `all-MiniLM-L6-v2` encoder.
2. Retrieve vector seeds from the existing Neo4j `chunk_embedding` index.
3. Optionally expand through persisted Chunk–Entity–Chunk `MENTIONS` paths.
4. Rank with the existing production formula without changing its weights.
5. Generate a structured answer with the configured provider, validating every
   citation against the evidence that was actually supplied.
6. Load only the current result's persisted subgraph for visual inspection.
            """
        )
        st.markdown("**Known limitations**")
        st.markdown(
            "- Vector-only retrieval is the default. Phase 4.2 found that the current graph\n"
            "  reranker reduces ranking quality on the 200-question evaluation sample.\n"
            "- Graph-expanded retrieval is experimental and may return different evidence.\n"
            "- Answers require a running configured provider. This project defaults to\n"
            "  Ollama (`llama3.1` at `http://localhost:11434`).\n"
            "- If the provider is unavailable, no answer is generated. Retrieved evidence\n"
            "  remains available and is never replaced with a mock answer.\n"
            "- The corpus contains 5,000 PubMed abstracts, not all of PubMed. Absence of\n"
            "  evidence in this corpus does not mean absence of evidence in the literature.\n"
            "- PubMedQA reference answers and context labels are evaluation-only and are\n"
            "  never passed into retrieval or generation.\n"
            "- The graph view is bounded per query and does not display the full graph."
        )
        provider = settings.llm.provider
        model = settings.llm.ollama_model if provider == "ollama" else provider_model(settings)
        st.caption(
            f"Provider: {provider} · Model: {model} · Neo4j: {safe_endpoint(settings.graph.uri)}"
        )

    with st.expander("Optional query decomposition (interface only)"):
        status = ProviderBackedQueryDecomposer(settings).status()
        st.info(status.message)
        st.text_area(
            "Decomposition preview",
            value="Not implemented in Phase 5.1.",
            disabled=True,
            height=80,
        )
        st.caption(
            "The integration point is `app/services/query_decomposition.py`. A future "
            "implementation must use a reviewed provider prompt and validate every "
            "sub-question before retrieval."
        )


__all__ = ["render_about"]
