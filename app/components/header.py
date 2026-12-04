"""Page header and scientific-research framing."""

from __future__ import annotations

import streamlit as st


def render_header(app_name: str) -> None:
    """Render the application title, purpose, and scope notice."""
    st.title(app_name)
    st.markdown(
        "Ask a scientific question, retrieve inspectable evidence from the indexed PubMed "
        "corpus, and explore the article–chunk–entity subgraph connected to that evidence."
    )
    st.caption(
        "Retrieval is grounded in the project's existing 5,000-article corpus. "
        "Answers are generated only when a configured LLM provider is available; "
        "retrieved evidence is always shown separately."
    )
