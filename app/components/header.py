"""Page header and scientific-research framing."""

from __future__ import annotations

import html

import streamlit as st


def render_header(app_name: str) -> None:
    """Render a minimal, high-contrast page title and one-line subtitle."""
    safe_name = html.escape(app_name)
    st.markdown(
        f"""
        <div class="sg-hero">
            <h1 class="sg-hero-title">{safe_name}</h1>
            <p class="sg-hero-sub">
                Evidence-grounded biomedical Q&amp;A over 5,000 PubMed abstracts with
                claim-level verification and Neo4j graph exploration.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
