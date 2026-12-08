"""Page header and scientific-research framing."""

from __future__ import annotations

import html

import streamlit as st


def render_header(app_name: str) -> None:
    """Render the product name, scope, and a crisp evidence-first framing."""
    safe_name = html.escape(app_name)
    st.markdown(
        f"""
        <div class="sg-hero">
            <div class="sg-hero-top">
                <span class="sg-badge">Biomedical Research Assistant</span>
                <span class="sg-pills">
                    <span class="sg-pill">5,000 PubMed Studies</span>
                    <span class="sg-pill">Claim-Verified</span>
                    <span class="sg-pill">Source Passages</span>
                </span>
            </div>
            <h1 class="sg-hero-title">{safe_name}</h1>
            <p class="sg-hero-sub">
                Ask any clinical or biomedical question to synthesize verified findings directly
                from peer-reviewed PubMed abstracts and explore linked concepts.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


__all__ = ["render_header"]
