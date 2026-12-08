"""Application scope and limitations."""

from __future__ import annotations

import streamlit as st

from sci_graphrag.config import Settings


def render_about(settings: Settings) -> None:
    """Render a plain-language overview of how results are grounded."""
    _ = settings
    st.markdown(
        """
**How answers are built**
1. Searches a curated collection of 5,000 PubMed abstracts for relevant passages.
2. Checks every generated claim line by line against those exact passages.
3. Links directly to each supporting PubMed study and topic network.

**Please note**
- Semantic search is recommended for the highest ranking precision.
- Automated claim checks help catch unsupported statements; always check critical
  findings against the cited original abstract.
        """.strip()
    )


__all__ = ["render_about"]
