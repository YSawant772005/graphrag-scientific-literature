"""In-session search history controls."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

import streamlit as st

from app.utils.formatting import safe_text
from app.utils.state import restore_search_history


def render_search_history(state: MutableMapping[str, Any]) -> None:
    """Render recent successful searches with non-intrusive restore controls."""
    history = state.get("search_history", [])
    with st.expander(f"Recent searches ({len(history)})", expanded=False):
        if not history:
            st.caption("No saved searches in this session yet.")
            return

        for index, entry in enumerate(history):
            st.markdown(f"**{safe_text(entry.query, limit=85)}**")
            st.caption(f"{entry.options.mode.title()} · top-{entry.options.top_k}")
            st.button(
                "Restore",
                key=f"restore-search-{index}",
                width="stretch",
                on_click=restore_search_history,
                args=(state, entry),
            )


__all__ = ["render_search_history"]
