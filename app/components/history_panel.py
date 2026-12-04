"""In-session search history controls."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

import streamlit as st

from app.utils.formatting import safe_text
from app.utils.state import restore_search_history


def render_search_history(state: MutableMapping[str, Any]) -> None:
    """Render recent successful searches and restore a saved result without re-querying."""
    history = state.get("search_history", [])
    with st.expander(f"Recent searches ({len(history)})", expanded=False):
        if not history:
            st.caption("Completed searches from this session will appear here.")
            return

        for index, entry in enumerate(history):
            query_column, restore_column = st.columns([5, 1])
            query_column.text(safe_text(entry.query, limit=180))
            comparison_label = " · both strategies" if entry.comparison is not None else ""
            decomposition_label = (
                " · decomposed"
                if entry.decomposition is not None and entry.decomposition.used
                else ""
            )
            query_column.caption(
                f"{entry.options.label} · top-{entry.options.top_k}"
                f"{comparison_label}{decomposition_label}"
            )
            if restore_column.button("Restore", key=f"restore-search-{index}"):
                restore_search_history(state, entry)
                st.rerun()


__all__ = ["render_search_history"]
