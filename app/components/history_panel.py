"""In-session search history controls."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

import streamlit as st

from app.services.retrieval_service import MODE_LABELS
from app.utils.formatting import safe_text
from app.utils.state import restore_search_history


def render_search_history(state: MutableMapping[str, Any]) -> None:
    """Render recent searches with non-intrusive restore controls."""
    history = state.get("search_history", [])
    with st.expander(f"Recent searches ({len(history)})", expanded=False):
        if not history:
            st.caption("Your recent searches will appear here.")
            return

        for index, entry in enumerate(history):
            with st.container(border=True):
                st.markdown(f"**{safe_text(entry.query, limit=78)}**")
                st.caption(
                    f"{MODE_LABELS[entry.options.mode]} · {entry.options.top_k} passages"
                )
                st.button(
                    "Open",
                    key=f"restore-search-{index}",
                    width="stretch",
                    on_click=restore_search_history,
                    args=(state, entry),
                )


__all__ = ["render_search_history"]
