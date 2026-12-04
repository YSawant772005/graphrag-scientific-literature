"""Sidebar service-status components."""

from __future__ import annotations

import streamlit as st

from app.services.generation_service import ProviderStatus
from app.services.runtime import Neo4jStatus


def render_service_status(
    neo4j: Neo4jStatus | None,
    provider: ProviderStatus | None,
) -> None:
    """Show concise reachability badges for Neo4j and the configured LLM provider."""
    st.subheader("Status")
    if neo4j is None:
        st.caption("Neo4j: unchecked")
    elif neo4j.available:
        st.success(f"Neo4j connected (`{neo4j.endpoint}`)", icon="✅")
    else:
        st.error("Neo4j unavailable", icon="⛔")
        st.caption(neo4j.message)

    if provider is None:
        st.caption("LLM: unchecked")
    elif provider.available:
        st.success(f"{provider.provider.upper()} · `{provider.model}`", icon="✅")
    else:
        st.warning(f"{provider.provider.upper()} unavailable", icon="⚠️")
        st.caption(provider.message)
