"""Sidebar service-status components."""

from __future__ import annotations

import streamlit as st

from app.services.generation_service import ProviderStatus
from app.services.runtime import Neo4jStatus


def render_service_status(
    neo4j: Neo4jStatus | None,
    provider: ProviderStatus | None,
) -> None:
    """Show reachability hints for Neo4j and the configured generation provider."""
    st.subheader("Service status")
    if neo4j is None:
        st.caption("Neo4j status has not been checked.")
    elif neo4j.available:
        st.success("Neo4j endpoint reachable", icon="✅")
        st.caption(neo4j.message)
    else:
        st.error("Neo4j unavailable", icon="⛔")
        st.caption(neo4j.message)

    if provider is None:
        st.caption("Generation provider status has not been checked.")
    elif provider.available:
        st.success(f"{provider.provider.title()} endpoint configured", icon="✅")
        st.caption(provider.message)
    else:
        st.warning(f"{provider.provider.title()} unavailable", icon="⚠️")
        st.caption(provider.message)
        st.caption(
            "You can still search and inspect retrieved evidence. No answer will be "
            "fabricated while the provider is unavailable."
        )
