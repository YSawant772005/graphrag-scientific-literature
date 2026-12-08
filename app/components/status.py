"""Sidebar service-status hook (intentionally silent in the user-facing UI)."""

from __future__ import annotations

from app.services.generation_service import ProviderStatus
from app.services.runtime import Neo4jStatus


def render_service_status(
    neo4j: Neo4jStatus | None,
    provider: ProviderStatus | None,
) -> None:
    """Keep user-facing UI free of internal database, API-key, or provider diagnostics."""
    _ = (neo4j, provider)
    return None
