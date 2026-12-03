"""Opt-in live Neo4j checks; configure NEO4J_PASSWORD and enable the test flag."""

from __future__ import annotations

import os

import pytest

from sci_graphrag.config import reload_settings
from sci_graphrag.graph.neo4j import Neo4jConnection, Neo4jGraphStore

pytestmark = pytest.mark.integration

if os.getenv("RUN_NEO4J_INTEGRATION_TESTS") != "1":
    pytest.skip(
        "Set RUN_NEO4J_INTEGRATION_TESTS=1 to run live Neo4j checks.",
        allow_module_level=True,
    )

NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")


def test_neo4j_connectivity_schema_and_vector_index(monkeypatch: pytest.MonkeyPatch) -> None:
    if not NEO4J_PASSWORD:
        pytest.skip("Set NEO4J_PASSWORD to run live Neo4j checks.")
    monkeypatch.setenv("NEO4J_PASSWORD", NEO4J_PASSWORD)
    settings = reload_settings()

    connection = Neo4jConnection(settings.graph)
    connection.connect()
    try:
        store = Neo4jGraphStore(connection, settings.graph)
        store.ensure_schema()
        index = store.ensure_vector_index()
        assert index["state"] == "ONLINE"
    finally:
        connection.close()
