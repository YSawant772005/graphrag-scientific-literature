"""Read-only live Neo4j smoke checks for Phase 3 retrieval."""

from __future__ import annotations

import os

import pytest

from sci_graphrag.config import reload_settings
from sci_graphrag.embeddings import SentenceTransformerEncoder
from sci_graphrag.graph.neo4j import Neo4jConnection, Neo4jGraphStore
from sci_graphrag.retrieval import GdsSubgraphRanker

pytestmark = pytest.mark.integration

if os.getenv("RUN_NEO4J_INTEGRATION_TESTS") != "1":
    pytest.skip(
        "Set RUN_NEO4J_INTEGRATION_TESTS=1 to run live Neo4j checks.",
        allow_module_level=True,
    )


def test_live_vector_search_and_entity_expansion_are_read_only() -> None:
    settings = reload_settings()
    if not settings.graph.password.get_secret_value():
        pytest.skip("Configure the local Neo4j password to run live Neo4j checks.")

    connection = Neo4jConnection(settings.graph)
    connection.connect()
    try:
        store = Neo4jGraphStore(connection, settings.graph)
        query_embedding = (
            SentenceTransformerEncoder(settings)
            .encode(["What evidence describes clinical outcomes in humans?"])[0]
            .tolist()
        )
        vectors = store.vector_search(query_embedding, top_k=5)

        assert vectors
        assert len({row["chunk_id"] for row in vectors}) == len(vectors)
        assert all(0.0 <= float(row["score"]) <= 1.0 for row in vectors)

        seeds = [row["chunk_id"] for row in vectors]
        expanded = store.expand_chunks_by_entities(seeds, limit=5)
        assert len({row["chunk_id"] for row in expanded}) == len(expanded)
        assert not {row["chunk_id"] for row in expanded}.intersection(seeds)
        assert all(row["graph_distance"] == 2 for row in expanded)

        gds_scores = GdsSubgraphRanker(connection).score_chunks(
            seeds,
            algorithm="pagerank",
            filter_generic=True,
        )
        assert set(gds_scores) == set(seeds)
        assert all(0.0 <= score <= 1.0 for score in gds_scores.values())
    finally:
        connection.close()
