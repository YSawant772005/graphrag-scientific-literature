"""Unit tests for Neo4j connection management and idempotent graph writes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from sci_graphrag.config.settings import GraphSettings
from sci_graphrag.graph.neo4j import (
    GraphValidationError,
    Neo4jConnection,
    Neo4jConnectionError,
    Neo4jGraphStore,
)


class FakeRecord(dict[str, Any]):
    def data(self) -> dict[str, Any]:
        return dict(self)


class FakeResult:
    def __init__(self, rows: Sequence[Mapping[str, Any]] = ()) -> None:
        self.rows = [FakeRecord(row) for row in rows]

    def single(self, strict: bool = False) -> FakeRecord | None:
        if strict and len(self.rows) != 1:
            raise AssertionError(f"Expected one row, got {len(self.rows)}")
        return self.rows[0] if self.rows else None

    def consume(self) -> None:
        return None

    def __iter__(self):
        return iter(self.rows)


class FakeTransaction:
    def __init__(self, session: FakeSession) -> None:
        self.session = session

    def run(self, query: str, parameters: Mapping[str, Any] | None = None) -> FakeResult:
        self.session.queries.append((query, parameters or {}))
        rows = (parameters or {}).get("rows", [])
        return FakeResult([{"processed": len(rows)}])


class FakeSession:
    def __init__(self) -> None:
        self.queries: list[tuple[str, Mapping[str, Any]]] = []
        self.knn_rows: list[Mapping[str, Any]] = []
        self.vector_rows: list[Mapping[str, Any]] = []
        self.expansion_rows: list[Mapping[str, Any]] = []
        self.cypher_versions = ["5", "25"]
        self.index_rows: list[Mapping[str, Any]] = [
            {
                "name": "chunk_embedding",
                "state": "ONLINE",
                "entityType": "NODE",
                "labelsOrTypes": ["Chunk"],
                "properties": ["embedding"],
                "options": {
                    "indexConfig": {
                        "vector.dimensions": 384,
                        "vector.similarity_function": "COSINE",
                    }
                },
            }
        ]
        self.projection_node_count = 3

    def __enter__(self) -> FakeSession:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def run(self, query: str, parameters: Mapping[str, Any] | None = None) -> FakeResult:
        params = parameters or {}
        self.queries.append((query, params))
        if "dbms.components()" in query:
            return FakeResult([{"versions": self.cypher_versions}])
        if "SEARCH c IN" in query or "queryNodes" in query:
            return FakeResult(self.vector_rows)
        if "shared_entities" in query:
            return FakeResult(self.expansion_rows)
        if "SHOW VECTOR INDEXES" in query:
            return FakeResult(self.index_rows)
        if "gds.graph.project" in query:
            return FakeResult(
                [{"graphName": params.get("graph_name"), "nodeCount": self.projection_node_count}]
            )
        if "gds.knn.stream" in query:
            return FakeResult(self.knn_rows)
        if "gds.graph.drop" in query:
            return FakeResult([{"graphName": params.get("graph_name")}])
        return FakeResult()

    def execute_write(self, callback: Any, *args: Any, **kwargs: Any) -> Any:
        return callback(FakeTransaction(self), *args, **kwargs)


class FakeDriver:
    def __init__(self, *, fail_connectivity: bool = False) -> None:
        self.session_instance = FakeSession()
        self.fail_connectivity = fail_connectivity
        self.closed = False
        self.access_modes: list[Any] = []

    def verify_connectivity(self) -> None:
        if self.fail_connectivity:
            raise OSError("connection refused")

    def session(
        self,
        *,
        database: str,
        default_access_mode: Any | None = None,
    ) -> FakeSession:
        assert database == "neo4j"
        if default_access_mode is not None:
            self.access_modes.append(default_access_mode)
        return self.session_instance

    def close(self) -> None:
        self.closed = True


def _store(
    *,
    driver: FakeDriver | None = None,
    **settings_overrides: Any,
) -> tuple[Neo4jGraphStore, FakeDriver]:
    active_driver = driver or FakeDriver()
    settings = GraphSettings(**settings_overrides)
    connection = Neo4jConnection(settings, driver=active_driver)
    connection.connect()
    return Neo4jGraphStore(connection, settings), active_driver


def test_connection_validates_and_closes_driver() -> None:
    driver = FakeDriver()
    connection = Neo4jConnection(GraphSettings(), driver=driver)

    connection.connect()
    connection.close()

    assert driver.closed


def test_connection_failure_is_explicit_and_closes_driver() -> None:
    driver = FakeDriver(fail_connectivity=True)
    connection = Neo4jConnection(GraphSettings(), driver=driver)

    with pytest.raises(Neo4jConnectionError, match="Could not connect"):
        connection.connect()

    assert driver.closed


def test_session_requires_open_connection() -> None:
    connection = Neo4jConnection(GraphSettings())

    with pytest.raises(Neo4jConnectionError, match="has not been opened"):
        connection.session()

    with pytest.raises(Neo4jConnectionError, match="has not been opened"):
        connection.read_session()


def test_vector_search_uses_read_only_cypher25_query() -> None:
    driver = FakeDriver()
    driver.session_instance.vector_rows = [
        {
            "chunk_id": "1:semantic:0000",
            "article_id": "pmid:1",
            "text": "evidence",
            "embedding": [0.1] * 384,
            "score": 1.0,
        }
    ]
    store, _ = _store(driver=driver)

    rows = store.vector_search([0.1] * 384, top_k=1)

    assert rows[0]["chunk_id"] == "1:semantic:0000"
    assert driver.access_modes[-1] == "READ"
    query = next(query for query, _ in driver.session_instance.queries if "SEARCH c IN" in query)
    assert "CYPHER 25" in query
    assert "VECTOR INDEX chunk_embedding" in query


def test_auto_vector_search_falls_back_when_cypher25_is_unavailable() -> None:
    driver = FakeDriver()
    driver.session_instance.cypher_versions = ["5"]
    store, _ = _store(driver=driver)

    store.vector_search([0.1] * 384, top_k=1)

    assert any("queryNodes" in query for query, _ in driver.session_instance.queries)
    assert not any("SEARCH c IN" in query for query, _ in driver.session_instance.queries)
    assert driver.access_modes[-1] == "READ"


@pytest.mark.parametrize(
    ("embedding", "top_k", "message"),
    [
        ([0.1] * 383, 1, "384 values"),
        ([float("nan")] + [0.1] * 383, 1, "finite numbers"),
        ([0.1] * 384, 0, "positive integer"),
    ],
)
def test_vector_search_rejects_invalid_inputs(
    embedding: list[float],
    top_k: int,
    message: str,
) -> None:
    store, driver = _store()

    with pytest.raises(GraphValidationError, match=message):
        store.vector_search(embedding, top_k=top_k)

    assert not driver.session_instance.queries


def test_entity_expansion_is_read_only_and_limited_to_shared_entities() -> None:
    driver = FakeDriver()
    driver.session_instance.expansion_rows = [
        {
            "chunk_id": "2:semantic:0000",
            "article_id": "pmid:2",
            "text": "related evidence",
            "embedding": [0.1] * 384,
            "shared_entities": ["cancer"],
            "source_seed_ids": ["1:semantic:0000"],
            "shared_entity_count": 1,
            "graph_distance": 2,
        }
    ]
    store, _ = _store(driver=driver)

    rows = store.expand_chunks_by_entities(["1:semantic:0000"], limit=5)

    assert rows[0]["graph_distance"] == 2
    assert driver.access_modes[-1] == "READ"
    query, parameters = driver.session_instance.queries[-1]
    assert "(seed)-[:MENTIONS]->(entity:Entity)<-[:MENTIONS]-(candidate:Chunk)" in query
    assert parameters == {"seed_ids": ["1:semantic:0000"], "limit": 5}


def test_schema_and_node_writes_use_unwind_merge_and_transactions() -> None:
    store, driver = _store()

    store.ensure_schema()
    assert (
        store.upsert_articles([{"article_id": "pmid:1", "title": "Article", "pub_date": "2024"}])
        == 1
    )
    embedding = [0.1] * 384
    assert (
        store.upsert_chunks(
            [
                {
                    "chunk_id": "1:semantic:0000",
                    "article_id": "pmid:1",
                    "text": "abstract",
                    "embedding": embedding,
                }
            ]
        )
        == 1
    )
    assert store.upsert_entities([{"name": "cancer", "type": "ENTITY"}]) == 1
    assert (
        store.link_articles_to_chunks([{"article_id": "pmid:1", "chunk_id": "1:semantic:0000"}])
        == 1
    )
    assert (
        store.link_chunks_to_entities(
            [{"chunk_id": "1:semantic:0000", "name": "cancer", "type": "ENTITY"}]
        )
        == 1
    )

    queries = [query for query, _ in driver.session_instance.queries]
    assert sum("CREATE CONSTRAINT" in query for query in queries) == 3
    assert all("UNWIND $rows" in query and "MERGE" in query for query in queries[3:])
    assert any("HAS_CHUNK" in query and "MERGE" in query for query in queries)
    assert any("MENTIONS" in query and "MERGE" in query for query in queries)


def test_chunk_embeddings_require_exact_dimension_and_finite_values() -> None:
    store, driver = _store()
    base = {
        "chunk_id": "1:semantic:0000",
        "article_id": "pmid:1",
        "text": "abstract",
    }

    with pytest.raises(GraphValidationError, match="384 values"):
        store.upsert_chunks([{**base, "embedding": [0.1] * 383}])
    with pytest.raises(GraphValidationError, match="finite"):
        store.upsert_chunks([{**base, "embedding": [float("nan")] + [0.1] * 383}])
    assert not any("UNWIND $rows" in query for query, _ in driver.session_instance.queries)


def test_vector_index_must_be_online_and_match_dimension_and_cosine() -> None:
    store, driver = _store()

    index = store.ensure_vector_index()

    assert index["state"] == "ONLINE"
    create_query = next(
        query for query, _ in driver.session_instance.queries if "CREATE VECTOR INDEX" in query
    )
    assert "vector.dimensions`: 384" in create_query
    assert "vector.similarity_function`: 'cosine'" in create_query

    with pytest.raises(GraphValidationError, match="Invalid Neo4j identifier"):
        _store(vector_index_name="wrong; DROP DATABASE neo4j")


def test_vector_index_rejects_mismatched_online_index() -> None:
    driver = FakeDriver()
    driver.session_instance.index_rows[0] = {
        **driver.session_instance.index_rows[0],
        "options": {
            "indexConfig": {
                "vector.dimensions": 768,
                "vector.similarity_function": "COSINE",
            }
        },
    }
    store, _ = _store(driver=driver)

    with pytest.raises(Neo4jConnectionError, match="does not match"):
        store.ensure_vector_index()


def test_vector_index_timeout_does_not_claim_readiness() -> None:
    driver = FakeDriver()
    driver.session_instance.index_rows[0] = {
        **driver.session_instance.index_rows[0],
        "state": "POPULATING",
    }
    store, _ = _store(driver=driver, vector_index_wait_seconds=0.01)

    with pytest.raises(Neo4jConnectionError, match="did not become ONLINE"):
        store.ensure_vector_index()


def test_similarity_write_rejects_self_edges_and_scores_at_threshold() -> None:
    store, driver = _store(similarity_threshold=0.85)

    with pytest.raises(GraphValidationError, match="Self-referential"):
        store.link_similar_chunks(
            [{"source_id": "same", "target_id": "same", "cosine_similarity": 0.9}]
        )
    with pytest.raises(GraphValidationError, match="exceed"):
        store.link_similar_chunks([{"source_id": "a", "target_id": "b", "cosine_similarity": 0.85}])
    assert not any("SEMANTIC_SIMILAR" in query for query, _ in driver.session_instance.queries)


def test_gds_knn_converts_normalized_cosine_and_batches_unique_edges() -> None:
    store, driver = _store(batch_size=2, similarity_top_k=3)
    driver.session_instance.knn_rows = [
        {
            "source_id": "1:semantic:0000",
            "target_id": "2:semantic:0000",
            "cosine_similarity": 0.9,
            "candidate_directions": 2,
        },
        {
            "source_id": "1:semantic:0000",
            "target_id": "3:semantic:0000",
            "cosine_similarity": 0.85,
            "candidate_directions": 2,
        },
    ]

    stats = store.create_semantic_similarity_relationships(
        expected_chunk_count=3,
        batch_size=2,
        top_k=3,
        concurrency=1,
        random_seed=42,
    )

    assert stats == {
        "relationships": 1,
        "write_batches": 1,
        "candidate_limit_per_chunk": 3,
        "knn_neighbor_candidates": 4,
        "unique_candidate_pairs": 2,
        "qualifying_unique_pairs": 1,
    }
    queries = [query for query, _ in driver.session_instance.queries]
    knn_query = next(query for query in queries if "gds.knn.stream" in query)
    assert "2.0 * similarity - 1.0" in knn_query
    assert "count(*) AS candidate_directions" in knn_query
    assert any("gds.graph.drop" in query for query in queries)


def test_gds_seed_requires_single_concurrency() -> None:
    store, driver = _store()

    with pytest.raises(ValueError, match="requires concurrency=1"):
        store.create_semantic_similarity_relationships(
            expected_chunk_count=3,
            batch_size=10,
            top_k=2,
            concurrency=2,
            random_seed=42,
        )

    assert not any("gds.knn.stream" in query for query, _ in driver.session_instance.queries)
