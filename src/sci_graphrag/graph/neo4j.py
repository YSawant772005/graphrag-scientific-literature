"""Neo4j connection, schema management, and batched graph writes."""

from __future__ import annotations

import logging
import math
import re
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Protocol

from sci_graphrag.config.settings import GraphSettings

LOGGER = logging.getLogger(__name__)
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class Neo4jConnectionError(RuntimeError):
    """Raised when Neo4j connectivity or graph setup cannot be verified."""


class GraphValidationError(ValueError):
    """Raised when an input row violates the Phase 2 graph contract."""


class Neo4jResult(Protocol):
    def single(self, strict: bool = False) -> Mapping[str, Any] | None: ...

    def consume(self) -> Any: ...


class Neo4jRecord(Protocol):
    def data(self) -> dict[str, Any]: ...


class Neo4jSession(Protocol):
    def run(
        self, query: str, parameters: Mapping[str, Any] | None = None
    ) -> Iterator[Neo4jRecord]: ...

    def execute_write(self, transaction: Any, *args: Any, **kwargs: Any) -> Any: ...

    def __enter__(self) -> Neo4jSession: ...

    def __exit__(self, *args: Any) -> None: ...


class Neo4jDriver(Protocol):
    def verify_connectivity(self) -> None: ...

    def session(
        self,
        *,
        database: str,
        default_access_mode: Any | None = None,
    ) -> Neo4jSession: ...

    def close(self) -> None: ...


class Neo4jConnection:
    """Lifecycle wrapper around the official Neo4j Python driver."""

    def __init__(
        self,
        settings: GraphSettings,
        *,
        driver: Neo4jDriver | None = None,
    ) -> None:
        self.settings = settings
        self._driver = driver

    def connect(self) -> None:
        """Create the official driver when needed and validate connectivity."""
        try:
            if self._driver is None:
                from neo4j import GraphDatabase

                self._driver = GraphDatabase.driver(
                    self.settings.uri,
                    auth=(self.settings.user, self.settings.password.get_secret_value()),
                )
            self._driver.verify_connectivity()
        except ImportError as exc:
            raise Neo4jConnectionError(
                "The Neo4j Python driver is unavailable; install the Phase 2 extra."
            ) from exc
        except Exception as exc:
            self.close()
            LOGGER.error(
                "Neo4j connectivity validation failed (%s).",
                type(exc).__name__,
            )
            raise Neo4jConnectionError(
                "Could not connect to Neo4j; check the configured endpoint, credentials, "
                "and server availability."
            ) from exc
        LOGGER.info("Validated Neo4j connectivity for database %s", self.settings.database)

    def session(self) -> Neo4jSession:
        """Open a session for the configured database."""
        if self._driver is None:
            raise Neo4jConnectionError("Neo4j connection has not been opened.")
        return self._driver.session(database=self.settings.database)

    def read_session(self) -> Neo4jSession:
        """Open a Neo4j session that routes queries as read-only."""
        if self._driver is None:
            raise Neo4jConnectionError("Neo4j connection has not been opened.")
        try:
            from neo4j import READ_ACCESS
        except ImportError as exc:
            raise Neo4jConnectionError(
                "The Neo4j Python driver is unavailable; install the Phase 2 extra."
            ) from exc
        return self._driver.session(
            database=self.settings.database,
            default_access_mode=READ_ACCESS,
        )

    def close(self) -> None:
        """Close the driver and release its connection pool."""
        if self._driver is not None:
            self._driver.close()
            self._driver = None


class Neo4jGraphStore:
    """Idempotent operations for the Phase 2 Neo4j schema."""

    def __init__(self, connection: Neo4jConnection, settings: GraphSettings) -> None:
        self.connection = connection
        self.settings = settings
        self._resolved_vector_query_mode: str | None = None
        self._validate_identifier(settings.vector_index_name)

    @staticmethod
    def _validate_identifier(value: str) -> None:
        if not _IDENTIFIER.fullmatch(value):
            raise GraphValidationError(
                f"Invalid Neo4j identifier {value!r}; use letters, digits, and underscores."
            )

    @staticmethod
    def _write_transaction(
        transaction: Any,
        query: str,
        rows: Sequence[Mapping[str, Any]],
    ) -> int:
        result = transaction.run(query, {"rows": rows})
        record = result.single()
        return int(record["processed"]) if record is not None else 0

    def _write_rows(self, query: str, rows: Sequence[Mapping[str, Any]]) -> int:
        if not rows:
            return 0
        with self.connection.session() as session:
            return int(session.execute_write(self._write_transaction, query, rows))

    def _run(self, query: str, parameters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        with self.connection.session() as session:
            return [record.data() for record in session.run(query, parameters)]

    def ensure_schema(self) -> None:
        """Create uniqueness constraints required for duplicate-safe MERGE writes."""
        statements = (
            "CREATE CONSTRAINT article_id_unique IF NOT EXISTS "
            "FOR (a:Article) REQUIRE a.article_id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS "
            "FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
            "CREATE CONSTRAINT entity_identity_unique IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE (e.name, e.type) IS UNIQUE",
        )
        for statement in statements:
            with self.connection.session() as session:
                session.run(statement).consume()
        LOGGER.info("Ensured Article, Chunk, and Entity uniqueness constraints")

    def upsert_articles(self, rows: Sequence[Mapping[str, Any]]) -> int:
        query = """
        UNWIND $rows AS row
        MERGE (a:Article {article_id: row.article_id})
        SET a.title = row.title, a.pub_date = row.pub_date
        RETURN count(*) AS processed
        """
        return self._write_rows(query, rows)

    def upsert_chunks(self, rows: Sequence[Mapping[str, Any]]) -> int:
        for row in rows:
            embedding = row.get("embedding")
            if not isinstance(embedding, Sequence) or isinstance(embedding, (str, bytes)):
                raise GraphValidationError("Every Chunk requires a numeric embedding list.")
            if len(embedding) != self.settings.embedding_dimension:
                raise GraphValidationError(
                    f"Chunk {row.get('chunk_id')!r} embedding must contain "
                    f"{self.settings.embedding_dimension} values; got {len(embedding)}."
                )
            valid_values = all(
                isinstance(value, (int, float)) and math.isfinite(float(value))
                for value in embedding
            )
            if not valid_values:
                raise GraphValidationError("Embedding values must be finite numbers.")

        query = """
        UNWIND $rows AS row
        MERGE (c:Chunk {chunk_id: row.chunk_id})
        SET c.text = row.text, c.embedding = row.embedding,
            c.article_id = row.article_id
        RETURN count(*) AS processed
        """
        return self._write_rows(query, rows)

    def upsert_entities(self, rows: Sequence[Mapping[str, Any]]) -> int:
        query = """
        UNWIND $rows AS row
        MERGE (e:Entity {name: row.name, type: row.type})
        RETURN count(*) AS processed
        """
        return self._write_rows(query, rows)

    def link_articles_to_chunks(self, rows: Sequence[Mapping[str, Any]]) -> int:
        query = """
        UNWIND $rows AS row
        MATCH (a:Article {article_id: row.article_id})
        MATCH (c:Chunk {chunk_id: row.chunk_id})
        MERGE (a)-[:HAS_CHUNK]->(c)
        RETURN count(*) AS processed
        """
        return self._write_rows(query, rows)

    def link_chunks_to_entities(self, rows: Sequence[Mapping[str, Any]]) -> int:
        query = """
        UNWIND $rows AS row
        MATCH (c:Chunk {chunk_id: row.chunk_id})
        MATCH (e:Entity {name: row.name, type: row.type})
        MERGE (c)-[:MENTIONS]->(e)
        RETURN count(*) AS processed
        """
        return self._write_rows(query, rows)

    def link_similar_chunks(self, rows: Sequence[Mapping[str, Any]]) -> int:
        query = """
        UNWIND $rows AS row
        MATCH (source:Chunk {chunk_id: row.source_id})
        MATCH (target:Chunk {chunk_id: row.target_id})
        MERGE (source)-[r:SEMANTIC_SIMILAR]->(target)
        SET r.cosine_similarity = row.cosine_similarity
        RETURN count(*) AS processed
        """
        for row in rows:
            if row["source_id"] == row["target_id"]:
                raise GraphValidationError("Self-referential similarity links are not allowed.")
            similarity = float(row["cosine_similarity"])
            if not math.isfinite(similarity) or similarity <= self.settings.similarity_threshold:
                raise GraphValidationError(
                    "SEMANTIC_SIMILAR relationships must exceed the configured threshold."
                )
        return self._write_rows(query, rows)

    def _vector_search_mode(self, session: Neo4jSession) -> str:
        configured_mode = self.settings.vector_query_mode
        if configured_mode != "auto":
            return configured_mode
        if self._resolved_vector_query_mode is not None:
            return self._resolved_vector_query_mode

        result = session.run(
            "CALL dbms.components() YIELD name, versions WHERE name = 'Cypher' RETURN versions"
        ).single()
        versions = result.get("versions", []) if result is not None else []
        self._resolved_vector_query_mode = "cypher25" if "25" in versions else "legacy"
        return self._resolved_vector_query_mode

    def vector_search(
        self,
        embedding: Sequence[float],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Return nearest Chunk records using the configured read-only vector search."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise GraphValidationError("top_k must be a positive integer.")
        if top_k > 2_147_483_647:
            raise GraphValidationError("top_k exceeds Neo4j's supported integer range.")
        if not isinstance(embedding, Sequence) or isinstance(embedding, (str, bytes)):
            raise GraphValidationError("Query embedding must be a numeric sequence.")
        if len(embedding) != self.settings.embedding_dimension:
            raise GraphValidationError(
                f"Query embedding must contain {self.settings.embedding_dimension} values."
            )
        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            for value in embedding
        ):
            raise GraphValidationError("Query embedding values must be finite numbers.")

        parameters = {
            "embedding": [float(value) for value in embedding],
            "top_k": top_k,
            "index_name": self.settings.vector_index_name,
        }
        try:
            from neo4j.exceptions import Neo4jError
        except ImportError as exc:
            raise Neo4jConnectionError(
                "The Neo4j Python driver is unavailable; install the Phase 2 extra."
            ) from exc

        try:
            with self.connection.read_session() as session:
                mode = self._vector_search_mode(session)
                if mode == "cypher25":
                    query = f"""
                    CYPHER 25
                    MATCH (c:Chunk)
                    SEARCH c IN (
                      VECTOR INDEX {self.settings.vector_index_name}
                      FOR $embedding
                      LIMIT $top_k
                    )
                    SCORE AS score
                    RETURN c.chunk_id AS chunk_id, c.article_id AS article_id,
                           c.text AS text, c.embedding AS embedding, score
                    ORDER BY score DESC
                    """
                else:
                    query = """
                    CALL db.index.vector.queryNodes($index_name, $top_k, $embedding)
                    YIELD node, score
                    RETURN node.chunk_id AS chunk_id, node.article_id AS article_id,
                           node.text AS text, node.embedding AS embedding, score
                    ORDER BY score DESC
                    """
                return [record.data() for record in session.run(query, parameters)]
        except Neo4jError as exc:
            LOGGER.error("Neo4j vector search failed (%s).", type(exc).__name__)
            raise Neo4jConnectionError("Neo4j vector search failed.") from exc

    def expand_chunks_by_entities(
        self,
        seed_chunk_ids: Sequence[str],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Find non-seed Chunks two relationships away through shared Entity nodes."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise GraphValidationError("Expansion limit must be a positive integer.")
        if limit > 2_147_483_647:
            raise GraphValidationError("Expansion limit exceeds Neo4j's supported integer range.")
        if not isinstance(seed_chunk_ids, Sequence) or isinstance(seed_chunk_ids, (str, bytes)):
            raise GraphValidationError("Seed Chunk IDs must be a sequence of strings.")
        if any(not isinstance(chunk_id, str) or not chunk_id for chunk_id in seed_chunk_ids):
            raise GraphValidationError("Seed Chunk IDs must be non-empty strings.")
        seed_ids = list(dict.fromkeys(seed_chunk_ids))
        if not seed_ids:
            return []

        query = """
        MATCH (seed:Chunk)
        WHERE seed.chunk_id IN $seed_ids
        MATCH (seed)-[:MENTIONS]->(entity:Entity)<-[:MENTIONS]-(candidate:Chunk)
        WHERE NOT candidate.chunk_id IN $seed_ids
        WITH candidate,
             collect(DISTINCT entity.name) AS shared_entities,
             collect(DISTINCT seed.chunk_id) AS source_seed_ids
        RETURN candidate.chunk_id AS chunk_id,
               candidate.article_id AS article_id,
               candidate.text AS text,
               candidate.embedding AS embedding,
               shared_entities,
               source_seed_ids,
               size(shared_entities) AS shared_entity_count,
               2 AS graph_distance
        ORDER BY shared_entity_count DESC, candidate.chunk_id
        LIMIT $limit
        """
        try:
            from neo4j.exceptions import Neo4jError
        except ImportError as exc:
            raise Neo4jConnectionError(
                "The Neo4j Python driver is unavailable; install the Phase 2 extra."
            ) from exc

        try:
            with self.connection.read_session() as session:
                return [
                    record.data()
                    for record in session.run(query, {"seed_ids": seed_ids, "limit": limit})
                ]
        except Neo4jError as exc:
            LOGGER.error("Neo4j entity expansion failed (%s).", type(exc).__name__)
            raise Neo4jConnectionError("Neo4j entity expansion failed.") from exc

    def ensure_vector_index(self) -> dict[str, Any]:
        """Create the vector index and wait until Neo4j reports it ONLINE."""
        index_name = self.settings.vector_index_name
        create_query = f"""
        CREATE VECTOR INDEX {index_name} IF NOT EXISTS
        FOR (c:Chunk)
        ON c.embedding
        OPTIONS {{indexConfig: {{
          `vector.dimensions`: {self.settings.embedding_dimension},
          `vector.similarity_function`: '{self.settings.similarity_function}'
        }}}}
        """
        with self.connection.session() as session:
            session.run(create_query).consume()

        show_query = """
        SHOW VECTOR INDEXES
        YIELD name, state, entityType, labelsOrTypes, properties, options
        WHERE name = $index_name
        RETURN name, state, entityType, labelsOrTypes, properties, options
        """
        deadline = time.monotonic() + self.settings.vector_index_wait_seconds
        while True:
            rows = self._run(show_query, {"index_name": index_name})
            if rows:
                index = rows[0]
                if index.get("state") == "ONLINE":
                    options = index.get("options") or {}
                    index_config = options.get("indexConfig") or {}
                    dimensions = index_config.get("vector.dimensions")
                    similarity = index_config.get("vector.similarity_function")
                    if (
                        index.get("entityType") != "NODE"
                        or "Chunk" not in index.get("labelsOrTypes", [])
                        or "embedding" not in index.get("properties", [])
                        or dimensions != self.settings.embedding_dimension
                        or str(similarity).lower() != self.settings.similarity_function
                    ):
                        raise Neo4jConnectionError(
                            "The configured vector index is ONLINE but does not match the "
                            "Chunk embedding contract."
                        )
                    LOGGER.info("Vector index %s is ONLINE", index_name)
                    return index
            if time.monotonic() >= deadline:
                state = rows[0].get("state") if rows else "not found"
                raise Neo4jConnectionError(
                    f"Vector index {index_name!r} did not become ONLINE; state={state!r}."
                )
            time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))

    def _write_semantic_batch(self, rows: Sequence[Mapping[str, Any]]) -> int:
        return self.link_similar_chunks(rows)

    def create_semantic_similarity_relationships(
        self,
        *,
        expected_chunk_count: int,
        batch_size: int,
        top_k: int,
        concurrency: int,
        random_seed: int,
    ) -> dict[str, int]:
        """Create bounded cosine-neighbor edges via Neo4j GDS kNN.

        GDS normalizes cosine from [-1, 1] to [0, 1]. Scores are converted back
        before applying the project's raw-cosine threshold. GDS requires
        concurrency=1 when a random seed is supplied.
        """
        if min(batch_size, top_k, concurrency) <= 0:
            raise ValueError("batch_size, top_k, and concurrency must be positive")
        if concurrency != 1:
            raise ValueError("GDS kNN requires concurrency=1 when random_seed is set.")

        graph_name = f"phase2_chunks_{uuid.uuid4().hex}"
        projection_query = """
        CALL gds.graph.project(
          $graph_name, 'Chunk', '*', {nodeProperties: ['embedding']}
        )
        YIELD graphName, nodeCount
        RETURN graphName, nodeCount
        """
        knn_query = """
        CALL gds.knn.stream($graph_name, {
          topK: $top_k,
          nodeProperties: {embedding: 'COSINE'},
          sampleRate: 1.0,
          randomSeed: $random_seed,
          concurrency: $concurrency,
          deltaThreshold: 0.0
        })
        YIELD node1, node2, similarity
        WITH gds.util.asNode(node1) AS left,
             gds.util.asNode(node2) AS right,
             2.0 * similarity - 1.0 AS raw_cosine
        WHERE left.chunk_id <> right.chunk_id
        WITH CASE WHEN left.chunk_id < right.chunk_id THEN left ELSE right END AS source,
             CASE WHEN left.chunk_id < right.chunk_id THEN right ELSE left END AS target,
             raw_cosine
        WITH source, target,
             max(raw_cosine) AS cosine_similarity,
             count(*) AS candidate_directions
        RETURN source.chunk_id AS source_id,
               target.chunk_id AS target_id,
               cosine_similarity,
               candidate_directions
        """
        drop_query = "CALL gds.graph.drop($graph_name, false) YIELD graphName RETURN graphName"
        projection_created = False
        relationship_count = 0
        batch_count = 0
        knn_neighbor_candidates = 0
        unique_candidate_pairs = 0
        qualifying_unique_pairs = 0
        pending: list[dict[str, Any]] = []

        try:
            with self.connection.session() as session:
                projected = session.run(projection_query, {"graph_name": graph_name}).single()
                if projected is None:
                    raise Neo4jConnectionError("GDS could not create the Chunk projection.")
                projection_created = True
                projected_count = int(projected["nodeCount"])
                if projected_count != expected_chunk_count:
                    raise Neo4jConnectionError(
                        f"GDS projected {projected_count} Chunk nodes; "
                        f"expected {expected_chunk_count}."
                    )

                parameters = {
                    "graph_name": graph_name,
                    "top_k": top_k,
                    "random_seed": random_seed,
                    "concurrency": concurrency,
                }
                for record in session.run(knn_query, parameters):
                    edge = record.data()
                    candidate_directions = int(edge["candidate_directions"])
                    if candidate_directions < 1:
                        raise GraphValidationError(
                            "GDS returned a candidate pair without any neighbor directions."
                        )
                    knn_neighbor_candidates += candidate_directions
                    unique_candidate_pairs += 1
                    if float(edge["cosine_similarity"]) <= self.settings.similarity_threshold:
                        continue
                    qualifying_unique_pairs += 1
                    pending.append(edge)
                    if len(pending) >= batch_size:
                        relationship_count += self._write_semantic_batch(pending)
                        batch_count += 1
                        LOGGER.info(
                            "Wrote semantic similarity batch=%d relationships=%d",
                            batch_count,
                            relationship_count,
                        )
                        pending = []

            if pending:
                relationship_count += self._write_semantic_batch(pending)
                batch_count += 1
        finally:
            if projection_created:
                with self.connection.session() as session:
                    session.run(drop_query, {"graph_name": graph_name}).consume()

        return {
            "relationships": relationship_count,
            "write_batches": batch_count,
            "candidate_limit_per_chunk": top_k,
            "knn_neighbor_candidates": knn_neighbor_candidates,
            "unique_candidate_pairs": unique_candidate_pairs,
            "qualifying_unique_pairs": qualifying_unique_pairs,
        }

    def graph_counts(self) -> dict[str, int]:
        """Return persisted node and relationship counts for Phase 2 labels."""
        queries = {
            "articles": "MATCH (n:Article) RETURN count(n) AS count",
            "chunks": "MATCH (n:Chunk) RETURN count(n) AS count",
            "entities": "MATCH (n:Entity) RETURN count(n) AS count",
            "has_chunk": "MATCH (:Article)-[r:HAS_CHUNK]->(:Chunk) RETURN count(r) AS count",
            "mentions": "MATCH (:Chunk)-[r:MENTIONS]->(:Entity) RETURN count(r) AS count",
            "semantic_similar": (
                "MATCH (:Chunk)-[r:SEMANTIC_SIMILAR]->(:Chunk) RETURN count(r) AS count"
            ),
        }
        counts: dict[str, int] = {}
        for key, query in queries.items():
            rows = self._run(query)
            counts[key] = int(rows[0]["count"]) if rows else 0
        return counts


__all__ = [
    "GraphValidationError",
    "Neo4jConnection",
    "Neo4jConnectionError",
    "Neo4jGraphStore",
]
