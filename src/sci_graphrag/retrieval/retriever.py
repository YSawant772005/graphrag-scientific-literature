"""Query embedding, vector search, bounded graph expansion, and transparent reranking."""

from __future__ import annotations

import logging
import math
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

from numpy import ndarray

from sci_graphrag.config import Settings, get_settings
from sci_graphrag.embeddings import SentenceTransformerEncoder
from sci_graphrag.graph.neo4j import Neo4jConnection, Neo4jGraphStore

LOGGER = logging.getLogger(__name__)


class RetrievalError(RuntimeError):
    """Raised when a query cannot be embedded or retrieval results are invalid."""


class QueryEncoder(Protocol):
    def encode(self, texts: Sequence[str]) -> ndarray: ...


class RetrievalStore(Protocol):
    def vector_search(
        self,
        embedding: Sequence[float],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]: ...

    def expand_chunks_by_entities(
        self,
        seed_chunk_ids: Sequence[str],
        *,
        limit: int,
    ) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved Chunk with source, similarity, graph, and reranking metadata."""

    chunk_id: str
    article_id: str
    text: str
    similarity_score: float
    vector_index_score: float | None
    vector_rank: int | None
    graph_distance: int
    shared_entities: tuple[str, ...]
    source_seed_ids: tuple[str, ...]
    rerank_score: float
    source: Literal["vector", "graph"]


@dataclass(frozen=True)
class RetrievalResult:
    """Separate vector seeds, graph additions, and the final ranked top-k list."""

    query: str
    vector_results: tuple[RetrievedChunk, ...]
    graph_expanded_results: tuple[RetrievedChunk, ...]
    ranked_results: tuple[RetrievedChunk, ...]


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise RetrievalError("Query and Chunk embeddings have incompatible dimensions.")
    dot = math.fsum(float(a) * float(b) for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(math.fsum(float(value) ** 2 for value in left))
    right_norm = math.sqrt(math.fsum(float(value) ** 2 for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        raise RetrievalError("Query and Chunk embeddings must have non-zero norms.")
    return max(-1.0, min(1.0, dot / (left_norm * right_norm)))


def _validate_text_row(row: Mapping[str, Any]) -> tuple[str, str, str]:
    chunk_id = row.get("chunk_id")
    article_id = row.get("article_id")
    text = row.get("text")
    if not isinstance(chunk_id, str) or not chunk_id:
        raise RetrievalError("Neo4j returned a Chunk without a valid chunk_id.")
    if not isinstance(article_id, str) or not article_id:
        raise RetrievalError(f"Neo4j returned Chunk {chunk_id!r} without a valid article_id.")
    if not isinstance(text, str):
        raise RetrievalError(f"Neo4j returned Chunk {chunk_id!r} without text.")
    return chunk_id, article_id, text


def _embedding_from_row(row: Mapping[str, Any], chunk_id: str, dimension: int) -> list[float]:
    embedding = row.get("embedding")
    if not isinstance(embedding, Sequence) or isinstance(embedding, (str, bytes)):
        raise RetrievalError(f"Neo4j returned Chunk {chunk_id!r} without an embedding.")
    if len(embedding) != dimension:
        raise RetrievalError(
            f"Chunk {chunk_id!r} has {len(embedding)} embedding values; expected {dimension}."
        )
    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        for value in embedding
    ):
        raise RetrievalError(f"Chunk {chunk_id!r} has a non-finite or non-numeric embedding.")
    return [float(value) for value in embedding]


def _rerank_score(
    cosine_similarity: float,
    graph_distance: int,
    shared_entity_count: int,
) -> float:
    """Combine normalized cosine, graph proximity, and diminishing entity support."""
    vector_relevance = (cosine_similarity + 1.0) / 2.0
    graph_proximity = 1.0 / (1.0 + graph_distance)
    entity_support = shared_entity_count / (shared_entity_count + 1.0)
    return (vector_relevance + graph_proximity + entity_support) / 3.0


class GraphRAGRetriever:
    """Reusable retrieval service with injected encoder and graph store."""

    def __init__(
        self,
        settings: Settings,
        encoder: QueryEncoder,
        store: RetrievalStore,
    ) -> None:
        self.settings = settings
        self.encoder = encoder
        self.store = store

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        expand_graph: bool = True,
    ) -> RetrievalResult:
        """Return vector seeds, two-hop entity additions, and their reranked top-k."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")
        if not isinstance(expand_graph, bool):
            raise ValueError("expand_graph must be a boolean.")

        normalized_query = query.strip()
        try:
            matrix = self.encoder.encode([normalized_query])
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            LOGGER.error("Query embedding failed (%s).", type(exc).__name__)
            raise RetrievalError("Could not encode the retrieval query.") from exc

        expected_dimension = self.settings.embedding.dimension
        if getattr(matrix, "shape", None) != (1, expected_dimension):
            raise RetrievalError(
                f"Query encoder returned shape {getattr(matrix, 'shape', None)}; "
                f"expected (1, {expected_dimension})."
            )
        query_vector = [float(value) for value in matrix[0].tolist()]
        if not all(math.isfinite(value) for value in query_vector):
            raise RetrievalError("Query embedding contains non-finite values.")

        vector_rows = self.store.vector_search(query_vector, top_k=top_k)
        vector_by_id: dict[str, RetrievedChunk] = {}
        vector_order: list[str] = []
        for rank, row in enumerate(vector_rows, start=1):
            chunk_id, article_id, text = _validate_text_row(row)
            if chunk_id in vector_by_id:
                continue
            embedding = _embedding_from_row(row, chunk_id, expected_dimension)
            index_score = row.get("score")
            if (
                not isinstance(index_score, (int, float))
                or isinstance(index_score, bool)
                or not math.isfinite(float(index_score))
                or not 0.0 <= float(index_score) <= 1.0
            ):
                raise RetrievalError(f"Chunk {chunk_id!r} has an invalid vector index score.")
            similarity = _cosine_similarity(query_vector, embedding)
            vector_order.append(chunk_id)
            vector_by_id[chunk_id] = RetrievedChunk(
                chunk_id=chunk_id,
                article_id=article_id,
                text=text,
                similarity_score=similarity,
                vector_index_score=float(index_score),
                vector_rank=rank,
                graph_distance=0,
                shared_entities=(),
                source_seed_ids=(chunk_id,),
                rerank_score=_rerank_score(similarity, 0, 0),
                source="vector",
            )

        vector_results = tuple(vector_by_id[chunk_id] for chunk_id in vector_order)
        graph_rows: list[dict[str, Any]] = []
        if expand_graph and vector_results and self.settings.graph.max_traversal_depth >= 2:
            graph_rows = self.store.expand_chunks_by_entities(
                vector_order,
                limit=self.settings.graph.max_expanded_chunks,
            )

        expanded_by_id: dict[str, RetrievedChunk] = {}
        for row in graph_rows:
            chunk_id, article_id, text = _validate_text_row(row)
            if chunk_id in vector_by_id:
                continue
            embedding = _embedding_from_row(row, chunk_id, expected_dimension)
            shared_entities_raw = row.get("shared_entities", ())
            seed_ids_raw = row.get("source_seed_ids", ())
            if not isinstance(shared_entities_raw, Sequence) or isinstance(
                shared_entities_raw, (str, bytes)
            ):
                raise RetrievalError(f"Chunk {chunk_id!r} has invalid shared Entity data.")
            if not isinstance(seed_ids_raw, Sequence) or isinstance(seed_ids_raw, (str, bytes)):
                raise RetrievalError(f"Chunk {chunk_id!r} has invalid source Chunk data.")
            shared_entities = tuple(
                sorted({name for name in shared_entities_raw if isinstance(name, str) and name})
            )
            source_seed_ids = tuple(
                sorted(
                    {seed_id for seed_id in seed_ids_raw if isinstance(seed_id, str) and seed_id}
                )
            )
            if not shared_entities or not source_seed_ids:
                raise RetrievalError(
                    f"Graph-expanded Chunk {chunk_id!r} lacks shared-Entity provenance."
                )
            distance = row.get("graph_distance", 2)
            if (
                isinstance(distance, bool)
                or not isinstance(distance, int)
                or distance <= 0
                or distance > self.settings.graph.max_traversal_depth
            ):
                raise RetrievalError(f"Chunk {chunk_id!r} exceeds the graph traversal depth.")
            similarity = _cosine_similarity(query_vector, embedding)
            candidate = RetrievedChunk(
                chunk_id=chunk_id,
                article_id=article_id,
                text=text,
                similarity_score=similarity,
                vector_index_score=None,
                vector_rank=None,
                graph_distance=distance,
                shared_entities=shared_entities,
                source_seed_ids=source_seed_ids,
                rerank_score=_rerank_score(similarity, distance, len(shared_entities)),
                source="graph",
            )
            previous = expanded_by_id.get(chunk_id)
            if previous is None:
                expanded_by_id[chunk_id] = candidate
            else:
                merged_entities = tuple(
                    sorted(set(previous.shared_entities) | set(shared_entities))
                )
                merged_seed_ids = tuple(
                    sorted(set(previous.source_seed_ids) | set(source_seed_ids))
                )
                expanded_by_id[chunk_id] = replace(
                    candidate,
                    shared_entities=merged_entities,
                    source_seed_ids=merged_seed_ids,
                    rerank_score=_rerank_score(
                        similarity,
                        min(previous.graph_distance, distance),
                        len(merged_entities),
                    ),
                )

        graph_expanded_results = tuple(
            sorted(
                expanded_by_id.values(),
                key=lambda item: (-item.rerank_score, -item.similarity_score, item.chunk_id),
            )
        )
        combined = sorted(
            (*vector_results, *graph_expanded_results),
            key=lambda item: (-item.rerank_score, -item.similarity_score, item.chunk_id),
        )
        return RetrievalResult(
            query=normalized_query,
            vector_results=vector_results,
            graph_expanded_results=graph_expanded_results,
            ranked_results=tuple(combined[:top_k]),
        )


@contextmanager
def configured_retriever(settings: Settings | None = None) -> Generator[GraphRAGRetriever]:
    """Open and close the configured Neo4j connection around a retriever."""
    active_settings = settings or get_settings()
    connection = Neo4jConnection(active_settings.graph)
    connection.connect()
    try:
        yield GraphRAGRetriever(
            active_settings,
            SentenceTransformerEncoder(active_settings),
            Neo4jGraphStore(connection, active_settings.graph),
        )
    finally:
        connection.close()


def retrieve(
    query: str,
    top_k: int = 5,
    expand_graph: bool = True,
) -> RetrievalResult:
    """Convenience entry point for one query using configured model and Neo4j."""
    with configured_retriever() as retriever:
        return retriever.retrieve(query, top_k=top_k, expand_graph=expand_graph)
