"""Read-only Neo4j queries for the query-scoped knowledge-graph view.

The visualisation deliberately loads only the Articles, Chunks, Entities, and
relationships connected to the current result set. It never writes to Neo4j and never
fabricates relationships: every edge comes from a persisted HAS_CHUNK, MENTIONS, or
SEMANTIC_SIMILAR relationship.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from sci_graphrag.graph.neo4j import Neo4jConnectionError

LOGGER = logging.getLogger(__name__)

NodeKind = Literal["article", "chunk", "entity"]
Relationship = Literal["HAS_CHUNK", "MENTIONS", "SEMANTIC_SIMILAR"]


class GraphServiceError(RuntimeError):
    """Raised when the read-only subgraph cannot be loaded or validated."""


class ReadSession(Protocol):
    def run(self, query: str, parameters: Mapping[str, Any] | None) -> Iterable[Any]: ...

    def __enter__(self) -> ReadSession: ...

    def __exit__(self, *args: Any) -> None: ...


class ReadConnection(Protocol):
    def read_session(self) -> ReadSession: ...


@dataclass(frozen=True)
class GraphNode:
    """One visualisation node with a stable, prefixed identifier."""

    node_id: str
    kind: NodeKind
    label: str
    detail: str = ""
    article_title: str | None = None


@dataclass(frozen=True)
class GraphEdge:
    """One persisted relationship between two visualisation nodes."""

    source: str
    target: str
    relationship: Relationship
    detail: str = ""


@dataclass(frozen=True)
class GraphSubgraph:
    """A bounded, query-scoped subgraph ready for visualisation."""

    nodes: tuple[GraphNode, ...] = field(default_factory=tuple)
    edges: tuple[GraphEdge, ...] = field(default_factory=tuple)
    truncated: bool = False

    @property
    def is_empty(self) -> bool:
        return not self.nodes

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def edge_count(self) -> int:
        return len(self.edges)

    def counts_by_kind(self) -> dict[str, int]:
        counts: dict[str, int] = {"article": 0, "chunk": 0, "entity": 0}
        for node in self.nodes:
            counts[node.kind] += 1
        return counts

    def counts_by_relationship(self) -> dict[str, int]:
        counts: dict[str, int] = {name: 0 for name in ("HAS_CHUNK", "MENTIONS", "SEMANTIC_SIMILAR")}
        for edge in self.edges:
            counts[edge.relationship] += 1
        return counts


_ARTICLE_CHUNK_QUERY = """
MATCH (c:Chunk)
WHERE c.chunk_id IN $chunk_ids
OPTIONAL MATCH (a:Article)-[:HAS_CHUNK]->(c)
RETURN c.chunk_id AS chunk_id,
       c.article_id AS chunk_article_id,
       substring(c.text, 0, 240) AS text_preview,
       a.article_id AS article_id,
       a.title AS title,
       a.pub_date AS pub_date
"""

_ENTITY_QUERY = """
MATCH (c:Chunk)-[:MENTIONS]->(e:Entity)
WHERE c.chunk_id IN $chunk_ids
RETURN c.chunk_id AS chunk_id, e.name AS name, e.type AS type
ORDER BY c.chunk_id, e.name
LIMIT $entity_limit
"""

_SEMANTIC_QUERY = """
MATCH (source:Chunk)-[r:SEMANTIC_SIMILAR]->(target:Chunk)
WHERE source.chunk_id IN $chunk_ids AND target.chunk_id IN $chunk_ids
RETURN source.chunk_id AS source, target.chunk_id AS target,
       r.cosine_similarity AS similarity
LIMIT $edge_limit
"""


def _row_data(row: Any) -> Mapping[str, Any]:
    data = getattr(row, "data", None)
    if callable(data):
        value = data()
        if isinstance(value, Mapping):
            return value
    if isinstance(row, Mapping):
        return row
    raise GraphServiceError("Neo4j returned a graph row that is not a mapping.")


def _text(value: Any, limit: int = 160) -> str:
    if not isinstance(value, str):
        return ""
    collapsed = " ".join(value.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


def _chunk_node_id(chunk_id: str) -> str:
    return f"chunk:{chunk_id}"


def _article_node_id(article_id: str) -> str:
    return f"article:{article_id}"


def _entity_node_id(entity_type: str, name: str) -> str:
    return f"entity:{entity_type}:{name}"


class GraphService:
    """Load the read-only subgraph for the currently retrieved Chunks."""

    def __init__(self, connection: ReadConnection) -> None:
        self.connection = connection

    def fetch_subgraph(
        self,
        chunk_ids: Sequence[str],
        *,
        max_entities: int = 40,
        max_semantic_edges: int = 100,
    ) -> GraphSubgraph:
        """Return Articles, Chunks, Entities, and relationships for the given Chunks."""
        if isinstance(max_entities, bool) or not isinstance(max_entities, int):
            raise ValueError("max_entities must be an integer.")
        if not 1 <= max_entities <= 500:
            raise ValueError("max_entities must be between 1 and 500.")
        if isinstance(max_semantic_edges, bool) or not isinstance(max_semantic_edges, int):
            raise ValueError("max_semantic_edges must be an integer.")
        if not 1 <= max_semantic_edges <= 1_000:
            raise ValueError("max_semantic_edges must be between 1 and 1,000.")

        active_ids = list(dict.fromkeys(chunk_id for chunk_id in chunk_ids if chunk_id))
        if not active_ids:
            return GraphSubgraph()
        if len(active_ids) > 50:
            raise ValueError("At most 50 Chunks can be visualised at once.")

        parameters = {
            "chunk_ids": active_ids,
            "entity_limit": max_entities,
            "edge_limit": max_semantic_edges,
        }
        try:
            with self.connection.read_session() as session:
                article_rows = [
                    _row_data(row)
                    for row in session.run(_ARTICLE_CHUNK_QUERY, {"chunk_ids": active_ids})
                ]
                entity_rows = [_row_data(row) for row in session.run(_ENTITY_QUERY, parameters)]
                semantic_rows = [_row_data(row) for row in session.run(_SEMANTIC_QUERY, parameters)]
        except Neo4jConnectionError as exc:
            raise GraphServiceError("The knowledge-graph view could not connect to Neo4j.") from exc
        except Exception as exc:
            LOGGER.exception("Knowledge-graph subgraph query failed.")
            raise GraphServiceError(
                "The knowledge-graph view could not load this query's subgraph."
            ) from exc

        nodes: dict[str, GraphNode] = {}
        edges: dict[tuple[str, str, Relationship], GraphEdge] = {}

        for row in article_rows:
            chunk_id = row.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id:
                continue
            article_id = row.get("article_id") or row.get("chunk_article_id")
            chunk_node_id = _chunk_node_id(chunk_id)
            nodes[chunk_node_id] = GraphNode(
                node_id=chunk_node_id,
                kind="chunk",
                label=_text(chunk_id, 26),
                detail=_text(row.get("text_preview"), 240),
            )
            if isinstance(article_id, str) and article_id:
                article_node_id = _article_node_id(article_id)
                title = _text(row.get("title"), 70)
                pub_date = _text(row.get("pub_date"), 24)
                nodes[article_node_id] = GraphNode(
                    node_id=article_node_id,
                    kind="article",
                    label=title or f"PMID {article_id}",
                    detail=" · ".join(part for part in (f"PMID {article_id}", pub_date) if part),
                    article_title=(
                        row["title"].strip() or None if isinstance(row.get("title"), str) else None
                    ),
                )
                edge_key = (article_node_id, chunk_node_id, "HAS_CHUNK")
                edges[edge_key] = GraphEdge(
                    source=article_node_id,
                    target=chunk_node_id,
                    relationship="HAS_CHUNK",
                    detail="Article contains Chunk",
                )

        for row in entity_rows:
            chunk_id = row.get("chunk_id")
            name = row.get("name")
            entity_type = row.get("type")
            if not isinstance(chunk_id, str) or not chunk_id:
                continue
            if not isinstance(name, str) or not name:
                continue
            if not isinstance(entity_type, str) or not entity_type:
                entity_type = "ENTITY"
            chunk_node_id = _chunk_node_id(chunk_id)
            if chunk_node_id not in nodes:
                continue
            entity_node_id = _entity_node_id(entity_type, name)
            nodes[entity_node_id] = GraphNode(
                node_id=entity_node_id,
                kind="entity",
                label=_text(name, 30),
                detail=f"Entity type: {entity_type}",
            )
            edge_key = (chunk_node_id, entity_node_id, "MENTIONS")
            edges[edge_key] = GraphEdge(
                source=chunk_node_id,
                target=entity_node_id,
                relationship="MENTIONS",
                detail=f"Chunk mentions {name}",
            )

        for row in semantic_rows:
            source = row.get("source")
            target = row.get("target")
            if not isinstance(source, str) or not isinstance(target, str):
                continue
            source_node = _chunk_node_id(source)
            target_node = _chunk_node_id(target)
            if source_node not in nodes or target_node not in nodes or source_node == target_node:
                continue
            similarity = row.get("similarity")
            detail = "Persisted semantic similarity"
            if isinstance(similarity, (int, float)) and not isinstance(similarity, bool):
                detail = f"Cosine similarity {float(similarity):.3f}"
            edge_key = (source_node, target_node, "SEMANTIC_SIMILAR")
            edges[edge_key] = GraphEdge(
                source=source_node,
                target=target_node,
                relationship="SEMANTIC_SIMILAR",
                detail=detail,
            )

        return GraphSubgraph(
            nodes=tuple(nodes.values()),
            edges=tuple(edges.values()),
            truncated=len(entity_rows) >= max_entities,
        )


__all__ = [
    "GraphEdge",
    "GraphNode",
    "GraphService",
    "GraphServiceError",
    "GraphSubgraph",
    "NodeKind",
    "ReadConnection",
    "ReadSession",
    "Relationship",
]
