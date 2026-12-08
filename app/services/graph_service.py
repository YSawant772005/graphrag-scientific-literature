"""Read-only Neo4j queries for the bounded knowledge-graph views.

Two graph products are supported:

* a question-focused subgraph built from the Chunks returned by retrieval, and
* a general explorer that searches a small number of Articles, Chunks, or Entities
  and expands one selected node's persisted immediate neighbourhood on demand.

Both products are strictly bounded and read-only. They never export the full graph,
never write to Neo4j, and never fabricate relationships: every edge comes from a
persisted ``HAS_CHUNK``, ``MENTIONS``, or ``SEMANTIC_SIMILAR`` relationship.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

from sci_graphrag.graph.neo4j import Neo4jConnectionError

LOGGER = logging.getLogger(__name__)

NodeKind = Literal["article", "chunk", "entity"]
Relationship = Literal["HAS_CHUNK", "MENTIONS", "SEMANTIC_SIMILAR"]

NODE_KINDS: tuple[NodeKind, ...] = ("article", "chunk", "entity")
RELATIONSHIPS: tuple[Relationship, ...] = ("HAS_CHUNK", "MENTIONS", "SEMANTIC_SIMILAR")

MAX_CHUNKS_PER_QUERY = 50
MAX_ENTITIES = 80
MAX_SEMANTIC_EDGES = 120
MAX_SEARCH_RESULTS = 25
MAX_EXPANSION_NEIGHBORS = 40
MAX_NODES = 180
MAX_EDGES = 420
MAX_SEARCH_QUERY_LENGTH = 160
MAX_CHUNK_TEXT_CHARS = 1_200

_KIND_PRIORITY: dict[str, int] = {"article": 0, "chunk": 1, "entity": 2}
_RELATIONSHIP_PRIORITY: dict[str, int] = {
    "HAS_CHUNK": 0,
    "MENTIONS": 1,
    "SEMANTIC_SIMILAR": 2,
}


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
    """One visualisation node with a stable, prefixed identifier.

    Raw identifiers are carried separately from ``node_id`` because persisted Chunk
    IDs and Entity names can themselves contain colons (for example
    ``1571683:semantic:0000``). Neighbourhood expansion therefore never parses a
    display identifier.
    """

    node_id: str
    kind: NodeKind
    label: str
    detail: str = ""
    article_title: str | None = None
    article_id: str | None = None
    chunk_id: str | None = None
    chunk_text: str | None = None
    entity_name: str | None = None
    entity_type: str | None = None
    pub_date: str | None = None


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
        counts: dict[str, int] = {name: 0 for name in RELATIONSHIPS}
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
       c.text AS chunk_text,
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

_ARTICLE_SEARCH_QUERY = """
MATCH (a:Article)
WHERE toLower(a.title) CONTAINS toLower($query)
RETURN a.article_id AS article_id, a.title AS title, a.pub_date AS pub_date
ORDER BY a.title, a.article_id
LIMIT $result_limit
"""

_ENTITY_SEARCH_QUERY = """
MATCH (e:Entity)
WHERE toLower(e.name) CONTAINS toLower($query)
RETURN e.name AS name, e.type AS type
ORDER BY e.name, e.type
LIMIT $result_limit
"""

_CHUNK_SEARCH_QUERY = """
MATCH (c:Chunk)
WHERE c.chunk_id STARTS WITH $query
OPTIONAL MATCH (a:Article)-[:HAS_CHUNK]->(c)
RETURN c.chunk_id AS chunk_id,
       c.article_id AS chunk_article_id,
       substring(c.text, 0, 240) AS text_preview,
       a.article_id AS article_id,
       a.title AS title,
       a.pub_date AS pub_date
ORDER BY c.chunk_id
LIMIT $result_limit
"""

_ARTICLE_CHUNKS_QUERY = """
MATCH (a:Article {article_id: $article_id})-[:HAS_CHUNK]->(c:Chunk)
RETURN c.chunk_id AS chunk_id,
       c.article_id AS chunk_article_id,
       substring(c.text, 0, 240) AS text_preview,
       c.text AS chunk_text,
       a.article_id AS article_id,
       a.title AS title,
       a.pub_date AS pub_date
ORDER BY c.chunk_id
LIMIT $neighbor_limit
"""

_CHUNK_ANCHOR_QUERY = """
MATCH (c:Chunk {chunk_id: $chunk_id})
OPTIONAL MATCH (a:Article)-[:HAS_CHUNK]->(c)
RETURN c.chunk_id AS chunk_id,
       c.article_id AS chunk_article_id,
       substring(c.text, 0, 240) AS text_preview,
       c.text AS chunk_text,
       a.article_id AS article_id,
       a.title AS title,
       a.pub_date AS pub_date
"""

_CHUNK_ENTITIES_QUERY = """
MATCH (c:Chunk {chunk_id: $chunk_id})-[:MENTIONS]->(e:Entity)
RETURN e.name AS name, e.type AS type
ORDER BY e.name
LIMIT $neighbor_limit
"""

_CHUNK_SEMANTIC_NEIGHBORS_QUERY = """
MATCH (c:Chunk {chunk_id: $chunk_id})-[r:SEMANTIC_SIMILAR]-(o:Chunk)
OPTIONAL MATCH (oa:Article)-[:HAS_CHUNK]->(o)
RETURN o.chunk_id AS chunk_id,
       o.article_id AS chunk_article_id,
       substring(o.text, 0, 240) AS text_preview,
       oa.article_id AS article_id,
       oa.title AS title,
       oa.pub_date AS pub_date,
       startNode(r).chunk_id AS source,
       endNode(r).chunk_id AS target,
       r.cosine_similarity AS similarity
ORDER BY o.chunk_id
LIMIT $neighbor_limit
"""

_ENTITY_CHUNKS_QUERY = """
MATCH (c:Chunk)-[:MENTIONS]->(e:Entity {name: $entity_name, type: $entity_type})
OPTIONAL MATCH (a:Article)-[:HAS_CHUNK]->(c)
RETURN c.chunk_id AS chunk_id,
       c.article_id AS chunk_article_id,
       substring(c.text, 0, 240) AS text_preview,
       a.article_id AS article_id,
       a.title AS title,
       a.pub_date AS pub_date
ORDER BY c.chunk_id
LIMIT $neighbor_limit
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


def _pmid(article_id: str) -> str:
    cleaned = article_id.strip()
    if cleaned.casefold().startswith("pmid:"):
        cleaned = cleaned[5:].strip()
    return f"PMID {cleaned}" if cleaned else "Article"


def _chunk_node_id(chunk_id: str) -> str:
    return f"chunk:{chunk_id}"


def _article_node_id(article_id: str) -> str:
    return f"article:{article_id}"


def _entity_node_id(entity_type: str, name: str) -> str:
    return f"entity:{entity_type}:{name}"


def _article_node(article_id: str, title: Any = None, pub_date: Any = None) -> GraphNode:
    full_title = title.strip() if isinstance(title, str) and title.strip() else None
    date_text = _text(pub_date, 24)
    return GraphNode(
        node_id=_article_node_id(article_id),
        kind="article",
        label=_text(full_title, 38) if full_title else _pmid(article_id),
        detail=" · ".join(part for part in (_pmid(article_id), date_text) if part),
        article_title=full_title,
        article_id=article_id,
        pub_date=date_text or None,
    )


def _chunk_node(
    chunk_id: str, article_id: Any = None, text: Any = None, preview: Any = None
) -> GraphNode:
    passage = _text(text, MAX_CHUNK_TEXT_CHARS) or _text(preview, 240)
    article_id_text = article_id if isinstance(article_id, str) and article_id else None
    snippet = _text(passage, 42)
    return GraphNode(
        node_id=_chunk_node_id(chunk_id),
        kind="chunk",
        label=snippet or "Passage",
        detail=(f"Chunk {chunk_id}" + (f" · {_text(passage, 120)}" if passage else "")),
        article_id=article_id_text,
        chunk_id=chunk_id,
        chunk_text=passage or None,
    )


def _entity_node(name: str, entity_type: str) -> GraphNode:
    return GraphNode(
        node_id=_entity_node_id(entity_type, name),
        kind="entity",
        label=_text(name, 32),
        detail=f"Entity · {entity_type}",
        entity_name=name,
        entity_type=entity_type,
    )


def _merge_node(existing: GraphNode, incoming: GraphNode) -> GraphNode:
    """Keep the richest available metadata for a repeated node identifier."""
    return replace(
        existing,
        label=existing.label or incoming.label,
        detail=existing.detail or incoming.detail,
        article_title=existing.article_title or incoming.article_title,
        article_id=existing.article_id or incoming.article_id,
        chunk_id=existing.chunk_id or incoming.chunk_id,
        chunk_text=existing.chunk_text or incoming.chunk_text,
        entity_name=existing.entity_name or incoming.entity_name,
        entity_type=existing.entity_type or incoming.entity_type,
        pub_date=existing.pub_date or incoming.pub_date,
    )


def _edge_key(edge: GraphEdge) -> tuple[str, str, str]:
    return (edge.source, edge.target, edge.relationship)


def _limit_subgraph(
    subgraph: GraphSubgraph,
    *,
    max_nodes: int = MAX_NODES,
    max_edges: int = MAX_EDGES,
) -> GraphSubgraph:
    """Enforce strict node/edge limits without inventing or hiding structure silently."""
    if subgraph.node_count <= max_nodes and subgraph.edge_count <= max_edges:
        return subgraph

    degree: dict[str, int] = {node.node_id: 0 for node in subgraph.nodes}
    for edge in subgraph.edges:
        if edge.source in degree:
            degree[edge.source] += 1
        if edge.target in degree:
            degree[edge.target] += 1

    ordered_nodes = sorted(
        subgraph.nodes,
        key=lambda node: (
            _KIND_PRIORITY[node.kind],
            -degree.get(node.node_id, 0),
            node.node_id,
        ),
    )
    kept = ordered_nodes[:max_nodes]
    kept_ids = {node.node_id for node in kept}

    edges = [edge for edge in subgraph.edges if edge.source in kept_ids and edge.target in kept_ids]
    edges.sort(
        key=lambda edge: (
            _RELATIONSHIP_PRIORITY[edge.relationship],
            edge.source,
            edge.target,
        )
    )
    trimmed = len(kept) < subgraph.node_count or len(edges) > max_edges
    return GraphSubgraph(
        nodes=tuple(kept),
        edges=tuple(edges[:max_edges]),
        truncated=subgraph.truncated or trimmed,
    )


def merge_subgraphs(
    *subgraphs: GraphSubgraph | None,
    max_nodes: int = MAX_NODES,
    max_edges: int = MAX_EDGES,
) -> GraphSubgraph:
    """Union bounded subgraphs, deduplicating nodes, edges, and metadata."""
    nodes: dict[str, GraphNode] = {}
    edges: dict[tuple[str, str, str], GraphEdge] = {}
    truncated = False
    contributions: list[GraphSubgraph] = []
    for subgraph in subgraphs:
        if subgraph is None:
            continue
        contributions.append(subgraph)
        truncated = truncated or subgraph.truncated
        for node in subgraph.nodes:
            existing = nodes.get(node.node_id)
            nodes[node.node_id] = node if existing is None else _merge_node(existing, node)
    # Add edges only after every node is known, so an edge is never dropped because
    # one of its endpoints arrived in a later subgraph.
    for subgraph in contributions:
        for edge in subgraph.edges:
            if edge.source not in nodes or edge.target not in nodes:
                continue
            edges.setdefault(_edge_key(edge), edge)
    merged = GraphSubgraph(
        nodes=tuple(nodes.values()),
        edges=tuple(edges.values()),
        truncated=truncated,
    )
    return _limit_subgraph(merged, max_nodes=max_nodes, max_edges=max_edges)


def filter_subgraph(
    subgraph: GraphSubgraph,
    *,
    kinds: Collection[str] | None = None,
    relationships: Collection[str] | None = None,
) -> GraphSubgraph:
    """Apply display filters while retaining selected-kind nodes.

    Nodes whose kind is selected remain visible even when no relationship survives the
    filter. The UI explains those isolated nodes instead of hiding them.
    """
    active_kinds = set(NODE_KINDS if kinds is None else kinds)
    active_relationships = set(RELATIONSHIPS if relationships is None else relationships)
    unknown_kinds = active_kinds.difference(NODE_KINDS)
    unknown_relationships = active_relationships.difference(RELATIONSHIPS)
    if unknown_kinds:
        raise ValueError(f"Unknown node kind(s): {', '.join(sorted(unknown_kinds))}.")
    if unknown_relationships:
        raise ValueError(
            f"Unknown relationship type(s): {', '.join(sorted(unknown_relationships))}."
        )

    nodes = tuple(node for node in subgraph.nodes if node.kind in active_kinds)
    kept_ids = {node.node_id for node in nodes}
    edges = tuple(
        edge
        for edge in subgraph.edges
        if edge.relationship in active_relationships
        and edge.source in kept_ids
        and edge.target in kept_ids
    )
    return GraphSubgraph(nodes=nodes, edges=edges, truncated=subgraph.truncated)


def isolated_node_ids(subgraph: GraphSubgraph) -> tuple[str, ...]:
    """Return nodes with no surviving edge in this bounded view."""
    connected: set[str] = set()
    for edge in subgraph.edges:
        connected.add(edge.source)
        connected.add(edge.target)
    return tuple(node.node_id for node in subgraph.nodes if node.node_id not in connected)


class GraphService:
    """Load read-only graph views for retrieval evidence and node exploration."""

    def __init__(self, connection: ReadConnection) -> None:
        self.connection = connection

    # ------------------------------------------------------------------ helpers
    def _execute(
        self,
        session: ReadSession,
        query: str,
        parameters: Mapping[str, Any],
    ) -> list[Mapping[str, Any]]:
        try:
            return [_row_data(row) for row in session.run(query, parameters)]
        except Neo4jConnectionError:
            raise
        except Exception as exc:  # pragma: no cover - driver-specific failures
            LOGGER.exception("Knowledge-graph query failed.")
            raise GraphServiceError(
                "The knowledge-graph view could not load this query's subgraph."
            ) from exc

    def _build_from_rows(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        nodes: dict[str, GraphNode],
        edges: dict[tuple[str, str, str], GraphEdge],
        include_chunks: bool = True,
    ) -> None:
        for row in rows:
            chunk_id = row.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id:
                continue
            matched_article_id = row.get("article_id")
            chunk_article_id = row.get("chunk_article_id")
            if include_chunks:
                chunk_node = _chunk_node(
                    chunk_id,
                    article_id=chunk_article_id or matched_article_id,
                    text=row.get("chunk_text"),
                    preview=row.get("text_preview"),
                )
                nodes[chunk_node.node_id] = chunk_node
            # Only a matched Article row may create an Article node and HAS_CHUNK edge.
            # The Chunk's article_id property alone does not prove the relationship exists.
            if isinstance(matched_article_id, str) and matched_article_id:
                article_node = _article_node(
                    matched_article_id,
                    title=row.get("title"),
                    pub_date=row.get("pub_date"),
                )
                nodes[article_node.node_id] = _merge_node(
                    nodes.get(article_node.node_id, article_node), article_node
                )
                edge = GraphEdge(
                    source=article_node.node_id,
                    target=_chunk_node_id(chunk_id),
                    relationship="HAS_CHUNK",
                    detail="Article contains Chunk",
                )
                edges.setdefault(_edge_key(edge), edge)

    # ------------------------------------------------------- question subgraph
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
        if len(active_ids) > MAX_CHUNKS_PER_QUERY:
            raise ValueError(f"At most {MAX_CHUNKS_PER_QUERY} Chunks can be visualised at once.")

        parameters = {
            "chunk_ids": active_ids,
            "entity_limit": max_entities,
            "edge_limit": max_semantic_edges,
        }
        nodes: dict[str, GraphNode] = {}
        edges: dict[tuple[str, str, str], GraphEdge] = {}
        try:
            with self.connection.read_session() as session:
                article_rows = self._execute(
                    session, _ARTICLE_CHUNK_QUERY, {"chunk_ids": active_ids}
                )
                entity_rows = self._execute(session, _ENTITY_QUERY, parameters)
                semantic_rows = self._execute(session, _SEMANTIC_QUERY, parameters)
        except Neo4jConnectionError as exc:
            raise GraphServiceError("The knowledge-graph view could not connect to Neo4j.") from exc
        except GraphServiceError:
            raise
        except Exception as exc:  # pragma: no cover - driver-specific failures
            LOGGER.exception("Knowledge-graph subgraph query failed.")
            raise GraphServiceError(
                "The knowledge-graph view could not load this query's subgraph."
            ) from exc

        self._build_from_rows(article_rows, nodes=nodes, edges=edges)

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
            entity_node = _entity_node(name, entity_type)
            nodes[entity_node.node_id] = _merge_node(
                nodes.get(entity_node.node_id, entity_node), entity_node
            )
            edge = GraphEdge(
                source=chunk_node_id,
                target=entity_node.node_id,
                relationship="MENTIONS",
                detail=f"Chunk mentions {name}",
            )
            edges.setdefault(_edge_key(edge), edge)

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
            edge = GraphEdge(
                source=source_node,
                target=target_node,
                relationship="SEMANTIC_SIMILAR",
                detail=detail,
            )
            edges.setdefault(_edge_key(edge), edge)

        subgraph = GraphSubgraph(
            nodes=tuple(nodes.values()),
            edges=tuple(edges.values()),
            truncated=(
                len(entity_rows) >= max_entities or len(semantic_rows) >= max_semantic_edges
            ),
        )
        return _limit_subgraph(subgraph)

    # --------------------------------------------------------------- exploration
    def search_nodes(
        self,
        query: str,
        *,
        kinds: Collection[NodeKind] | None = None,
        limit: int = MAX_SEARCH_RESULTS,
    ) -> tuple[GraphNode, ...]:
        """Search Article titles, Entity names, and Chunk-ID prefixes (read-only)."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Enter a non-empty graph search term.")
        normalized = query.strip()
        if len(normalized) > MAX_SEARCH_QUERY_LENGTH:
            raise ValueError(
                f"The graph search term must be {MAX_SEARCH_QUERY_LENGTH} characters or fewer."
            )
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer.")
        if not 1 <= limit <= MAX_SEARCH_RESULTS:
            raise ValueError(f"limit must be between 1 and {MAX_SEARCH_RESULTS}.")
        active_kinds = set(NODE_KINDS if kinds is None else kinds)
        unknown = active_kinds.difference(NODE_KINDS)
        if unknown:
            raise ValueError(f"Unknown node kind(s): {', '.join(sorted(unknown))}.")

        parameters = {"query": normalized, "result_limit": limit}
        results: list[GraphNode] = []
        try:
            with self.connection.read_session() as session:
                if "article" in active_kinds:
                    for row in self._execute(session, _ARTICLE_SEARCH_QUERY, parameters):
                        article_id = row.get("article_id")
                        if isinstance(article_id, str) and article_id:
                            results.append(
                                _article_node(
                                    article_id,
                                    title=row.get("title"),
                                    pub_date=row.get("pub_date"),
                                )
                            )
                if "chunk" in active_kinds:
                    for row in self._execute(session, _CHUNK_SEARCH_QUERY, parameters):
                        chunk_id = row.get("chunk_id")
                        if isinstance(chunk_id, str) and chunk_id:
                            results.append(
                                _chunk_node(
                                    chunk_id,
                                    article_id=row.get("chunk_article_id") or row.get("article_id"),
                                    preview=row.get("text_preview"),
                                )
                            )
                if "entity" in active_kinds:
                    for row in self._execute(session, _ENTITY_SEARCH_QUERY, parameters):
                        name = row.get("name")
                        entity_type = row.get("type")
                        if not isinstance(name, str) or not name:
                            continue
                        if not isinstance(entity_type, str) or not entity_type:
                            entity_type = "ENTITY"
                        results.append(_entity_node(name, entity_type))
        except Neo4jConnectionError as exc:
            raise GraphServiceError("The graph search could not connect to Neo4j.") from exc
        except GraphServiceError:
            raise
        except Exception as exc:  # pragma: no cover - driver-specific failures
            LOGGER.exception("Knowledge-graph search failed.")
            raise GraphServiceError("The graph search could not be completed.") from exc

        deduped: dict[str, GraphNode] = {}
        for node in results:
            deduped.setdefault(node.node_id, node)
        return tuple(list(deduped.values())[:limit])

    def expand_node(
        self,
        node: GraphNode,
        *,
        max_neighbors: int = MAX_EXPANSION_NEIGHBORS,
    ) -> GraphSubgraph:
        """Load one selected node's persisted immediate neighbourhood."""
        if not isinstance(node, GraphNode):
            raise ValueError("A graph node is required for expansion.")
        if isinstance(max_neighbors, bool) or not isinstance(max_neighbors, int):
            raise ValueError("max_neighbors must be an integer.")
        if not 1 <= max_neighbors <= MAX_EXPANSION_NEIGHBORS:
            raise ValueError(f"max_neighbors must be between 1 and {MAX_EXPANSION_NEIGHBORS}.")

        nodes: dict[str, GraphNode] = {node.node_id: node}
        edges: dict[tuple[str, str, str], GraphEdge] = {}
        truncated = False
        try:
            with self.connection.read_session() as session:
                if node.kind == "article":
                    truncated = self._expand_article(session, node, max_neighbors, nodes, edges)
                elif node.kind == "chunk":
                    truncated = self._expand_chunk(session, node, max_neighbors, nodes, edges)
                elif node.kind == "entity":
                    truncated = self._expand_entity(session, node, max_neighbors, nodes, edges)
                else:  # pragma: no cover - guarded by the literal type
                    raise ValueError(f"Unsupported node kind: {node.kind!r}.")
        except Neo4jConnectionError as exc:
            raise GraphServiceError("The graph neighbourhood could not connect to Neo4j.") from exc
        except GraphServiceError:
            raise
        except ValueError:
            raise
        except Exception as exc:  # pragma: no cover - driver-specific failures
            LOGGER.exception("Knowledge-graph neighbourhood query failed.")
            raise GraphServiceError(
                "The graph neighbourhood could not be loaded for this node."
            ) from exc

        return _limit_subgraph(
            GraphSubgraph(
                nodes=tuple(nodes.values()),
                edges=tuple(edges.values()),
                truncated=truncated,
            )
        )

    def _expand_article(
        self,
        session: ReadSession,
        node: GraphNode,
        limit: int,
        nodes: dict[str, GraphNode],
        edges: dict[tuple[str, str, str], GraphEdge],
    ) -> bool:
        if not node.article_id:
            raise ValueError("The selected Article node has no Article identifier.")
        rows = self._execute(
            session, _ARTICLE_CHUNKS_QUERY, {"article_id": node.article_id, "neighbor_limit": limit}
        )
        self._build_from_rows(rows, nodes=nodes, edges=edges)
        if rows:
            entity_rows = self._execute(
                session,
                _ENTITY_QUERY,
                {
                    "chunk_ids": [
                        row["chunk_id"] for row in rows if isinstance(row.get("chunk_id"), str)
                    ],
                    "entity_limit": limit,
                },
            )
            semantic_rows = self._execute(
                session,
                _SEMANTIC_QUERY,
                {
                    "chunk_ids": [
                        row["chunk_id"] for row in rows if isinstance(row.get("chunk_id"), str)
                    ],
                    "edge_limit": limit,
                },
            )
            self._add_entity_relationships(entity_rows, nodes, edges)
            self._add_semantic_relationships(semantic_rows, nodes, edges)
        return len(rows) >= limit

    def _expand_chunk(
        self,
        session: ReadSession,
        node: GraphNode,
        limit: int,
        nodes: dict[str, GraphNode],
        edges: dict[tuple[str, str, str], GraphEdge],
    ) -> bool:
        if not node.chunk_id:
            raise ValueError("The selected Chunk node has no Chunk identifier.")
        anchor_rows = self._execute(session, _CHUNK_ANCHOR_QUERY, {"chunk_id": node.chunk_id})
        self._build_from_rows(anchor_rows, nodes=nodes, edges=edges)
        # The selected node may have been supplied from a search result without text.
        anchor = nodes.get(node.node_id)
        if anchor is not None and node.chunk_text and not anchor.chunk_text:
            nodes[node.node_id] = replace(anchor, chunk_text=node.chunk_text)

        entity_rows = self._execute(
            session, _CHUNK_ENTITIES_QUERY, {"chunk_id": node.chunk_id, "neighbor_limit": limit}
        )
        chunk_node_id = _chunk_node_id(node.chunk_id)
        for row in entity_rows:
            name = row.get("name")
            entity_type = row.get("type")
            if not isinstance(name, str) or not name:
                continue
            if not isinstance(entity_type, str) or not entity_type:
                entity_type = "ENTITY"
            if chunk_node_id not in nodes:
                continue
            entity_node = _entity_node(name, entity_type)
            nodes[entity_node.node_id] = _merge_node(
                nodes.get(entity_node.node_id, entity_node), entity_node
            )
            edge = GraphEdge(
                source=chunk_node_id,
                target=entity_node.node_id,
                relationship="MENTIONS",
                detail=f"Chunk mentions {name}",
            )
            edges.setdefault(_edge_key(edge), edge)

        semantic_rows = self._execute(
            session,
            _CHUNK_SEMANTIC_NEIGHBORS_QUERY,
            {"chunk_id": node.chunk_id, "neighbor_limit": limit},
        )
        for row in semantic_rows:
            other_id = row.get("chunk_id")
            if not isinstance(other_id, str) or not other_id:
                continue
            other_node = _chunk_node(
                other_id,
                article_id=row.get("chunk_article_id") or row.get("article_id"),
                preview=row.get("text_preview"),
            )
            nodes[other_node.node_id] = _merge_node(
                nodes.get(other_node.node_id, other_node), other_node
            )
            article_id = row.get("article_id")
            if isinstance(article_id, str) and article_id:
                article_node = _article_node(
                    article_id, title=row.get("title"), pub_date=row.get("pub_date")
                )
                nodes[article_node.node_id] = _merge_node(
                    nodes.get(article_node.node_id, article_node), article_node
                )
                edge = GraphEdge(
                    article_node.node_id,
                    other_node.node_id,
                    "HAS_CHUNK",
                    "Article contains Chunk",
                )
                edges.setdefault(_edge_key(edge), edge)
            source = row.get("source")
            target = row.get("target")
            if isinstance(source, str) and isinstance(target, str):
                source_node = _chunk_node_id(source)
                target_node = _chunk_node_id(target)
                if source_node in nodes and target_node in nodes:
                    similarity = row.get("similarity")
                    detail = "Persisted semantic similarity"
                    if isinstance(similarity, (int, float)) and not isinstance(similarity, bool):
                        detail = f"Cosine similarity {float(similarity):.3f}"
                    edge = GraphEdge(source_node, target_node, "SEMANTIC_SIMILAR", detail)
                    edges.setdefault(_edge_key(edge), edge)
        return len(semantic_rows) >= limit

    def _expand_entity(
        self,
        session: ReadSession,
        node: GraphNode,
        limit: int,
        nodes: dict[str, GraphNode],
        edges: dict[tuple[str, str, str], GraphEdge],
    ) -> bool:
        if not node.entity_name or not node.entity_type:
            raise ValueError("The selected Entity node has no name/type identifier.")
        rows = self._execute(
            session,
            _ENTITY_CHUNKS_QUERY,
            {
                "entity_name": node.entity_name,
                "entity_type": node.entity_type,
                "neighbor_limit": limit,
            },
        )
        self._build_from_rows(rows, nodes=nodes, edges=edges)
        for row in rows:
            chunk_id = row.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id:
                continue
            chunk_node_id = _chunk_node_id(chunk_id)
            if chunk_node_id not in nodes:
                continue
            edge = GraphEdge(
                source=chunk_node_id,
                target=node.node_id,
                relationship="MENTIONS",
                detail=f"Chunk mentions {node.entity_name}",
            )
            edges.setdefault(_edge_key(edge), edge)
        return len(rows) >= limit

    def _add_entity_relationships(
        self,
        rows: Iterable[Mapping[str, Any]],
        nodes: dict[str, GraphNode],
        edges: dict[tuple[str, str, str], GraphEdge],
    ) -> None:
        for row in rows:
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
            entity_node = _entity_node(name, entity_type)
            nodes[entity_node.node_id] = _merge_node(
                nodes.get(entity_node.node_id, entity_node), entity_node
            )
            edge = GraphEdge(
                source=chunk_node_id,
                target=entity_node.node_id,
                relationship="MENTIONS",
                detail=f"Chunk mentions {name}",
            )
            edges.setdefault(_edge_key(edge), edge)

    def _add_semantic_relationships(
        self,
        rows: Iterable[Mapping[str, Any]],
        nodes: dict[str, GraphNode],
        edges: dict[tuple[str, str, str], GraphEdge],
    ) -> None:
        for row in rows:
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
            edge = GraphEdge(
                source=source_node,
                target=target_node,
                relationship="SEMANTIC_SIMILAR",
                detail=detail,
            )
            edges.setdefault(_edge_key(edge), edge)


__all__ = [
    "GraphEdge",
    "GraphNode",
    "GraphService",
    "GraphServiceError",
    "GraphSubgraph",
    "MAX_CHUNKS_PER_QUERY",
    "MAX_EDGES",
    "MAX_EXPANSION_NEIGHBORS",
    "MAX_NODES",
    "MAX_SEARCH_RESULTS",
    "NODE_KINDS",
    "NodeKind",
    "RELATIONSHIPS",
    "ReadConnection",
    "ReadSession",
    "Relationship",
    "filter_subgraph",
    "isolated_node_ids",
    "merge_subgraphs",
]
