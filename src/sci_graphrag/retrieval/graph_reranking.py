"""Experimental entity-filtering and GDS subgraph-centrality reranking.

This module is isolated from production ``GraphRAGRetriever`` ranking so that
vector-only retrieval remains the default unless controlled experiments show
an improvement.
"""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from sci_graphrag.graph.neo4j import Neo4jConnection, Neo4jConnectionError

LOGGER = logging.getLogger(__name__)

CentralityAlgorithm = Literal["pagerank", "betweenness"]

GENERIC_ENTITY_TERMS: frozenset[str] = frozenset(
    {
        "aim",
        "analysis",
        "background",
        "case",
        "cases",
        "clinical",
        "cohort",
        "conclusion",
        "conclusions",
        "control",
        "controls",
        "data",
        "effect",
        "effects",
        "follow-up",
        "group",
        "groups",
        "level",
        "levels",
        "method",
        "methods",
        "objective",
        "objectives",
        "outcome",
        "outcomes",
        "participant",
        "participants",
        "patient",
        "patients",
        "purpose",
        "rate",
        "rates",
        "report",
        "reports",
        "research",
        "result",
        "results",
        "risk",
        "significant",
        "significantly",
        "studies",
        "study",
        "subject",
        "subjects",
        "trial",
        "trials",
        "year",
        "years",
    }
)


@dataclass(frozen=True)
class CentralityRerankedChunk:
    """One chunk with its experimental subgraph-centrality score and rank."""

    chunk_id: str
    article_id: str
    similarity_score: float
    centrality_score: float
    combined_score: float
    rank: int
    filtered_entities: tuple[str, ...]


def normalize_entity_key(name: str) -> str:
    """Normalize whitespace and case for entity matching."""
    return " ".join(name.split()).strip().casefold()


def filter_generic_entities(
    entities: Sequence[str],
    *,
    corpus_df: Mapping[str, int] | None = None,
    corpus_chunk_count: int | None = None,
    max_df_fraction: float = 0.05,
) -> tuple[str, ...]:
    """Filter abstract boilerplate and overly frequent corpus entities."""
    kept: list[str] = []
    seen: set[str] = set()
    for raw in entities:
        if not isinstance(raw, str):
            continue
        key = normalize_entity_key(raw)
        if len(key) < 2 or key in GENERIC_ENTITY_TERMS or key in seen:
            continue
        if (
            corpus_df is not None
            and corpus_chunk_count is not None
            and corpus_chunk_count > 0
            and corpus_df.get(key, 0) / corpus_chunk_count > max_df_fraction
        ):
            continue
        seen.add(key)
        kept.append(key)
    return tuple(kept)


def _normalize_scores(raw: Mapping[str, float]) -> dict[str, float]:
    if not raw:
        return {}
    max_score = max(raw.values())
    if max_score <= 0.0:
        return {key: 0.0 for key in raw}
    return {key: float(value) / max_score for key, value in raw.items()}


def compute_local_subgraph_centrality(
    chunk_entities: Mapping[str, Sequence[str]],
    *,
    algorithm: CentralityAlgorithm = "pagerank",
    filter_generic: bool = True,
) -> dict[str, float]:
    """Compute PageRank or Betweenness Centrality on a Chunk–Entity bipartite graph."""
    if algorithm not in {"pagerank", "betweenness"}:
        raise ValueError(f"Unsupported centrality algorithm {algorithm!r}.")
    if not chunk_entities:
        return {}

    import networkx as nx

    graph = nx.Graph()
    chunk_nodes: dict[str, str] = {}
    for chunk_id, entities in chunk_entities.items():
        node_key = f"chunk:{chunk_id}"
        chunk_nodes[chunk_id] = node_key
        graph.add_node(node_key, kind="chunk")
        active_entities = filter_generic_entities(entities) if filter_generic else tuple(entities)
        for entity in active_entities:
            entity_key = f"entity:{normalize_entity_key(entity)}"
            graph.add_node(entity_key, kind="entity")
            graph.add_edge(node_key, entity_key)

    if graph.number_of_edges() == 0:
        return {chunk_id: 0.0 for chunk_id in chunk_entities}

    if algorithm == "pagerank":
        scores = nx.pagerank(graph, alpha=0.85)
    else:
        scores = nx.betweenness_centrality(graph, normalized=True)

    raw_chunk_scores = {
        chunk_id: float(scores.get(node_key, 0.0)) if graph.degree(node_key) > 0 else 0.0
        for chunk_id, node_key in chunk_nodes.items()
    }
    return _normalize_scores(raw_chunk_scores)


def rerank_by_centrality(
    chunks: Sequence[Any],
    centrality_scores: Mapping[str, float],
    *,
    centrality_weight: float = 0.25,
    filtered_entities_by_chunk: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[CentralityRerankedChunk, ...]:
    """Combine normalized vector cosine similarity with subgraph centrality."""
    if not 0.0 <= centrality_weight <= 1.0 or not math.isfinite(centrality_weight):
        raise ValueError("centrality_weight must be between 0.0 and 1.0.")
    vector_weight = 1.0 - centrality_weight
    scored: list[tuple[float, float, str, Any, float]] = []
    for chunk in chunks:
        vector_rel = (float(chunk.similarity_score) + 1.0) / 2.0
        centrality = float(centrality_scores.get(chunk.chunk_id, 0.0))
        combined = vector_weight * vector_rel + centrality_weight * centrality
        scored.append((combined, float(chunk.similarity_score), chunk.chunk_id, chunk, centrality))
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    entities_map = filtered_entities_by_chunk or {}
    return tuple(
        CentralityRerankedChunk(
            chunk_id=chunk.chunk_id,
            article_id=chunk.article_id,
            similarity_score=float(chunk.similarity_score),
            centrality_score=centrality,
            combined_score=combined,
            rank=rank,
            filtered_entities=entities_map.get(chunk.chunk_id, ()),
        )
        for rank, (combined, _sim, _cid, chunk, centrality) in enumerate(scored, start=1)
    )


class GdsSubgraphRanker:
    """Experimental Neo4j GDS subgraph PageRank / Betweenness Centrality scorer."""

    def __init__(self, connection: Neo4jConnection) -> None:
        self.connection = connection

    def score_chunks(
        self,
        chunk_ids: Sequence[str],
        *,
        algorithm: CentralityAlgorithm = "pagerank",
        filter_generic: bool = True,
    ) -> dict[str, float]:
        """Project the query-scoped Chunk–Entity subgraph in GDS and score Chunks."""
        if algorithm not in {"pagerank", "betweenness"}:
            raise ValueError(f"Unsupported centrality algorithm {algorithm!r}.")
        active_ids = list(dict.fromkeys(cid for cid in chunk_ids if cid))
        if not active_ids:
            return {}

        graph_name = f"phase5_rerank_{uuid.uuid4().hex}"
        excluded = sorted(GENERIC_ENTITY_TERMS) if filter_generic else []
        project_query = """
        MATCH (c:Chunk)-[r:MENTIONS]->(e:Entity)
        WHERE c.chunk_id IN $chunk_ids AND NOT e.name IN $excluded
        WITH gds.graph.project(
          $graph_name,
          c,
          e,
          {
            sourceNodeLabels: labels(c),
            targetNodeLabels: labels(e),
            relationshipType: 'MENTIONS'
          },
          {undirectedRelationshipTypes: ['MENTIONS']}
        ) AS g
        RETURN g.graphName AS graphName, g.nodeCount AS nodeCount,
               g.relationshipCount AS relationshipCount
        """
        algo_proc = "gds.pageRank.stream" if algorithm == "pagerank" else "gds.betweenness.stream"
        stream_query = f"""
        CALL {algo_proc}($graph_name)
        YIELD nodeId, score
        WITH gds.util.asNode(nodeId) AS node, score
        WHERE node:Chunk AND node.chunk_id IN $chunk_ids
        RETURN node.chunk_id AS chunk_id, score
        """
        drop_query = "CALL gds.graph.drop($graph_name, false) YIELD graphName RETURN graphName"

        projection_created = False
        scores: dict[str, float] = {cid: 0.0 for cid in active_ids}
        try:
            with self.connection.read_session() as session:
                projected = session.run(
                    project_query,
                    {
                        "graph_name": graph_name,
                        "chunk_ids": active_ids,
                        "excluded": excluded,
                    },
                ).single()
                if projected is None:
                    return scores
                projection_created = True
                for record in session.run(
                    stream_query,
                    {"graph_name": graph_name, "chunk_ids": active_ids},
                ):
                    row = record.data()
                    cid = row.get("chunk_id")
                    val = row.get("score")
                    if isinstance(cid, str) and isinstance(val, (int, float)):
                        scores[cid] = float(val)
        except Neo4jConnectionError:
            raise
        except Exception as exc:
            LOGGER.warning("GDS subgraph centrality failed (%s).", type(exc).__name__)
            raise Neo4jConnectionError("GDS subgraph centrality query failed.") from exc
        finally:
            if projection_created:
                try:
                    with self.connection.read_session() as session:
                        session.run(drop_query, {"graph_name": graph_name}).consume()
                except Exception:
                    LOGGER.warning("Failed to drop temporary GDS projection %s.", graph_name)
        return _normalize_scores(scores)


__all__ = [
    "CentralityAlgorithm",
    "CentralityRerankedChunk",
    "GENERIC_ENTITY_TERMS",
    "GdsSubgraphRanker",
    "compute_local_subgraph_centrality",
    "filter_generic_entities",
    "normalize_entity_key",
    "rerank_by_centrality",
]
