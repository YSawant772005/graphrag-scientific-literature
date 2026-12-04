"""Shared builders for application unit tests."""

from __future__ import annotations

from collections.abc import Sequence

from sci_graphrag.retrieval import RetrievalResult, RetrievedChunk


def make_chunk(
    chunk_id: str = "40000001:semantic:0",
    *,
    article_id: str = "40000001",
    text: str = "A representative scientific evidence passage.",
    similarity: float = 0.80,
    rerank: float = 0.70,
    source: str = "vector",
    vector_rank: int | None = 1,
    graph_distance: int = 0,
    shared_entities: tuple[str, ...] = (),
    seed_ids: tuple[str, ...] | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        article_id=article_id,
        text=text,
        similarity_score=similarity,
        vector_index_score=0.81 if source == "vector" else None,
        vector_rank=vector_rank,
        graph_distance=graph_distance,
        shared_entities=shared_entities,
        source_seed_ids=seed_ids or (chunk_id,),
        rerank_score=rerank,
        source=source,  # type: ignore[arg-type]
    )


def make_result(
    ranked: Sequence[RetrievedChunk],
    *,
    vector: Sequence[RetrievedChunk] | None = None,
    graph: Sequence[RetrievedChunk] | None = None,
    query: str = "test question",
) -> RetrievalResult:
    return RetrievalResult(
        query=query,
        vector_results=tuple(vector if vector is not None else ranked),
        graph_expanded_results=tuple(graph or ()),
        ranked_results=tuple(ranked),
    )
