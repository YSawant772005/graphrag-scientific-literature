"""Phase 2 orchestration for building the Neo4j knowledge graph."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from sci_graphrag.config import Settings
from sci_graphrag.graph.entities import (
    EntityExtractionUnavailable,
    EntityExtractor,
    EntityMention,
    ScispaCyEntityExtractor,
)
from sci_graphrag.graph.neo4j import Neo4jConnection, Neo4jGraphStore
from sci_graphrag.io import read_jsonl, sha256_file, write_json

LOGGER = logging.getLogger(__name__)


class Phase2ValidationError(RuntimeError):
    """Raised when Phase 1 inputs or graph results violate the Phase 2 contract."""


class GraphStoreLike(Protocol):
    def ensure_schema(self) -> None: ...

    def upsert_articles(self, rows: Sequence[Mapping[str, Any]]) -> int: ...

    def upsert_chunks(self, rows: Sequence[Mapping[str, Any]]) -> int: ...

    def upsert_entities(self, rows: Sequence[Mapping[str, Any]]) -> int: ...

    def link_articles_to_chunks(self, rows: Sequence[Mapping[str, Any]]) -> int: ...

    def link_chunks_to_entities(self, rows: Sequence[Mapping[str, Any]]) -> int: ...

    def ensure_vector_index(self) -> Mapping[str, Any]: ...

    def create_semantic_similarity_relationships(
        self,
        *,
        expected_chunk_count: int,
        batch_size: int,
        top_k: int,
        concurrency: int,
        random_seed: int,
    ) -> Mapping[str, int]: ...

    def graph_counts(self) -> Mapping[str, int]: ...


def _batches(rows: Iterator[dict[str, Any]], batch_size: int) -> Iterator[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    for row in rows:
        batch.append(row)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _write_batches(
    rows: Iterator[dict[str, Any]],
    *,
    batch_size: int,
    write: Any,
    operation: str,
) -> tuple[int, int]:
    record_count = 0
    batch_count = 0
    for batch in _batches(rows, batch_size):
        written = int(write(batch))
        if written != len(batch):
            raise Phase2ValidationError(
                f"{operation} wrote {written} of {len(batch)} records in batch {batch_count}."
            )
        record_count += written
        batch_count += 1
        LOGGER.info(
            "Wrote %s batch=%d records=%d total=%d",
            operation,
            batch_count,
            written,
            record_count,
        )
    return record_count, batch_count


def _article_rows(
    articles_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    articles: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for source in read_jsonl(articles_path):
        try:
            article_id = f"pmid:{int(source['pmid'])}"
        except (KeyError, TypeError, ValueError) as exc:
            raise Phase2ValidationError("Chunkable article is missing a valid PMID.") from exc
        if article_id in by_id:
            raise Phase2ValidationError(f"Duplicate Phase 1 article identifier {article_id}.")
        row = {
            "article_id": article_id,
            "title": str(source.get("title") or ""),
            "pub_date": str(source.get("publication_date") or ""),
        }
        by_id[article_id] = row
        articles.append(row)
    if not articles:
        raise Phase2ValidationError(f"No chunkable articles were found in {articles_path}.")
    return articles, by_id


def _validate_chunk_pair(
    chunk: Mapping[str, Any],
    embedding_row: Mapping[str, Any],
    article_ids: set[str],
    seen_chunk_ids: set[str],
    dimension: int,
) -> dict[str, Any]:
    chunk_id = str(chunk.get("chunk_id") or "")
    if not chunk_id:
        raise Phase2ValidationError("Semantic chunk is missing chunk_id.")
    if chunk_id in seen_chunk_ids:
        raise Phase2ValidationError(f"Duplicate semantic chunk identifier {chunk_id}.")
    seen_chunk_ids.add(chunk_id)
    if embedding_row.get("chunk_id") != chunk_id:
        raise Phase2ValidationError(
            f"Chunk/embedding mismatch: {chunk_id!r} != {embedding_row.get('chunk_id')!r}."
        )
    try:
        article_id = f"pmid:{int(chunk['article_id'])}"
    except (KeyError, TypeError, ValueError) as exc:
        raise Phase2ValidationError(f"Chunk {chunk_id!r} has an invalid article_id.") from exc
    if article_id not in article_ids:
        raise Phase2ValidationError(f"Chunk {chunk_id!r} refers to unknown article {article_id!r}.")
    if chunk.get("strategy") != "semantic":
        raise Phase2ValidationError(
            f"Phase 2 expects semantic chunks; {chunk_id!r} uses {chunk.get('strategy')!r}."
        )

    embedding = embedding_row.get("embedding")
    if not isinstance(embedding, list) or len(embedding) != dimension:
        actual = len(embedding) if isinstance(embedding, list) else "not a list"
        raise Phase2ValidationError(
            f"Chunk {chunk_id!r} requires a {dimension}-value embedding; got {actual}."
        )
    try:
        vector = [float(value) for value in embedding]
    except (TypeError, ValueError) as exc:
        raise Phase2ValidationError(
            f"Chunk {chunk_id!r} embedding contains non-numeric values."
        ) from exc
    if not all(math.isfinite(value) for value in vector):
        raise Phase2ValidationError(f"Chunk {chunk_id!r} embedding contains non-finite values.")

    return {
        "chunk_id": chunk_id,
        "article_id": article_id,
        "text": str(chunk.get("text") or ""),
        "embedding": vector,
    }


def _entity_row(mention: EntityMention) -> dict[str, str]:
    return {"name": mention.name, "type": mention.entity_type}


def _mention_row(chunk_id: str, mention: EntityMention) -> dict[str, str]:
    return {"chunk_id": chunk_id, **_entity_row(mention)}


def build_phase2_graph(
    settings: Settings,
    store: GraphStoreLike,
    *,
    entity_extractor: EntityExtractor | None = None,
) -> dict[str, Any]:
    """Build the Article/Chunk/Entity graph from existing Phase 1 artifacts."""
    data_dir = Path(settings.paths.data_dir)
    articles_path = data_dir / "processed" / "articles_chunkable.jsonl"
    chunks_path = Path(settings.paths.chunks_dir) / "chunks_semantic.jsonl"
    embeddings_path = Path(settings.paths.embeddings_dir) / "embeddings_semantic.jsonl"
    if not all(path.is_file() for path in (articles_path, chunks_path, embeddings_path)):
        raise Phase2ValidationError(
            "Phase 2 requires the Phase 1 chunkable articles and semantic chunk/embedding files."
        )

    articles, articles_by_id = _article_rows(articles_path)
    article_ids = set(articles_by_id)
    batch_size = settings.graph.batch_size
    phase_started_at = time.perf_counter()
    article_started_at = phase_started_at
    store.ensure_schema()
    article_count, article_batches = _write_batches(
        iter(articles),
        batch_size=batch_size,
        write=store.upsert_articles,
        operation="Article nodes",
    )
    article_ingestion_seconds = time.perf_counter() - article_started_at

    extraction_status = "ready"
    extraction_error: str | None = None
    active_extractor = entity_extractor
    if active_extractor is None:
        try:
            active_extractor = ScispaCyEntityExtractor(
                settings.graph.entity_model,
                batch_size=settings.graph.entity_extraction_batch_size,
            )
        except EntityExtractionUnavailable as exc:
            extraction_status = "unavailable"
            extraction_error = str(exc)
            LOGGER.error("%s Entity relationships will not be created.", exc)

    chunk_ids: set[str] = set()
    unique_entities: set[tuple[str, str]] = set()
    unique_mentions: set[tuple[str, str, str]] = set()
    chunks_with_entities = 0
    entity_failures = 0
    chunk_batches = 0
    entity_batches = 0
    mention_batches = 0
    chunks_written = 0
    entity_batch_size = settings.graph.entity_extraction_batch_size
    chunk_started_at = time.perf_counter()
    chunk_iter = read_jsonl(chunks_path)
    embedding_iter = read_jsonl(embeddings_path)

    sentinel = object()
    while True:
        chunk_batch: list[dict[str, Any]] = []
        for _ in range(batch_size):
            chunk = next(chunk_iter, sentinel)
            embedding_row = next(embedding_iter, sentinel)
            if chunk is sentinel and embedding_row is sentinel:
                break
            if chunk is sentinel or embedding_row is sentinel:
                raise Phase2ValidationError(
                    "Semantic chunk and embedding files contain different numbers of rows."
                )
            chunk_batch.append(
                _validate_chunk_pair(
                    chunk,
                    embedding_row,
                    article_ids,
                    chunk_ids,
                    settings.graph.embedding_dimension,
                )
            )
        if not chunk_batch:
            break

        chunk_written = store.upsert_chunks(chunk_batch)
        if chunk_written != len(chunk_batch):
            raise Phase2ValidationError(
                f"Chunk batch wrote {chunk_written} of {len(chunk_batch)} records."
            )
        chunks_written += chunk_written
        chunk_batches += 1
        article_links = [
            {"article_id": row["article_id"], "chunk_id": row["chunk_id"]} for row in chunk_batch
        ]
        linked = store.link_articles_to_chunks(article_links)
        if linked != len(article_links):
            raise Phase2ValidationError(
                f"Article-to-chunk batch linked {linked} of {len(article_links)} records."
            )

        entity_rows: dict[tuple[str, str], dict[str, str]] = {}
        mention_rows: dict[tuple[str, str, str], dict[str, str]] = {}
        if active_extractor is not None:
            for start in range(0, len(chunk_batch), entity_batch_size):
                extraction_batch = chunk_batch[start : start + entity_batch_size]
                try:
                    extracted = active_extractor.extract_many(
                        [str(row["text"]) for row in extraction_batch]
                    )
                    if len(extracted) != len(extraction_batch):
                        raise Phase2ValidationError(
                            "Entity extractor returned a different number of rows "
                            "than input chunks."
                        )
                except Exception:
                    LOGGER.exception(
                        "Biomedical entity extraction failed for %d chunks; continuing.",
                        len(extraction_batch),
                    )
                    entity_failures += len(extraction_batch)
                    extraction_status = "partial_failure"
                    continue

                for chunk_row, mentions in zip(extraction_batch, extracted, strict=True):
                    if mentions:
                        chunks_with_entities += 1
                    for mention in mentions:
                        key = (mention.name, mention.entity_type)
                        mention_key = (str(chunk_row["chunk_id"]), *key)
                        entity_rows.setdefault(key, _entity_row(mention))
                        mention_rows.setdefault(
                            mention_key,
                            _mention_row(str(chunk_row["chunk_id"]), mention),
                        )

        if entity_rows:
            written_entities = store.upsert_entities(list(entity_rows.values()))
            if written_entities != len(entity_rows):
                raise Phase2ValidationError(
                    f"Entity batch wrote {written_entities} of {len(entity_rows)} records."
                )
            entity_batches += 1
            unique_entities.update(entity_rows)
        if mention_rows:
            written_mentions = store.link_chunks_to_entities(list(mention_rows.values()))
            if written_mentions != len(mention_rows):
                raise Phase2ValidationError(
                    f"Chunk-to-entity batch linked {written_mentions} "
                    f"of {len(mention_rows)} records."
                )
            mention_batches += 1
            unique_mentions.update(mention_rows)

        LOGGER.info(
            "Processed semantic graph batch=%d chunks=%d entities=%d mentions=%d",
            chunk_batches,
            len(chunk_batch),
            len(entity_rows),
            len(mention_rows),
        )

    chunk_ingestion_seconds = time.perf_counter() - chunk_started_at
    if next(chunk_iter, sentinel) is not sentinel or next(embedding_iter, sentinel) is not sentinel:
        raise Phase2ValidationError(
            "Semantic chunk and embedding files contain different numbers of rows."
        )
    if len(chunk_ids) != chunks_written:
        raise Phase2ValidationError("Chunk IDs are not unique in the Phase 1 semantic artifact.")

    index_started_at = time.perf_counter()
    index_status = store.ensure_vector_index()
    vector_index_seconds = time.perf_counter() - index_started_at
    similarity_started_at = time.perf_counter()
    similarity_stats = store.create_semantic_similarity_relationships(
        expected_chunk_count=chunks_written,
        batch_size=batch_size,
        top_k=settings.graph.similarity_top_k,
        concurrency=settings.graph.similarity_concurrency,
        random_seed=settings.graph.similarity_random_seed,
    )
    similarity_seconds = time.perf_counter() - similarity_started_at
    graph_counts = dict(store.graph_counts())
    if graph_counts.get("articles") != article_count:
        raise Phase2ValidationError(
            f"Graph contains {graph_counts.get('articles')} Article nodes; "
            f"expected {article_count}."
        )
    if graph_counts.get("chunks") != chunks_written:
        raise Phase2ValidationError(
            f"Graph contains {graph_counts.get('chunks')} Chunk nodes; expected {chunks_written}."
        )
    if graph_counts.get("has_chunk") != chunks_written:
        raise Phase2ValidationError(
            f"Graph contains {graph_counts.get('has_chunk')} HAS_CHUNK relationships; "
            f"expected {chunks_written}."
        )

    elapsed_seconds = time.perf_counter() - phase_started_at
    summary: dict[str, Any] = {
        "phase": 2,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {
            "primary_chunk_strategy": "semantic",
            "articles_path": str(articles_path),
            "articles_sha256": sha256_file(articles_path),
            "chunks_path": str(chunks_path),
            "chunks_sha256": sha256_file(chunks_path),
            "embeddings_path": str(embeddings_path),
            "embeddings_sha256": sha256_file(embeddings_path),
            "evaluation_data_read": False,
        },
        "configuration": {
            "database": settings.graph.database,
            "neo4j_image": settings.graph.neo4j_image,
            "gds_version": settings.graph.gds_version,
            "entity_model": settings.graph.entity_model,
            "embedding_dimension": settings.graph.embedding_dimension,
            "similarity_threshold_raw_cosine_exclusive": settings.graph.similarity_threshold,
            "similarity_top_k": settings.graph.similarity_top_k,
        },
        "entity_extraction": {
            "status": extraction_status,
            "error": extraction_error,
            "unique_entities": len(unique_entities),
            "unique_chunk_entity_mentions": len(unique_mentions),
            "chunks_with_entities": chunks_with_entities,
            "chunks_with_no_entities": chunks_written - chunks_with_entities,
            "chunks_failed": entity_failures,
        },
        "counts": graph_counts,
        "ingestion": {
            "articles_written": article_count,
            "chunks_written": chunks_written,
            "article_batches": article_batches,
            "chunk_batches": chunk_batches,
            "entity_write_batches": entity_batches,
            "mention_write_batches": mention_batches,
            **similarity_stats,
            "batch_size": batch_size,
            "entity_extraction_batch_size": entity_batch_size,
            "elapsed_seconds": round(elapsed_seconds, 3),
            "stage_seconds": {
                "article_schema_and_writes": round(article_ingestion_seconds, 3),
                "chunks_entities_and_links": round(chunk_ingestion_seconds, 3),
                "vector_index": round(vector_index_seconds, 3),
                "semantic_similarity": round(similarity_seconds, 3),
            },
            "chunks_per_second": round(chunks_written / elapsed_seconds, 3)
            if elapsed_seconds
            else 0.0,
            "entity_mentions_per_chunk_mean": round(len(unique_mentions) / chunks_written, 3)
            if chunks_written
            else 0.0,
        },
        "vector_index": {
            "name": settings.graph.vector_index_name,
            "state": index_status.get("state"),
            "dimensions": settings.graph.embedding_dimension,
            "similarity_function": settings.graph.similarity_function,
        },
    }
    manifest_path = Path(settings.paths.manifests_dir) / "graph_manifest.json"
    write_json(manifest_path, summary)
    summary["manifest_path"] = str(manifest_path)
    LOGGER.info(
        "Phase 2 graph complete: articles=%d chunks=%d entities=%d semantic_edges=%d",
        graph_counts.get("articles", 0),
        graph_counts.get("chunks", 0),
        graph_counts.get("entities", 0),
        graph_counts.get("semantic_similar", 0),
    )
    return summary


def run_phase2(
    settings: Settings,
    *,
    entity_extractor: EntityExtractor | None = None,
) -> dict[str, Any]:
    """Connect to Neo4j and run Phase 2 graph construction."""
    connection = Neo4jConnection(settings.graph)
    connection.connect()
    try:
        store = Neo4jGraphStore(connection, settings.graph)
        return build_phase2_graph(
            settings,
            store,
            entity_extractor=entity_extractor,
        )
    finally:
        connection.close()


__all__ = [
    "Phase2ValidationError",
    "build_phase2_graph",
    "run_phase2",
]
