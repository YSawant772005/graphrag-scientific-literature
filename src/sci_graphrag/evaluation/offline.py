"""Exact in-memory vector retrieval for chunking-strategy comparison.

Phase 2 only stores semantic chunks in Neo4j. This module therefore evaluates the
fixed-token and sentence-boundary artifacts against their stored embeddings directly.
It performs exact cosine search and never writes to Neo4j or changes retrieval ranking.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sci_graphrag.evaluation.metrics import (
    QuestionRetrievalResult,
    evaluate_retrieval_question,
    validate_k_values,
)
from sci_graphrag.io import read_jsonl
from sci_graphrag.retrieval import RetrievedChunk


class OfflineRetrievalError(RuntimeError):
    """Raised when an evaluation-only embedding artifact is malformed."""


def normalize_article_id(value: object) -> str:
    """Normalize stored PMID values to the graph's ``pmid:<PMID>`` form."""
    if isinstance(value, bool):
        raise OfflineRetrievalError("Article identifier must not be a boolean.")
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("pmid:"):
            suffix = text[5:]
        else:
            suffix = text
    elif isinstance(value, int):
        suffix = str(value)
    else:
        raise OfflineRetrievalError("Article identifier must be a PMID or pmid:<PMID>.")
    try:
        pmid = int(suffix)
    except (TypeError, ValueError) as exc:
        raise OfflineRetrievalError(f"Invalid Article identifier {value!r}.") from exc
    if pmid <= 0:
        raise OfflineRetrievalError(f"Invalid Article identifier {value!r}.")
    return f"pmid:{pmid}"


@dataclass(frozen=True)
class OfflineVectorIndex:
    """Normalized chunk embeddings with exact cosine search."""

    chunk_ids: tuple[str, ...]
    article_ids: tuple[str, ...]
    texts: tuple[str, ...]
    matrix: np.ndarray
    dimension: int

    @classmethod
    def from_rows(
        cls,
        rows: Iterable[Mapping[str, Any]],
        *,
        expected_dimension: int,
        strategy: str | None = None,
    ) -> OfflineVectorIndex:
        if isinstance(expected_dimension, bool) or expected_dimension <= 0:
            raise OfflineRetrievalError("expected_dimension must be a positive integer.")

        chunk_ids: list[str] = []
        article_ids: list[str] = []
        texts: list[str] = []
        embeddings: list[list[float]] = []
        seen_chunk_ids: set[str] = set()
        for row in rows:
            chunk_id = row.get("chunk_id")
            article_id = row.get("article_id")
            text = row.get("text")
            embedding = row.get("embedding")
            if not isinstance(chunk_id, str) or not chunk_id:
                raise OfflineRetrievalError("Embedding row has no valid chunk_id.")
            if chunk_id in seen_chunk_ids:
                raise OfflineRetrievalError(f"Duplicate chunk_id {chunk_id!r}.")
            seen_chunk_ids.add(chunk_id)
            if strategy is not None and row.get("strategy") != strategy:
                raise OfflineRetrievalError(
                    f"Chunk {chunk_id!r} belongs to strategy {row.get('strategy')!r}; "
                    f"expected {strategy!r}."
                )
            if not isinstance(text, str):
                raise OfflineRetrievalError(f"Chunk {chunk_id!r} has no text.")
            if (
                not isinstance(embedding, Sequence)
                or isinstance(embedding, (str, bytes))
                or len(embedding) != expected_dimension
            ):
                raise OfflineRetrievalError(
                    f"Chunk {chunk_id!r} does not have {expected_dimension} embedding values."
                )
            vector = []
            for value in embedding:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    raise OfflineRetrievalError(
                        f"Chunk {chunk_id!r} has a non-finite or non-numeric embedding."
                    )
                vector.append(float(value))
            if not any(vector):
                raise OfflineRetrievalError(f"Chunk {chunk_id!r} has a zero embedding.")
            chunk_ids.append(chunk_id)
            article_ids.append(normalize_article_id(article_id))
            texts.append(text)
            embeddings.append(vector)

        if not embeddings:
            raise OfflineRetrievalError("Embedding artifact contains no rows.")
        matrix = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0.0):
            raise OfflineRetrievalError("Embedding artifact contains invalid vector norms.")
        matrix = matrix / norms[:, None]
        return cls(
            chunk_ids=tuple(chunk_ids),
            article_ids=tuple(article_ids),
            texts=tuple(texts),
            matrix=matrix,
            dimension=expected_dimension,
        )

    def search(self, query_vector: Sequence[float], *, top_k: int) -> tuple[RetrievedChunk, ...]:
        """Return the exact cosine top-k for one query vector."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise OfflineRetrievalError("top_k must be a positive integer.")
        vector = np.asarray(query_vector, dtype=np.float32)
        if vector.ndim != 1 or vector.shape[0] != self.dimension:
            raise OfflineRetrievalError(
                f"Query vector must have shape ({self.dimension},), got {vector.shape}."
            )
        if not np.all(np.isfinite(vector)):
            raise OfflineRetrievalError("Query vector contains non-finite values.")
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise OfflineRetrievalError("Query vector must have a non-zero norm.")
        scores = self.matrix @ (vector / norm)
        scores = np.clip(scores, -1.0, 1.0)
        order = np.lexsort((np.asarray(self.chunk_ids), -scores))[:top_k]
        results: list[RetrievedChunk] = []
        for rank, index in enumerate(order.tolist(), start=1):
            score = float(scores[index])
            chunk_id = self.chunk_ids[index]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    article_id=self.article_ids[index],
                    text=self.texts[index],
                    similarity_score=score,
                    vector_index_score=None,
                    vector_rank=rank,
                    graph_distance=0,
                    shared_entities=(),
                    source_seed_ids=(chunk_id,),
                    rerank_score=(score + 1.0) / 2.0,
                    source="vector",
                )
            )
        return tuple(results)


def load_embedding_index(
    path: Path,
    *,
    strategy: str,
    expected_dimension: int,
) -> OfflineVectorIndex:
    """Load one Phase 1 embedding artifact into an exact-search index."""
    return OfflineVectorIndex.from_rows(
        read_jsonl(path),
        expected_dimension=expected_dimension,
        strategy=strategy,
    )


def evaluate_offline_strategy(
    questions: Sequence[Any],
    index: OfflineVectorIndex,
    query_matrix: np.ndarray,
    *,
    strategy: str,
    k_values: Sequence[int],
) -> tuple[QuestionRetrievalResult, ...]:
    """Evaluate one chunking strategy using exact vector retrieval."""
    cutoffs = validate_k_values(k_values)
    matrix = np.asarray(query_matrix, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape != (len(questions), index.dimension):
        raise OfflineRetrievalError(
            f"Query matrix must have shape ({len(questions)}, {index.dimension}), "
            f"got {matrix.shape}."
        )
    top_k = max(cutoffs)
    results: list[QuestionRetrievalResult] = []
    for position, question in enumerate(questions):
        retrieved = index.search(matrix[position], top_k=top_k)
        results.append(
            evaluate_retrieval_question(
                question,
                retrieved,
                strategy=strategy,
                mode="vector_only",
                k_values=cutoffs,
            )
        )
    return tuple(results)
