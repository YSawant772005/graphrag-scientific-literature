"""Retrieval metrics: Recall@k and mean reciprocal rank."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol


class RetrievedEvidence(Protocol):
    chunk_id: str
    article_id: str


def validate_k_values(k_values: Sequence[int]) -> tuple[int, ...]:
    """Return sorted unique positive cut-offs or raise a clear error."""
    if not k_values:
        raise ValueError("k_values must contain at least one positive integer.")
    validated: set[int] = set()
    for value in k_values:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("k_values must contain only positive integers.")
        validated.add(value)
    return tuple(sorted(validated))


def unique_article_ranking(article_ids: Iterable[str]) -> tuple[str, ...]:
    """Return Article IDs in first-occurrence order, dropping duplicates and blanks."""
    seen: set[str] = set()
    ranking: list[str] = []
    for article_id in article_ids:
        if not isinstance(article_id, str) or not article_id or article_id in seen:
            continue
        seen.add(article_id)
        ranking.append(article_id)
    return tuple(ranking)


def recall_at_k(
    retrieved_article_ids: Sequence[str],
    relevant_article_ids: set[str],
    k: int,
) -> float:
    """Return the fraction of relevant Articles found in the first ``k`` Articles."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")
    if not relevant_article_ids:
        return 0.0
    ranking = unique_article_ranking(retrieved_article_ids)
    found = set(ranking[:k]) & relevant_article_ids
    return len(found) / len(relevant_article_ids)


def reciprocal_rank(
    retrieved_article_ids: Sequence[str],
    relevant_article_ids: set[str],
) -> float:
    """Return ``1 / rank`` of the first relevant Article, or zero when absent."""
    if not relevant_article_ids:
        return 0.0
    ranking = unique_article_ranking(retrieved_article_ids)
    for rank, article_id in enumerate(ranking, start=1):
        if article_id in relevant_article_ids:
            return 1.0 / rank
    return 0.0


def first_relevant_rank(
    retrieved_article_ids: Sequence[str],
    relevant_article_ids: set[str],
) -> int | None:
    """Return the 1-based rank of the first relevant Article, or ``None``."""
    ranking = unique_article_ranking(retrieved_article_ids)
    for rank, article_id in enumerate(ranking, start=1):
        if article_id in relevant_article_ids:
            return rank
    return None


@dataclass(frozen=True)
class QuestionRetrievalResult:
    """Per-question retrieval outcome for one strategy and retrieval mode."""

    article_id: str
    question: str
    strategy: str
    mode: str
    retrieved_chunk_ids: tuple[str, ...]
    retrieved_article_ids: tuple[str, ...]
    target_rank: int | None
    recall_at_k: Mapping[int, float]
    reciprocal_rank: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "article_id": self.article_id,
            "question": self.question,
            "strategy": self.strategy,
            "mode": self.mode,
            "retrieved_chunk_ids": list(self.retrieved_chunk_ids),
            "retrieved_article_ids": list(self.retrieved_article_ids),
            "target_rank": self.target_rank,
            "recall_at_k": {str(k): value for k, value in self.recall_at_k.items()},
            "reciprocal_rank": self.reciprocal_rank,
        }


def evaluate_retrieval_question(
    question: Any,
    retrieved: Sequence[RetrievedEvidence],
    *,
    strategy: str,
    mode: str,
    k_values: Sequence[int],
) -> QuestionRetrievalResult:
    """Evaluate one question against its target Article identifier."""
    cutoffs = validate_k_values(k_values)
    article_id = getattr(question, "article_id", None)
    question_text = getattr(question, "question", None)
    if not isinstance(article_id, str) or not article_id:
        raise ValueError("question.article_id must be a non-empty string.")
    if not isinstance(question_text, str) or not question_text:
        raise ValueError("question.question must be a non-empty string.")

    chunks = tuple(retrieved)
    chunk_ids = tuple(chunk.chunk_id for chunk in chunks)
    article_ids = tuple(chunk.article_id for chunk in chunks)
    relevant = {article_id}
    ranking = unique_article_ranking(article_ids)
    return QuestionRetrievalResult(
        article_id=article_id,
        question=question_text,
        strategy=strategy,
        mode=mode,
        retrieved_chunk_ids=chunk_ids,
        retrieved_article_ids=ranking,
        target_rank=first_relevant_rank(article_ids, relevant),
        recall_at_k={k: recall_at_k(article_ids, relevant, k) for k in cutoffs},
        reciprocal_rank=reciprocal_rank(article_ids, relevant),
    )


def _mean(values: Iterable[float]) -> float | None:
    materialized = list(values)
    if not materialized:
        return None
    return sum(materialized) / len(materialized)


def aggregate_retrieval_results(
    results: Sequence[QuestionRetrievalResult],
    k_values: Sequence[int],
) -> dict[str, Any]:
    """Aggregate per-question metrics into means and hit counts."""
    cutoffs = validate_k_values(k_values)
    aggregate: dict[str, Any] = {
        "count": len(results),
        "mrr": _mean(result.reciprocal_rank for result in results),
    }
    for k in cutoffs:
        aggregate[f"recall_at_{k}"] = _mean(result.recall_at_k[k] for result in results)
        aggregate[f"hit_count_at_{k}"] = sum(1 for result in results if result.recall_at_k[k] > 0.0)
    return aggregate
