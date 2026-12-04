"""Tests for Recall@k and mean reciprocal rank calculations."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from sci_graphrag.evaluation.metrics import (
    QuestionRetrievalResult,
    aggregate_retrieval_results,
    evaluate_retrieval_question,
    first_relevant_rank,
    recall_at_k,
    reciprocal_rank,
    unique_article_ranking,
    validate_k_values,
)
from sci_graphrag.retrieval import EvaluationQuestion


@dataclass(frozen=True)
class FakeChunk:
    chunk_id: str
    article_id: str


def test_unique_article_ranking_drops_duplicates_and_blanks() -> None:
    assert unique_article_ranking(["pmid:1", "", "pmid:2", "pmid:1", "pmid:3"]) == (
        "pmid:1",
        "pmid:2",
        "pmid:3",
    )


@pytest.mark.parametrize(
    ("rank", "expected_at_5", "expected_at_10"),
    [(1, 1.0, 1.0), (5, 1.0, 1.0), (6, 0.0, 1.0), (10, 0.0, 1.0), (11, 0.0, 0.0)],
)
def test_recall_at_k_boundaries(rank: int, expected_at_5: float, expected_at_10: float) -> None:
    ranking = [f"pmid:{index}" for index in range(1, 13)]
    relevant = {f"pmid:{rank}"}
    assert recall_at_k(ranking, relevant, 5) == expected_at_5
    assert recall_at_k(ranking, relevant, 10) == expected_at_10


def test_reciprocal_rank_and_first_relevant_rank() -> None:
    ranking = ["pmid:9", "pmid:8", "pmid:7", "pmid:1"]
    assert first_relevant_rank(ranking, {"pmid:1"}) == 4
    assert reciprocal_rank(ranking, {"pmid:1"}) == pytest.approx(0.25)
    assert first_relevant_rank(ranking, {"pmid:404"}) is None
    assert reciprocal_rank(ranking, {"pmid:404"}) == 0.0


def test_multiple_relevant_articles_use_fractional_recall() -> None:
    ranking = ["pmid:1", "pmid:2", "pmid:3"]
    assert recall_at_k(ranking, {"pmid:1", "pmid:3", "pmid:4"}, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranking, {"pmid:1", "pmid:3", "pmid:4"}, 3) == pytest.approx(2 / 3)


def test_empty_results_and_invalid_cutoffs() -> None:
    assert recall_at_k([], {"pmid:1"}, 5) == 0.0
    assert reciprocal_rank([], {"pmid:1"}) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(["pmid:1"], {"pmid:1"}, 0)
    with pytest.raises(ValueError):
        validate_k_values([])
    with pytest.raises(ValueError):
        validate_k_values([5, 0])
    assert validate_k_values([10, 5, 5]) == (5, 10)


def test_evaluate_retrieval_question_deduplicates_chunks() -> None:
    question = EvaluationQuestion(article_id="pmid:2", question="A question?")
    chunks = [
        FakeChunk("1:semantic:0000", "pmid:1"),
        FakeChunk("1:semantic:0001", "pmid:1"),
        FakeChunk("2:semantic:0000", "pmid:2"),
    ]
    result = evaluate_retrieval_question(
        question,
        chunks,
        strategy="semantic",
        mode="vector_only",
        k_values=[1, 2, 5],
    )
    assert result.retrieved_article_ids == ("pmid:1", "pmid:2")
    assert result.target_rank == 2
    assert result.recall_at_k == {1: 0.0, 2: 1.0, 5: 1.0}
    assert result.reciprocal_rank == pytest.approx(0.5)
    assert result.to_dict()["recall_at_k"] == {"1": 0.0, "2": 1.0, "5": 1.0}


def test_aggregate_retrieval_results_reports_means_and_hit_counts() -> None:
    results = [
        QuestionRetrievalResult(
            article_id="pmid:1",
            question="q1",
            strategy="fixed",
            mode="vector_only",
            retrieved_chunk_ids=("1:fixed:0000",),
            retrieved_article_ids=("pmid:1",),
            target_rank=1,
            recall_at_k={5: 1.0, 10: 1.0},
            reciprocal_rank=1.0,
        ),
        QuestionRetrievalResult(
            article_id="pmid:2",
            question="q2",
            strategy="fixed",
            mode="vector_only",
            retrieved_chunk_ids=("3:fixed:0000",),
            retrieved_article_ids=("pmid:3",),
            target_rank=None,
            recall_at_k={5: 0.0, 10: 0.0},
            reciprocal_rank=0.0,
        ),
    ]
    aggregate = aggregate_retrieval_results(results, [5, 10])
    assert aggregate["count"] == 2
    assert aggregate["recall_at_5"] == 0.5
    assert aggregate["recall_at_10"] == 0.5
    assert aggregate["hit_count_at_5"] == 1
    assert aggregate["mrr"] == 0.5
