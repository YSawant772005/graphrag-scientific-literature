"""Tests for exact in-memory vector retrieval over chunking artifacts."""

from __future__ import annotations

import numpy as np
import pytest

from sci_graphrag.evaluation.offline import (
    OfflineRetrievalError,
    OfflineVectorIndex,
    evaluate_offline_strategy,
    load_embedding_index,
    normalize_article_id,
)
from sci_graphrag.io import write_jsonl
from sci_graphrag.retrieval import EvaluationQuestion


def _rows() -> list[dict[str, object]]:
    return [
        {
            "chunk_id": "1:fixed:0000",
            "article_id": 1,
            "strategy": "fixed",
            "text": "first",
            "embedding": [1.0, 0.0, 0.0],
        },
        {
            "chunk_id": "2:fixed:0000",
            "article_id": "2",
            "strategy": "fixed",
            "text": "second",
            "embedding": [0.0, 1.0, 0.0],
        },
        {
            "chunk_id": "3:fixed:0000",
            "article_id": "pmid:3",
            "strategy": "fixed",
            "text": "third",
            "embedding": [0.0, 0.0, 1.0],
        },
    ]


def test_normalize_article_id_accepts_pmid_forms() -> None:
    assert normalize_article_id(123) == "pmid:123"
    assert normalize_article_id("123") == "pmid:123"
    assert normalize_article_id("pmid:123") == "pmid:123"
    with pytest.raises(OfflineRetrievalError):
        normalize_article_id(True)
    with pytest.raises(OfflineRetrievalError):
        normalize_article_id("not-a-pmid")


def test_exact_search_orders_by_cosine_similarity() -> None:
    index = OfflineVectorIndex.from_rows(_rows(), expected_dimension=3, strategy="fixed")
    results = index.search([0.8, 0.6, 0.0], top_k=2)
    assert [chunk.chunk_id for chunk in results] == ["1:fixed:0000", "2:fixed:0000"]
    assert results[0].similarity_score == pytest.approx(0.8)
    assert results[0].article_id == "pmid:1"
    assert results[0].source == "vector"
    assert results[0].vector_rank == 1


def test_index_validates_duplicates_dimensions_and_zero_vectors() -> None:
    duplicate = _rows()
    duplicate[1]["chunk_id"] = duplicate[0]["chunk_id"]
    with pytest.raises(OfflineRetrievalError, match="Duplicate"):
        OfflineVectorIndex.from_rows(duplicate, expected_dimension=3)

    wrong_dimension = _rows()
    wrong_dimension[0]["embedding"] = [1.0, 0.0]
    with pytest.raises(OfflineRetrievalError, match="embedding values"):
        OfflineVectorIndex.from_rows(wrong_dimension, expected_dimension=3)

    zero = _rows()
    zero[0]["embedding"] = [0.0, 0.0, 0.0]
    with pytest.raises(OfflineRetrievalError, match="zero embedding"):
        OfflineVectorIndex.from_rows(zero, expected_dimension=3)

    with pytest.raises(OfflineRetrievalError, match="strategy"):
        OfflineVectorIndex.from_rows(_rows(), expected_dimension=3, strategy="semantic")


def test_evaluate_offline_strategy_computes_recall_and_mrr() -> None:
    index = OfflineVectorIndex.from_rows(_rows(), expected_dimension=3, strategy="fixed")
    questions = [
        EvaluationQuestion(article_id="pmid:2", question="Question one?"),
        EvaluationQuestion(article_id="pmid:3", question="Question two?"),
    ]
    query_matrix = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    results = evaluate_offline_strategy(
        questions,
        index,
        query_matrix,
        strategy="fixed",
        k_values=[1, 2],
    )
    assert results[0].target_rank == 2
    assert results[0].recall_at_k == {1: 0.0, 2: 1.0}
    assert results[0].reciprocal_rank == pytest.approx(0.5)
    assert results[1].target_rank == 1
    assert results[1].recall_at_k == {1: 1.0, 2: 1.0}


def test_evaluate_offline_strategy_rejects_wrong_query_shape() -> None:
    index = OfflineVectorIndex.from_rows(_rows(), expected_dimension=3)
    with pytest.raises(OfflineRetrievalError, match="Query matrix"):
        evaluate_offline_strategy(
            [EvaluationQuestion(article_id="pmid:1", question="q")],
            index,
            np.zeros((1, 2), dtype=np.float32),
            strategy="fixed",
            k_values=[5],
        )


def test_load_embedding_index_reads_jsonl(tmp_path) -> None:
    path = tmp_path / "embeddings_fixed.jsonl"
    write_jsonl(path, _rows())
    index = load_embedding_index(path, strategy="fixed", expected_dimension=3)
    assert len(index.chunk_ids) == 3
