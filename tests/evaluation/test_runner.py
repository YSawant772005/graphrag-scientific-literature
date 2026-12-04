"""Tests for Phase 4 runner orchestration with injected encoders and stores."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sci_graphrag.config import Settings
from sci_graphrag.evaluation.runner import (
    load_articles,
    load_evaluation_dataset,
    run_neo4j_retrieval,
    run_offline_retrieval,
)
from sci_graphrag.graph.neo4j import Neo4jConnectionError
from sci_graphrag.io import write_jsonl
from sci_graphrag.retrieval import EvaluationQuestion


class FakeEncoder:
    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = matrix
        self.texts: list[str] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.texts.extend(texts)
        return self.matrix


def _embedding_row(chunk_id: str, article_id: int, vector: np.ndarray) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "article_id": article_id,
        "strategy": "fixed",
        "text": f"text {chunk_id}",
        "embedding": [float(value) for value in vector],
    }


def _write_embeddings(directory: Path, strategy: str) -> None:
    first = np.zeros(384, dtype=np.float32)
    first[0] = 1.0
    second = np.zeros(384, dtype=np.float32)
    second[1] = 1.0
    rows = [
        _embedding_row(f"1:{strategy}:0000", 1, first),
        _embedding_row(f"2:{strategy}:0000", 2, second),
    ]
    for row in rows:
        row["strategy"] = strategy
    write_jsonl(directory / f"embeddings_{strategy}.jsonl", rows)


def test_run_offline_retrieval_reuses_questions_and_strategies(tmp_path) -> None:
    _write_embeddings(tmp_path, "fixed")
    _write_embeddings(tmp_path, "sentence")
    settings = Settings()
    settings.paths.embeddings_dir = tmp_path
    questions = [
        EvaluationQuestion(article_id="pmid:2", question="Question one?"),
        EvaluationQuestion(article_id="pmid:1", question="Question two?"),
    ]
    matrix = np.zeros((2, 384), dtype=np.float32)
    matrix[0, 1] = 1.0
    matrix[1, 0] = 1.0
    encoder = FakeEncoder(matrix)
    results = run_offline_retrieval(
        questions,
        settings,
        k_values=[5, 10],
        strategies=("fixed", "sentence"),
        encoder=encoder,  # type: ignore[arg-type]
    )
    assert set(results) == {"fixed", "sentence"}
    for strategy in ("fixed", "sentence"):
        assert [result.target_rank for result in results[strategy]] == [1, 1]
        assert all(result.recall_at_k[5] == 1.0 for result in results[strategy])
    assert encoder.texts == ["Question one?", "Question two?"]


def test_run_neo4j_retrieval_reports_unavailability(monkeypatch) -> None:
    @contextmanager
    def unavailable_retriever(settings):
        raise Neo4jConnectionError("Neo4j is not running")
        yield  # pragma: no cover

    monkeypatch.setattr(
        "sci_graphrag.evaluation.runner.configured_retriever",
        unavailable_retriever,
    )
    result = run_neo4j_retrieval(
        [EvaluationQuestion(article_id="pmid:1", question="q")],
        Settings(),
        k_values=[5, 10],
    )
    assert result["attempted"] is True
    assert result["available"] is False
    assert "Neo4j is not running" in result["error"]


def test_load_articles_and_evaluation_dataset_from_artifacts(tmp_path) -> None:
    processed = tmp_path / "processed"
    evaluation = tmp_path / "evaluation"
    processed.mkdir()
    evaluation.mkdir()
    write_jsonl(
        processed / "articles_all.jsonl",
        [
            {"pmid": 1, "retraction_flag": False},
            {"pmid": 2, "retraction_flag": True},
            {"pmid": 3, "retraction_flag": False},
        ],
    )
    write_jsonl(
        processed / "articles_chunkable.jsonl",
        [{"pmid": 1, "retraction_flag": False}],
    )
    write_jsonl(
        evaluation / "pubmedqa_eval.jsonl",
        [
            {
                "pubid": 1,
                "question": "Does it work?",
                "long_answer": "Yes, in this fixture.",
                "final_decision": "yes",
                "context": {"labels": ["ignored"]},
            },
            {
                "pubid": 2,
                "question": "Retracted?",
                "long_answer": "Reference.",
                "final_decision": "no",
                "context": {},
            },
            {
                "pubid": 3,
                "question": "Not chunkable?",
                "long_answer": "Reference.",
                "final_decision": "maybe",
                "context": {},
            },
        ],
    )
    settings = Settings()
    settings.paths.processed_data_dir = processed
    settings.paths.evaluation_dir = evaluation
    dataset = load_evaluation_dataset(settings, sample_size=1, seed=42)
    assert dataset.questions[0].article_id == "pmid:1"
    assert dataset.manifest["excluded_by_reason"] == {
        "not_chunkable": 1,
        "retraction_excluded": 1,
    }
    assert load_articles(processed / "articles_chunkable.jsonl") == {
        1: {"pmid": 1, "retraction_flag": False}
    }


def test_load_articles_rejects_missing_pmid(tmp_path) -> None:
    path = tmp_path / "bad.jsonl"
    write_jsonl(path, [{"title": "no pmid"}])
    with pytest.raises(ValueError, match="valid PMID"):
        load_articles(path)
