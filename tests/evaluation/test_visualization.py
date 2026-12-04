"""Tests for evaluation charts, including suppression when data is absent."""

from __future__ import annotations

from sci_graphrag.evaluation.dataset import EvaluationDataset
from sci_graphrag.evaluation.metrics import QuestionRetrievalResult
from sci_graphrag.evaluation.report import build_report
from sci_graphrag.evaluation.visualization import (
    plot_chunking_comparison,
    plot_generation_comparison,
    plot_retrieval_metrics,
)
from sci_graphrag.retrieval import EvaluationQuestion


def _result(strategy: str, article_id: str = "pmid:1") -> QuestionRetrievalResult:
    return QuestionRetrievalResult(
        article_id=article_id,
        question="Does it work?",
        strategy=strategy,
        mode="vector_only",
        retrieved_chunk_ids=(f"{article_id.split(':')[1]}:{strategy}:0000",),
        retrieved_article_ids=(article_id,),
        target_rank=1,
        recall_at_k={5: 1.0, 10: 1.0},
        reciprocal_rank=1.0,
    )


def _dataset() -> EvaluationDataset:
    return EvaluationDataset(
        questions=(EvaluationQuestion(article_id="pmid:1", question="Does it work?"),),
        references={"pmid:1": "A reference answer."},
        manifest={"sampled_count": 1},
    )


def _report(*, generation_evaluated: bool = False) -> dict:
    generation = {
        "evaluated": generation_evaluated,
        "prediction_count": 1 if generation_evaluated else 0,
        "reason": None if generation_evaluated else "not requested",
        "rouge_l": None,
        "bertscore": None,
        "per_prediction": (
            [
                {
                    "article_id": "pmid:1",
                    "mode": "vector_only",
                    "rouge_l": 0.5,
                    "bertscore_f1": 0.8,
                }
            ]
            if generation_evaluated
            else []
        ),
    }
    return build_report(
        _dataset(),
        {
            "fixed": (_result("fixed"),),
            "sentence": (_result("sentence"),),
            "semantic": (_result("semantic"),),
        },
        {"attempted": False, "available": False},
        generation,
        seed=42,
        top_k=10,
        k_values=[5, 10],
    )


def test_retrieval_and_chunking_charts_are_written(tmp_path) -> None:
    report = _report()
    retrieval_path = plot_retrieval_metrics(report, tmp_path / "retrieval.png")
    chunking_path = plot_chunking_comparison(report, tmp_path / "chunking.png")
    assert retrieval_path is not None and retrieval_path.stat().st_size > 0
    assert chunking_path is not None and chunking_path.stat().st_size > 0


def test_generation_chart_is_suppressed_without_actual_answers(tmp_path) -> None:
    assert plot_generation_comparison(_report(), tmp_path / "generation.png") is None
    assert not (tmp_path / "generation.png").exists()


def test_generation_chart_is_written_when_metrics_exist(tmp_path) -> None:
    path = plot_generation_comparison(_report(generation_evaluated=True), tmp_path / "g.png")
    assert path is not None and path.stat().st_size > 0
