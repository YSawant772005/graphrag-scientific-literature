"""Tests for ROUGE-L, BERTScore, and missing-generation handling."""

from __future__ import annotations

import json

import pytest

from sci_graphrag.evaluation.generation import (
    GenerationMetricError,
    GenerationPrediction,
    evaluate_bertscore,
    evaluate_generation,
    evaluate_rouge_l,
    load_generation_predictions,
    rouge_l_score,
)
from sci_graphrag.io import write_jsonl

REFERENCE = "The intervention significantly reduced blood pressure in adults."


def _prediction(
    answer: str | None,
    *,
    article_id: str = "pmid:1",
    mode: str = "vector_only",
) -> GenerationPrediction:
    return GenerationPrediction(
        article_id=article_id,
        question="Does the intervention work?",
        mode=mode,
        answer=answer,
        provider="test",
        model="fixture-model",
    )


def test_rouge_l_exact_partial_and_missing() -> None:
    assert rouge_l_score(REFERENCE, REFERENCE) == pytest.approx(1.0)
    assert rouge_l_score("zzzz yyyy", REFERENCE) == pytest.approx(0.0)
    partial = rouge_l_score("The intervention reduced blood pressure.", REFERENCE)
    assert partial is not None and 0.0 < partial < 1.0
    assert rouge_l_score(None, REFERENCE) is None
    assert rouge_l_score("   ", REFERENCE) is None
    assert rouge_l_score(REFERENCE, None) is None


def test_evaluate_rouge_l_counts_missing_answers() -> None:
    predictions = [
        _prediction(REFERENCE),
        _prediction(None, article_id="pmid:2"),
        _prediction("", article_id="pmid:3"),
    ]
    report = evaluate_rouge_l(predictions, {"pmid:1": REFERENCE, "pmid:2": REFERENCE})
    assert report["available"] == 1
    assert report["missing"] == 2
    assert report["mean"] == pytest.approx(1.0)
    assert report["per_prediction"][1]["missing_reason"] == "missing_generated_answer"
    assert report["per_prediction"][2]["missing_reason"] == "missing_generated_answer"


def test_bertscore_uses_injected_scorer_and_skips_missing_pairs() -> None:
    calls: list[tuple[list[str], list[str]]] = []

    def fake_scorer(candidates, references, *, model_type, batch_size):
        calls.append((list(candidates), list(references)))
        return [0.9, 0.7]

    predictions = [
        _prediction("answer one"),
        _prediction("answer two", article_id="pmid:2"),
        _prediction(None, article_id="pmid:3"),
    ]
    report = evaluate_bertscore(
        predictions,
        {"pmid:1": REFERENCE, "pmid:2": REFERENCE, "pmid:3": REFERENCE},
        model_type="fixture-model",
        score_fn=fake_scorer,
    )
    assert calls == [(["answer one", "answer two"], [REFERENCE, REFERENCE])]
    assert report["status"] == "ok"
    assert report["available"] == 2
    assert report["missing"] == 1
    assert report["mean"] == pytest.approx(0.8)
    assert report["per_prediction"][2]["missing_reason"] == "missing_generated_answer"


def test_bertscore_without_available_pairs_does_not_call_scorer() -> None:
    def failing_scorer(*args, **kwargs):
        raise AssertionError("scorer must not be called")

    report = evaluate_bertscore(
        [_prediction(None)],
        {"pmid:1": REFERENCE},
        model_type="fixture-model",
        score_fn=failing_scorer,
    )
    assert report["status"] == "no_available_predictions"
    assert report["mean"] is None


def test_bertscore_scorer_failure_is_explicit() -> None:
    def failing_scorer(*args, **kwargs):
        raise RuntimeError("model unavailable")

    with pytest.raises(GenerationMetricError, match="model unavailable"):
        evaluate_bertscore(
            [_prediction("answer")],
            {"pmid:1": REFERENCE},
            model_type="fixture-model",
            score_fn=failing_scorer,
        )


def test_evaluate_generation_without_predictions_is_not_fabricated() -> None:
    report = evaluate_generation([], {}, bert_model="fixture-model")
    assert report["evaluated"] is False
    assert report["prediction_count"] == 0
    assert report["rouge_l"] is None
    assert report["bertscore"] is None


def test_evaluate_generation_combines_metrics_without_reference_text() -> None:
    predictions = [_prediction("The intervention reduced blood pressure.")]

    def fake_scorer(candidates, references, *, model_type, batch_size):
        return [0.75]

    report = evaluate_generation(
        predictions,
        {"pmid:1": REFERENCE},
        bert_model="fixture-model",
        bertscore_score_fn=fake_scorer,
    )
    assert report["evaluated"] is True
    assert report["rouge_l"]["available"] == 1
    assert report["bertscore"]["mean"] == pytest.approx(0.75)
    assert report["per_prediction"][0]["bertscore_f1"] == pytest.approx(0.75)
    assert report["configuration"]["bert_score_model"] == "fixture-model"
    assert report["configuration"]["providers"] == ["test"]
    assert report["configuration"]["models"] == ["fixture-model"]
    assert REFERENCE not in json.dumps(report)


def test_evaluate_generation_can_skip_bertscore() -> None:
    report = evaluate_generation(
        [_prediction(REFERENCE)],
        {"pmid:1": REFERENCE},
        bert_model="fixture-model",
        include_bertscore=False,
    )
    assert report["evaluated"] is True
    assert report["bertscore"]["status"] == "skipped"
    assert report["rouge_l"]["mean"] == pytest.approx(1.0)


def test_evaluate_generation_records_bertscore_failure_but_keeps_rouge() -> None:
    def failing_scorer(*args, **kwargs):
        raise RuntimeError("download failed")

    report = evaluate_generation(
        [_prediction(REFERENCE)],
        {"pmid:1": REFERENCE},
        bert_model="fixture-model",
        bertscore_score_fn=failing_scorer,
    )
    assert report["evaluated"] is True
    assert report["rouge_l"]["mean"] == pytest.approx(1.0)
    assert report["bertscore"]["status"] == "failed"
    assert "download failed" in report["bertscore"]["error"]


def test_load_generation_predictions_handles_missing_answers_and_duplicates(tmp_path) -> None:
    path = tmp_path / "predictions.jsonl"
    write_jsonl(
        path,
        [
            {
                "article_id": "pmid:1",
                "question": "Question?",
                "mode": "vector_only",
                "answer": "   ",
            }
        ],
    )
    predictions = load_generation_predictions(path)
    assert predictions[0].answer is None

    write_jsonl(
        path,
        [
            {"article_id": "pmid:1", "question": "Question?", "mode": "vector_only"},
            {"article_id": "pmid:1", "question": "Question?", "mode": "vector_only"},
        ],
    )
    with pytest.raises(ValueError, match="Duplicate prediction"):
        load_generation_predictions(path)
