"""Tests for report assembly, writing, and reference-leakage detection."""

from __future__ import annotations

import json

from sci_graphrag.evaluation.dataset import EvaluationDataset
from sci_graphrag.evaluation.metrics import QuestionRetrievalResult
from sci_graphrag.evaluation.report import (
    build_report,
    detect_reference_leakage,
    write_dataset_artifact,
    write_evaluation_report,
)
from sci_graphrag.retrieval import EvaluationQuestion

REFERENCE = "The intervention significantly reduced blood pressure in adults."


def _dataset() -> EvaluationDataset:
    question = EvaluationQuestion(article_id="pmid:1", question="Does it work?")
    return EvaluationDataset(
        questions=(question,),
        references={"pmid:1": REFERENCE},
        manifest={
            "sampled_count": 1,
            "eligible_count": 1,
            "excluded_count": 0,
            "excluded_by_reason": {},
            "exclusions": [],
        },
    )


def _result() -> QuestionRetrievalResult:
    return QuestionRetrievalResult(
        article_id="pmid:1",
        question="Does it work?",
        strategy="semantic",
        mode="vector_only",
        retrieved_chunk_ids=("1:semantic:0000",),
        retrieved_article_ids=("pmid:1",),
        target_rank=1,
        recall_at_k={5: 1.0, 10: 1.0},
        reciprocal_rank=1.0,
    )


def test_build_report_keeps_references_out_of_retrieval_sections() -> None:
    report = build_report(
        _dataset(),
        {"semantic": (_result(),)},
        {"attempted": True, "available": False, "error": "Neo4j unavailable"},
        {
            "evaluated": False,
            "prediction_count": 0,
            "reason": "No generated answers were supplied.",
            "rouge_l": None,
            "bertscore": None,
            "per_prediction": [],
        },
        seed=42,
        top_k=10,
        k_values=[5, 10],
    )
    assert report["retrieval"]["strategies"]["semantic"]["vector_only"]["recall_at_5"] == 1.0
    assert report["retrieval"]["neo4j"]["available"] is False
    assert report["retrieval"]["neo4j"]["error"] == "Neo4j unavailable"
    assert REFERENCE not in json.dumps(report["retrieval"])
    assert REFERENCE not in json.dumps(report["per_question"])
    assert report["generation"]["evaluated"] is False


def test_detect_reference_leakage_finds_exact_reference_text() -> None:
    assert detect_reference_leakage({"clean": "no answers here"}, {"pmid:1": REFERENCE}) == ()
    leaked = detect_reference_leakage(
        {"answer": f"Generated: {REFERENCE}"},
        {"pmid:1": REFERENCE},
    )
    assert leaked == ("pmid:1",)


def test_write_dataset_artifact_marks_rows_evaluation_only(tmp_path) -> None:
    path = tmp_path / "dataset.jsonl"
    count = write_dataset_artifact(_dataset(), path)
    assert count == 1
    row = json.loads(path.read_text(encoding="utf-8").strip())
    assert row == {
        "article_id": "pmid:1",
        "pmid": 1,
        "question": "Does it work?",
        "reference_answer": REFERENCE,
        "evaluation_only": True,
    }


def test_write_evaluation_report_writes_json_and_jsonl(tmp_path) -> None:
    report = build_report(
        _dataset(),
        {"semantic": (_result(),)},
        {"attempted": False, "available": False},
        {"evaluated": False, "reason": "not requested", "per_prediction": []},
        seed=42,
        top_k=10,
        k_values=[5, 10],
    )
    output = tmp_path / "report.json"
    per_question = tmp_path / "per_question.jsonl"
    write_evaluation_report(
        report,
        output_path=output,
        per_question_path=per_question,
    )
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["phase"] == 4
    rows = per_question.read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 1
    assert json.loads(rows[0])["article_id"] == "pmid:1"
