"""Unit tests for PubMedQA evaluation-row normalization."""

from __future__ import annotations

from pathlib import Path

import pytest

from sci_graphrag.ingestion.models import PubMedQARecord
from sci_graphrag.ingestion.pubmedqa import normalize_pubmedqa_row, write_pubmedqa_artifacts
from sci_graphrag.io import read_jsonl


def test_normalize_pubmedqa_row_preserves_eval_fields() -> None:
    row = {
        "pubid": 21645374,
        "question": "Do mitochondria matter?",
        "long_answer": "Yes, they do.",
        "final_decision": "yes",
        "context": {
            "contexts": ["A context sentence."],
            "labels": ["SUPPORT"],
            "meshes": ["Mitochondria"],
        },
    }

    record = normalize_pubmedqa_row(row)

    assert record.pubid == 21645374
    assert record.question == "Do mitochondria matter?"
    assert record.long_answer == "Yes, they do."
    assert record.final_decision == "yes"
    assert record.context["meshes"] == ["Mitochondria"]
    assert record.to_eval_dict()["pubid"] == 21645374


def test_normalize_pubmedqa_row_rejects_non_mapping_context() -> None:
    row = {
        "pubid": 1,
        "question": "q",
        "long_answer": "a",
        "final_decision": "yes",
        "context": "not-a-mapping",
    }

    with pytest.raises(ValueError, match="context must be a mapping"):
        normalize_pubmedqa_row(row)


def test_write_pubmedqa_artifacts_keeps_eval_fields_separate(tmp_path: Path) -> None:
    rows = [
        {
            "pubid": 1,
            "question": "Question?",
            "long_answer": "Long answer.",
            "final_decision": "yes",
            "context": {"contexts": ["context"]},
        }
    ]
    records = [normalize_pubmedqa_row(rows[0])]
    raw_path = tmp_path / "raw" / "pubmedqa.jsonl"
    eval_path = tmp_path / "evaluation" / "pubmedqa_eval.jsonl"

    write_pubmedqa_artifacts(rows, records, raw_path=raw_path, eval_path=eval_path)

    raw_rows = list(read_jsonl(raw_path))
    eval_rows = list(read_jsonl(eval_path))
    assert raw_rows == rows
    assert eval_rows == [
        {
            "context": {"contexts": ["context"]},
            "final_decision": "yes",
            "long_answer": "Long answer.",
            "pubid": 1,
            "question": "Question?",
        }
    ]


def test_eval_record_does_not_include_retrieval_text_fields() -> None:
    record = PubMedQARecord(
        pubid=1,
        question="Question?",
        long_answer="Long answer.",
        final_decision="yes",
        context={},
    )

    assert set(record.to_eval_dict()) == {
        "pubid",
        "question",
        "long_answer",
        "final_decision",
        "context",
    }
