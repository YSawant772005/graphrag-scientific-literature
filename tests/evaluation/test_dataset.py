"""Tests for deterministic dataset preparation, filtering, and leakage isolation."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import pytest

from sci_graphrag.evaluation.dataset import prepare_evaluation_dataset


class GuardedRecord(Mapping[str, Any]):
    """A PubMedQA row that fails if evaluation-only context fields are read."""

    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values

    def __getitem__(self, key: str) -> Any:
        if key in {"context", "final_decision"}:
            raise AssertionError(f"Evaluation-only field read: {key}")
        return self.values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.values)

    def __len__(self) -> int:
        return len(self.values)


def _record(
    pmid: int | str,
    question: str = "Does the intervention work?",
    reference: str = "The intervention improved the measured outcome.",
) -> GuardedRecord:
    return GuardedRecord(
        {
            "pubid": pmid,
            "question": question,
            "long_answer": reference,
            "final_decision": "evaluation-only-label",
            "context": {"labels": ["evaluation-only-context"]},
        }
    )


def _articles() -> dict[int, dict[str, Any]]:
    return {
        1: {"pmid": 1, "retraction_flag": False},
        2: {"pmid": 2, "retraction_flag": False},
        3: {"pmid": 3, "retraction_flag": False},
        4: {"pmid": 4, "retraction_flag": False},
        5: {"pmid": 5, "retraction_flag": True},
        6: {"pmid": 6, "retraction_flag": False},
    }


def test_dataset_filters_and_records_every_exclusion_reason() -> None:
    records = [
        _record(1),
        _record(2),
        _record(2),  # duplicate
        _record(99),  # unmatched corpus article
        _record(5),  # retraction-excluded
        _record(6),  # in corpus but not chunkable
        _record(3, question="   "),  # invalid question
        _record(4, reference="  "),  # missing reference
        _record("not-a-pmid"),  # invalid PMID
    ]
    dataset = prepare_evaluation_dataset(
        records,
        chunkable_pmids={1, 2, 3, 4},
        articles_by_pmid=_articles(),
        sample_size=2,
        seed=42,
    )
    assert {question.article_id for question in dataset.questions} == {"pmid:1", "pmid:2"}
    assert dataset.references == {
        "pmid:1": "The intervention improved the measured outcome.",
        "pmid:2": "The intervention improved the measured outcome.",
    }
    assert dataset.manifest["corpus_match_count"] == 6
    assert dataset.manifest["chunkable_match_count"] == 4
    assert dataset.manifest["eligible_count"] == 2
    assert dataset.manifest["sampled_count"] == 2
    assert dataset.manifest["excluded_by_reason"] == {
        "duplicate_pmid": 1,
        "invalid_pmid": 1,
        "invalid_question": 1,
        "missing_reference_answer": 1,
        "not_chunkable": 1,
        "retraction_excluded": 1,
        "unmatched_corpus_article": 1,
    }


def test_dataset_is_reproducible_and_questions_carry_no_reference() -> None:
    records = [_record(pmid) for pmid in range(1, 11)]
    first = prepare_evaluation_dataset(
        records,
        chunkable_pmids=set(range(1, 11)),
        articles_by_pmid={pmid: {"pmid": pmid, "retraction_flag": False} for pmid in range(1, 11)},
        sample_size=4,
        seed=7,
    )
    second = prepare_evaluation_dataset(
        records,
        chunkable_pmids=set(range(1, 11)),
        articles_by_pmid={pmid: {"pmid": pmid, "retraction_flag": False} for pmid in range(1, 11)},
        sample_size=4,
        seed=7,
    )
    assert first.questions == second.questions
    assert first.references == second.references
    assert first.manifest["questions_sha256"] == second.manifest["questions_sha256"]
    for question in first.questions:
        assert not hasattr(question, "reference_answer")
        assert not hasattr(question, "long_answer")
        assert not hasattr(question, "context")


def test_dataset_never_reads_context_or_final_decision() -> None:
    records = [_record(1)]
    dataset = prepare_evaluation_dataset(
        records,
        chunkable_pmids={1},
        articles_by_pmid={1: {"pmid": 1, "retraction_flag": False}},
        sample_size=1,
    )
    assert dataset.questions[0].question == "Does the intervention work?"


def test_dataset_rejects_insufficient_eligible_questions() -> None:
    with pytest.raises(ValueError, match="Need 5 eligible"):
        prepare_evaluation_dataset(
            [_record(1)],
            chunkable_pmids={1},
            articles_by_pmid={1: {"pmid": 1, "retraction_flag": False}},
            sample_size=5,
        )


def test_dataset_rejects_invalid_sampling_parameters() -> None:
    with pytest.raises(ValueError):
        prepare_evaluation_dataset([], set(), {}, sample_size=0)
    with pytest.raises(ValueError):
        prepare_evaluation_dataset([], set(), {}, sample_size=1, seed=True)
