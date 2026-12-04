"""Unit tests for scientific answer-quality and decomposition evaluation."""

from __future__ import annotations

import csv
from dataclasses import dataclass

import pytest

from sci_graphrag.evaluation.answer_quality import (
    ScientificEvalCase,
    aggregate_answer_quality,
    aggregate_decomposition_comparison,
    build_default_scientific_benchmark,
    compare_decomposition_retrieval,
    evaluate_answer_quality,
    export_human_annotation_template,
    save_answer_quality_report,
)
from sci_graphrag.generation import (
    AnswerCitation,
    AnswerClaim,
    GeneratedAnswer,
    verify_claims,
)


@dataclass(frozen=True)
class _Chunk:
    chunk_id: str
    article_id: str
    text: str


def test_answer_quality_tracks_support_contradiction_abstention_and_provenance() -> None:
    evidence = [
        _Chunk(
            "1:semantic:0",
            "pmid:1",
            "Vitamin D deficiency was associated with higher cardiovascular risk.",
        ),
        _Chunk(
            "2:semantic:0",
            "pmid:2",
            "Few physicians estimated healthcare costs accurately.",
        ),
    ]

    supported_claims = [
        AnswerClaim(
            "Vitamin D deficiency was associated with higher cardiovascular risk.",
            ("1:semantic:0",),
        )
    ]
    summary_ok = verify_claims(supported_claims, evidence)
    ans_ok = GeneratedAnswer(
        answer=summary_ok.verified_answer,
        sufficient_evidence=True,
        citations=(AnswerCitation("pmid:1", "1:semantic:0"),),
        provider="ollama",
        model="test",
        claims=summary_ok.claims,
        verification_summary=summary_ok,
    )

    bad_claims = [
        AnswerClaim(
            "Physicians estimated healthcare costs accurately.",
            ("2:semantic:0",),
        )
    ]
    summary_bad = verify_claims(bad_claims, evidence)
    ans_bad = GeneratedAnswer(
        answer=summary_bad.verified_answer,
        sufficient_evidence=False,
        citations=(),
        provider="ollama",
        model="test",
        claims=summary_bad.claims,
        verification_summary=summary_bad,
    )

    c1 = ScientificEvalCase(
        "c1",
        "Is vitamin D associated with cardiovascular risk?",
        "causality_association",
        required_concepts=("vitamin d", "cardiovascular"),
    )
    c2 = ScientificEvalCase(
        "c2",
        "Do physicians know rare surgical costs in Antarctica?",
        "insufficient_evidence",
        expect_abstention=True,
    )

    r1 = evaluate_answer_quality(c1, ans_ok, evidence, latency_seconds=1.2)
    r2 = evaluate_answer_quality(c2, ans_bad, evidence, latency_seconds=0.8)
    agg = aggregate_answer_quality([r1, r2])

    assert r1.claim_support_rate == pytest.approx(1.0)
    assert r1.concept_coverage == pytest.approx(1.0)
    assert r2.contradiction_rate == pytest.approx(1.0)
    assert r2.abstained is True
    assert r2.abstention_correct is True
    assert agg["total_claims"] == 2
    assert agg["claim_support_rate"] == pytest.approx(0.5)
    assert agg["contradiction_rate"] == pytest.approx(0.5)
    assert agg["insufficient_evidence_abstention_accuracy"] == pytest.approx(1.0)
    assert agg["citation_provenance_rate"] == pytest.approx(1.0)


def test_decomposition_comparison_tracks_added_evidence_and_rank_delta() -> None:
    case = ScientificEvalCase(
        "c3",
        "Complex question",
        "multi_article",
        target_article_id="pmid:2",
    )
    baseline = [_Chunk("1:semantic:0", "pmid:1", "a"), _Chunk("2:semantic:0", "pmid:2", "b")]
    decomposed = [
        _Chunk("2:semantic:0", "pmid:2", "b"),
        _Chunk("1:semantic:0", "pmid:1", "a"),
        _Chunk("3:semantic:0", "pmid:3", "c"),
    ]

    rec = compare_decomposition_retrieval(
        case,
        baseline,
        decomposed,
        decomposition_used=True,
        subquestion_count=2,
        baseline_latency_seconds=0.2,
        decomposed_latency_seconds=0.9,
    )
    agg = aggregate_decomposition_comparison([rec])

    assert rec.added_chunk_ids == ("3:semantic:0",)
    assert rec.added_article_count == 1
    assert rec.baseline_target_rank == 2
    assert rec.decomposed_target_rank == 1
    assert agg["target_rank_improved"] == 1
    assert agg["mean_added_chunks"] == pytest.approx(1.0)


def test_export_human_annotation_and_benchmark_categories(tmp_path) -> None:
    benchmark = build_default_scientific_benchmark()
    categories = {case.category for case in benchmark}
    assert categories == {
        "answerable",
        "insufficient_evidence",
        "conflicting_findings",
        "quantitative",
        "causality_association",
        "multi_article",
    }

    csv_path = tmp_path / "annotations.csv"
    claims = [AnswerClaim("Claim one.", ("1:semantic:0",), "SUPPORTED", (), "Consistent.")]
    export_human_annotation_template(
        [(benchmark[0], claims, {"1:semantic:0": "Evidence text."})],
        csv_path,
    )
    with csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["automated_status"] == "SUPPORTED"
    assert rows[0]["human_label_SUPPORTED_CONTRADICTED_NOT_ESTABLISHED"] == ""

    report_path = tmp_path / "report.json"
    save_answer_quality_report([], [], report_path)
    assert report_path.is_file()
