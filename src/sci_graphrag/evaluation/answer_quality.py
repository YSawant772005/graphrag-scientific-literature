"""Scientific answer-quality and query-decomposition evaluation framework.

Evaluates claim-level evidence support, contradiction rates, unsupported-claim rates,
abstention accuracy, citation provenance, latency, cost, and decomposition deltas without
ever exposing reference answers to retrieval or generation.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from sci_graphrag.generation.answer import GeneratedAnswer
from sci_graphrag.generation.verification import AnswerClaim, verify_claims

QuestionCategory = Literal[
    "answerable",
    "insufficient_evidence",
    "conflicting_findings",
    "quantitative",
    "causality_association",
    "multi_article",
]

ALLOWED_CATEGORIES: frozenset[str] = frozenset(
    {
        "answerable",
        "insufficient_evidence",
        "conflicting_findings",
        "quantitative",
        "causality_association",
        "multi_article",
    }
)


@dataclass(frozen=True)
class ScientificEvalCase:
    """One controlled evaluation question with category and expected abstention flag."""

    case_id: str
    question: str
    category: QuestionCategory
    expect_abstention: bool = False
    target_article_id: str | None = None
    required_concepts: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnswerQualityRecord:
    """Evaluated metrics for one generated answer over retrieved evidence."""

    case_id: str
    category: QuestionCategory
    expect_abstention: bool
    abstained: bool
    abstention_correct: bool | None
    total_claims: int
    supported_claims: int
    contradicted_claims: int
    not_established_claims: int
    citation_count: int
    valid_citation_count: int
    citation_provenance_rate: float | None
    claim_support_rate: float | None
    contradiction_rate: float | None
    unsupported_claim_rate: float | None
    concept_coverage: float | None
    latency_seconds: float
    estimated_cost_usd: float


@dataclass(frozen=True)
class DecompositionComparisonRecord:
    """Paired original-query vs original-plus-decomposed retrieval comparison."""

    case_id: str
    question: str
    decomposition_used: bool
    subquestion_count: int
    baseline_chunk_ids: tuple[str, ...]
    decomposed_chunk_ids: tuple[str, ...]
    added_chunk_ids: tuple[str, ...]
    added_article_count: int
    baseline_target_rank: int | None
    decomposed_target_rank: int | None
    baseline_latency_seconds: float
    decomposed_latency_seconds: float


def evaluate_answer_quality(
    case: ScientificEvalCase,
    answer: GeneratedAnswer,
    retrieved_evidence: Sequence[Any],
    *,
    latency_seconds: float = 0.0,
    estimated_cost_usd: float = 0.0,
) -> AnswerQualityRecord:
    """Score one generated answer on claim support, provenance, and abstention."""
    evidence_ids = {item.chunk_id for item in retrieved_evidence}
    claims = answer.claims
    if answer.verification_summary is not None:
        summary = answer.verification_summary
    elif claims:
        summary = verify_claims(claims, retrieved_evidence)
    else:
        summary = None

    total_claims = len(summary.claims) if summary is not None else 0
    supported = summary.supported_count if summary is not None else 0
    contradicted = summary.contradicted_count if summary is not None else 0
    not_established = summary.not_established_count if summary is not None else 0

    all_cited_ids: list[str] = [c.chunk_id for c in answer.citations]
    for claim in claims:
        for cid in claim.supporting_chunk_ids:
            if cid not in all_cited_ids:
                all_cited_ids.append(cid)

    citation_count = len(all_cited_ids)
    valid_citations = sum(1 for cid in all_cited_ids if cid in evidence_ids)
    abstained = not answer.sufficient_evidence or (total_claims > 0 and supported == 0)

    abstention_correct: bool | None = None
    if case.expect_abstention:
        abstention_correct = abstained
    elif case.category == "answerable":
        abstention_correct = not abstained and supported > 0

    concept_coverage: float | None = None
    if case.required_concepts:
        text_lower = answer.answer.casefold()
        matched = sum(1 for concept in case.required_concepts if concept.casefold() in text_lower)
        concept_coverage = matched / len(case.required_concepts)

    return AnswerQualityRecord(
        case_id=case.case_id,
        category=case.category,
        expect_abstention=case.expect_abstention,
        abstained=abstained,
        abstention_correct=abstention_correct,
        total_claims=total_claims,
        supported_claims=supported,
        contradicted_claims=contradicted,
        not_established_claims=not_established,
        citation_count=citation_count,
        valid_citation_count=valid_citations,
        citation_provenance_rate=(valid_citations / citation_count if citation_count else None),
        claim_support_rate=(supported / total_claims if total_claims else None),
        contradiction_rate=(contradicted / total_claims if total_claims else None),
        unsupported_claim_rate=(not_established / total_claims if total_claims else None),
        concept_coverage=concept_coverage,
        latency_seconds=float(latency_seconds),
        estimated_cost_usd=float(estimated_cost_usd),
    )


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def aggregate_answer_quality(records: Sequence[AnswerQualityRecord]) -> dict[str, Any]:
    """Compute aggregate scientific answer-quality metrics across cases."""
    total_claims = sum(r.total_claims for r in records)
    total_supported = sum(r.supported_claims for r in records)
    total_contradicted = sum(r.contradicted_claims for r in records)
    total_not_established = sum(r.not_established_claims for r in records)
    total_citations = sum(r.citation_count for r in records)
    total_valid_citations = sum(r.valid_citation_count for r in records)

    abstention_checks = [r.abstention_correct for r in records if r.abstention_correct is not None]
    insufficient_cases = [r for r in records if r.expect_abstention]
    concept_scores = [r.concept_coverage for r in records if r.concept_coverage is not None]

    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted({r.category for r in records}):
        subset = [r for r in records if r.category == category]
        cat_claims = sum(r.total_claims for r in subset)
        by_category[category] = {
            "count": len(subset),
            "abstention_rate": sum(1 for r in subset if r.abstained) / len(subset),
            "claim_support_rate": (
                sum(r.supported_claims for r in subset) / cat_claims if cat_claims else None
            ),
            "contradiction_rate": (
                sum(r.contradicted_claims for r in subset) / cat_claims if cat_claims else None
            ),
        }

    return {
        "case_count": len(records),
        "total_claims": total_claims,
        "supported_claims": total_supported,
        "contradicted_claims": total_contradicted,
        "not_established_claims": total_not_established,
        "citation_provenance_rate": (
            total_valid_citations / total_citations if total_citations else None
        ),
        "claim_support_rate": (total_supported / total_claims if total_claims else None),
        "contradiction_rate": (total_contradicted / total_claims if total_claims else None),
        "unsupported_claim_rate": (total_not_established / total_claims if total_claims else None),
        "insufficient_evidence_abstention_accuracy": (
            sum(1 for r in insufficient_cases if r.abstained) / len(insufficient_cases)
            if insufficient_cases
            else None
        ),
        "overall_abstention_accuracy": (
            sum(1 for flag in abstention_checks if flag) / len(abstention_checks)
            if abstention_checks
            else None
        ),
        "mean_concept_coverage": _mean(concept_scores),
        "mean_latency_seconds": _mean([r.latency_seconds for r in records]),
        "total_estimated_cost_usd": sum(r.estimated_cost_usd for r in records),
        "by_category": by_category,
    }


def _target_rank(chunks: Sequence[Any], target_article_id: str | None) -> int | None:
    if not target_article_id:
        return None
    seen_articles: list[str] = []
    for chunk in chunks:
        if chunk.article_id not in seen_articles:
            seen_articles.append(chunk.article_id)
    try:
        return seen_articles.index(target_article_id) + 1
    except ValueError:
        return None


def compare_decomposition_retrieval(
    case: ScientificEvalCase,
    baseline_chunks: Sequence[Any],
    decomposed_chunks: Sequence[Any],
    *,
    decomposition_used: bool,
    subquestion_count: int,
    baseline_latency_seconds: float,
    decomposed_latency_seconds: float,
) -> DecompositionComparisonRecord:
    """Compare original-query retrieval against original-plus-decomposed retrieval."""
    baseline_ids = tuple(chunk.chunk_id for chunk in baseline_chunks)
    decomposed_ids = tuple(chunk.chunk_id for chunk in decomposed_chunks)
    baseline_set = set(baseline_ids)
    added_ids = tuple(cid for cid in decomposed_ids if cid not in baseline_set)

    baseline_articles = {chunk.article_id for chunk in baseline_chunks}
    added_articles = {
        chunk.article_id for chunk in decomposed_chunks if chunk.article_id not in baseline_articles
    }

    return DecompositionComparisonRecord(
        case_id=case.case_id,
        question=case.question,
        decomposition_used=decomposition_used,
        subquestion_count=subquestion_count,
        baseline_chunk_ids=baseline_ids,
        decomposed_chunk_ids=decomposed_ids,
        added_chunk_ids=added_ids,
        added_article_count=len(added_articles),
        baseline_target_rank=_target_rank(baseline_chunks, case.target_article_id),
        decomposed_target_rank=_target_rank(decomposed_chunks, case.target_article_id),
        baseline_latency_seconds=float(baseline_latency_seconds),
        decomposed_latency_seconds=float(decomposed_latency_seconds),
    )


def aggregate_decomposition_comparison(
    records: Sequence[DecompositionComparisonRecord],
) -> dict[str, Any]:
    """Summarize whether query decomposition helped, added noise, or added latency."""
    if not records:
        return {"case_count": 0}
    used_count = sum(1 for r in records if r.decomposition_used)
    improved = 0
    degraded = 0
    unchanged = 0
    for r in records:
        if r.baseline_target_rank is None and r.decomposed_target_rank is not None:
            improved += 1
        elif r.baseline_target_rank is not None and r.decomposed_target_rank is None:
            degraded += 1
        elif (
            r.baseline_target_rank is not None
            and r.decomposed_target_rank is not None
            and r.decomposed_target_rank < r.baseline_target_rank
        ):
            improved += 1
        elif (
            r.baseline_target_rank is not None
            and r.decomposed_target_rank is not None
            and r.decomposed_target_rank > r.baseline_target_rank
        ):
            degraded += 1
        else:
            unchanged += 1

    return {
        "case_count": len(records),
        "decomposition_used_count": used_count,
        "decomposition_rate": used_count / len(records),
        "mean_subquestions_when_used": _mean(
            [float(r.subquestion_count) for r in records if r.decomposition_used]
        ),
        "mean_added_chunks": _mean([float(len(r.added_chunk_ids)) for r in records]),
        "mean_added_articles": _mean([float(r.added_article_count) for r in records]),
        "target_rank_improved": improved,
        "target_rank_degraded": degraded,
        "target_rank_unchanged": unchanged,
        "mean_baseline_latency_seconds": _mean([r.baseline_latency_seconds for r in records]),
        "mean_decomposed_latency_seconds": _mean([r.decomposed_latency_seconds for r in records]),
    }


def export_human_annotation_template(
    items: Sequence[tuple[ScientificEvalCase, Sequence[AnswerClaim], Mapping[str, str]]],
    output_path: Path,
) -> Path:
    """Write a claim-level human review worksheet (CSV) without reference-answer leakage."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "category",
        "question",
        "claim_index",
        "claim_text",
        "cited_chunk_ids",
        "cited_passages",
        "automated_status",
        "automated_explanation",
        "human_label_SUPPORTED_CONTRADICTED_NOT_ESTABLISHED",
        "human_contradicting_chunk_ids",
        "reviewer_notes",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for case, claims, passages_by_id in items:
            for idx, claim in enumerate(claims, start=1):
                passages = " || ".join(
                    f"[{cid}] {passages_by_id.get(cid, '')}" for cid in claim.supporting_chunk_ids
                )
                writer.writerow(
                    {
                        "case_id": case.case_id,
                        "category": case.category,
                        "question": case.question,
                        "claim_index": idx,
                        "claim_text": claim.claim_text,
                        "cited_chunk_ids": ";".join(claim.supporting_chunk_ids),
                        "cited_passages": passages,
                        "automated_status": claim.verification_status,
                        "automated_explanation": claim.explanation,
                        "human_label_SUPPORTED_CONTRADICTED_NOT_ESTABLISHED": "",
                        "human_contradicting_chunk_ids": "",
                        "reviewer_notes": "",
                    }
                )
    return output_path


def build_default_scientific_benchmark() -> tuple[ScientificEvalCase, ...]:
    """Deterministic multi-category evaluation suite covering all Priority 3 scenarios."""
    return (
        ScientificEvalCase(
            case_id="eval-answerable-1",
            question="Are vitamin D levels associated with cardiovascular health outcomes?",
            category="answerable",
            expect_abstention=False,
        ),
        ScientificEvalCase(
            case_id="eval-insufficient-1",
            question=(
                "What is the exact 10-year survival rate of patients receiving CRISPR gene "
                "editing for rare congenital retinal dystrophy?"
            ),
            category="insufficient_evidence",
            expect_abstention=True,
        ),
        ScientificEvalCase(
            case_id="eval-conflicting-1",
            question=(
                "Do observational and randomized studies show conflicting findings on "
                "antioxidant or vitamin supplementation for cardiovascular prevention?"
            ),
            category="conflicting_findings",
            expect_abstention=False,
        ),
        ScientificEvalCase(
            case_id="eval-quantitative-1",
            question=(
                "What quantitative reductions in LDL cholesterol or events are "
                "reported with statin therapy?"
            ),
            category="quantitative",
            expect_abstention=False,
        ),
        ScientificEvalCase(
            case_id="eval-causality-1",
            question=(
                "Does short sleep duration cause hypertension or show an observational association?"
            ),
            category="causality_association",
            expect_abstention=False,
        ),
        ScientificEvalCase(
            case_id="eval-multi-article-1",
            question=(
                "How do exercise training and pharmacological interventions compare for "
                "improving glycaemic control and cardiovascular risk in type 2 diabetes?"
            ),
            category="multi_article",
            expect_abstention=False,
        ),
    )


def save_answer_quality_report(
    quality_records: Sequence[AnswerQualityRecord],
    decomposition_records: Sequence[DecompositionComparisonRecord],
    output_path: Path,
) -> Path:
    """Write a complete JSON answer-quality and decomposition evaluation report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "answer_quality": aggregate_answer_quality(quality_records),
        "decomposition_comparison": aggregate_decomposition_comparison(decomposition_records),
        "per_case_quality": [asdict(record) for record in quality_records],
        "per_case_decomposition": [asdict(record) for record in decomposition_records],
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


__all__ = [
    "ALLOWED_CATEGORIES",
    "AnswerQualityRecord",
    "DecompositionComparisonRecord",
    "QuestionCategory",
    "ScientificEvalCase",
    "aggregate_answer_quality",
    "aggregate_decomposition_comparison",
    "build_default_scientific_benchmark",
    "compare_decomposition_retrieval",
    "evaluate_answer_quality",
    "export_human_annotation_template",
    "save_answer_quality_report",
]
