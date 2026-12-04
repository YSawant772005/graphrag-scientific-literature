"""Run a small reproducible live-generation check on retrieved corpus evidence."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.generation_service import (
    GenerationService,
    check_provider_availability,
    provider_model,
)
from app.services.graph_service import GraphService, GraphServiceError
from app.services.query_decomposition import (
    ProviderBackedQueryDecomposer,
    QueryDecompositionError,
    QueryDecompositionResult,
    QueryDecompositionUnavailable,
)
from app.services.retrieval_service import (
    RetrievalOptions,
    RetrievalOutcome,
    RetrievalService,
    merge_retrieval_outcomes,
)
from app.services.runtime import AppRuntime, create_runtime, probe_neo4j
from app.utils.formatting import article_titles_from_subgraph, build_citation_summary
from sci_graphrag.config import Settings, get_settings
from sci_graphrag.generation import GenerationError
from sci_graphrag.graph.neo4j import Neo4jConnectionError

QUESTION_SAMPLE_ARTICLE_IDS = (
    "pmid:25986020",
    "pmid:15000338",
    "pmid:22411435",
)


def load_evaluation_questions(
    settings: Settings,
    *,
    article_ids: tuple[str, ...] = QUESTION_SAMPLE_ARTICLE_IDS,
) -> tuple[tuple[str, str], ...]:
    """Load a controlled question-only sample from the Phase 4 evaluation artifact."""
    if not article_ids or len(set(article_ids)) != len(article_ids):
        raise ValueError("article_ids must contain distinct evaluation Article IDs.")
    evaluation_dir = settings.paths.evaluation_dir
    if evaluation_dir is None:
        raise ValueError("The evaluation artifact directory is not configured.")
    dataset_path = evaluation_dir / "phase4_eval_dataset.jsonl"
    records: dict[str, str] = {}
    with dataset_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"The evaluation dataset contains invalid JSON on line {line_number}."
                ) from exc
            article_id = record.get("article_id") if isinstance(record, dict) else None
            question = record.get("question") if isinstance(record, dict) else None
            if not isinstance(article_id, str) or not article_id.strip():
                raise ValueError(f"The evaluation dataset has no article_id on line {line_number}.")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"The evaluation dataset has no question on line {line_number}.")
            article_id = article_id.strip()
            if article_id in article_ids:
                records[article_id] = question.strip()
            del record

    missing_ids = [article_id for article_id in article_ids if article_id not in records]
    if missing_ids:
        raise ValueError(
            "The Phase 4 evaluation dataset is missing one or more requested Article IDs."
        )
    return tuple((article_id, records[article_id]) for article_id in article_ids)


@dataclass(frozen=True)
class QuestionReport:
    article_id: str
    question: str
    decomposition_used: bool
    subquestions: tuple[str, ...]
    decomposition_error: str | None
    decomposition_seconds: float
    retrieved_chunk_count: int
    retrieved_chunk_ids: tuple[str, ...]
    retrieval_seconds: float
    metadata_warning: str | None
    generation_attempted: bool
    generation_seconds: float | None
    answer: str | None
    sufficient_evidence: bool | None
    failure: str | None
    citation_count: int
    verified_citation_count: int
    citation_validity: float | None
    evidence_coverage: float | None
    evidence_support_assessment: str
    unsupported_or_potentially_fabricated_claims: int | None
    supported_claim_count: int
    contradicted_claim_count: int
    not_established_claim_count: int
    provider: str
    model: str
    citations: tuple[dict[str, Any], ...]


def _decompose_and_retrieve(
    question: str,
    retrieval_service: RetrievalService,
    options: RetrievalOptions,
    settings: Settings,
) -> tuple[RetrievalOutcome, QueryDecompositionResult | None, str | None, float]:
    """Run provider-backed decomposition, then merge original and subquestion results."""
    decomposition: QueryDecompositionResult | None = None
    decomposition_error = None
    started = time.perf_counter()
    try:
        decomposition = ProviderBackedQueryDecomposer(settings).decompose(question)
    except (
        GenerationError,
        QueryDecompositionError,
        QueryDecompositionUnavailable,
    ) as exc:
        decomposition_error = str(exc)
    decomposition_seconds = time.perf_counter() - started

    queries = [question]
    if decomposition is not None and decomposition.used:
        queries.extend(decomposition.subquestions)
    outcomes = [retrieval_service.search(query, options) for query in queries]
    retrieval = merge_retrieval_outcomes(
        outcomes,
        original_query=question,
        options=options,
    )
    return retrieval, decomposition, decomposition_error, decomposition_seconds


def _report_question(
    article_id: str,
    question: str,
    retrieval: RetrievalOutcome,
    runtime: AppRuntime,
    settings: Settings,
    *,
    decomposition: QueryDecompositionResult | None,
    decomposition_error: str | None,
    decomposition_seconds: float,
) -> QuestionReport:
    decomposition_used = bool(decomposition and decomposition.used)
    subquestions = decomposition.subquestions if decomposition_used and decomposition else ()

    if not retrieval.chunks:
        return QuestionReport(
            article_id=article_id,
            question=question,
            decomposition_used=decomposition_used,
            subquestions=subquestions,
            decomposition_error=decomposition_error,
            decomposition_seconds=decomposition_seconds,
            retrieved_chunk_count=0,
            retrieved_chunk_ids=(),
            retrieval_seconds=retrieval.elapsed_seconds,
            metadata_warning=None,
            generation_attempted=False,
            generation_seconds=None,
            answer=None,
            sufficient_evidence=None,
            failure="No retrieved evidence; generation was not attempted.",
            citation_count=0,
            verified_citation_count=0,
            citation_validity=None,
            evidence_coverage=None,
            evidence_support_assessment="not_assessed_no_retrieved_evidence",
            unsupported_or_potentially_fabricated_claims=None,
            supported_claim_count=0,
            contradicted_claim_count=0,
            not_established_claim_count=0,
            provider=settings.llm.provider,
            model=provider_model(settings),
            citations=(),
        )

    titles: dict[str, str] = {}
    metadata_warning = None
    try:
        subgraph = GraphService(runtime.connection).fetch_subgraph(
            [chunk.chunk_id for chunk in retrieval.chunks],
            max_entities=60,
        )
        titles = article_titles_from_subgraph(subgraph)
    except GraphServiceError:
        metadata_warning = (
            "Persisted article titles were unavailable; generation used the retrieved "
            "passages without title metadata."
        )

    started = time.perf_counter()
    outcome = GenerationService(settings).generate(
        question,
        retrieval.chunks,
        article_titles=titles,
    )
    generation_seconds = time.perf_counter() - started
    if outcome.answer is None:
        return QuestionReport(
            article_id=article_id,
            question=question,
            decomposition_used=decomposition_used,
            subquestions=subquestions,
            decomposition_error=decomposition_error,
            decomposition_seconds=decomposition_seconds,
            retrieved_chunk_count=len(retrieval.chunks),
            retrieved_chunk_ids=tuple(chunk.chunk_id for chunk in retrieval.chunks),
            retrieval_seconds=retrieval.elapsed_seconds,
            metadata_warning=metadata_warning,
            generation_attempted=outcome.attempted,
            generation_seconds=generation_seconds,
            answer=None,
            sufficient_evidence=None,
            failure=outcome.message,
            citation_count=0,
            verified_citation_count=0,
            citation_validity=None,
            evidence_coverage=None,
            evidence_support_assessment="not_assessed_generation_failed",
            unsupported_or_potentially_fabricated_claims=None,
            supported_claim_count=0,
            contradicted_claim_count=0,
            not_established_claim_count=0,
            provider=outcome.provider,
            model=outcome.model,
            citations=(),
        )

    summary = build_citation_summary(outcome.answer, retrieval.chunks)
    citation_count = len(summary.views)
    verified_count = len(summary.verified)
    cited_chunks = {view.citation.chunk_id for view in summary.verified}
    citations = tuple(
        {
            "article_id": view.citation.article_id,
            "article_title": view.citation.article_title,
            "chunk_id": view.citation.chunk_id,
            "verified": view.verified,
            "source_text": view.chunk.text if view.chunk is not None else None,
        }
        for view in summary.views
    )
    summary_ver = outcome.answer.verification_summary
    supported_claims = summary_ver.supported_count if summary_ver is not None else 0
    contradicted_claims = summary_ver.contradicted_count if summary_ver is not None else 0
    not_established_claims = summary_ver.not_established_count if summary_ver is not None else 0
    support_status = (
        summary_ver.overall_status.lower() if summary_ver is not None else "requires_manual_review"
    )
    flagged_claims = contradicted_claims + not_established_claims
    return QuestionReport(
        article_id=article_id,
        question=question,
        decomposition_used=decomposition_used,
        subquestions=subquestions,
        decomposition_error=decomposition_error,
        decomposition_seconds=decomposition_seconds,
        retrieved_chunk_count=len(retrieval.chunks),
        retrieved_chunk_ids=tuple(chunk.chunk_id for chunk in retrieval.chunks),
        retrieval_seconds=retrieval.elapsed_seconds,
        metadata_warning=metadata_warning,
        generation_attempted=outcome.attempted,
        generation_seconds=generation_seconds,
        answer=outcome.answer.answer,
        sufficient_evidence=outcome.answer.sufficient_evidence,
        failure=None,
        citation_count=citation_count,
        verified_citation_count=verified_count,
        citation_validity=verified_count / citation_count if citation_count else None,
        evidence_coverage=len(cited_chunks) / len(retrieval.chunks),
        evidence_support_assessment=support_status,
        unsupported_or_potentially_fabricated_claims=flagged_claims,
        supported_claim_count=supported_claims,
        contradicted_claim_count=contradicted_claims,
        not_established_claim_count=not_established_claims,
        provider=outcome.provider,
        model=outcome.model,
        citations=citations,
    )


def main() -> int:
    settings = get_settings()
    provider = check_provider_availability(settings)
    if not provider.available:
        print(
            json.dumps(
                {
                    "status": "skipped_provider_unavailable",
                    "provider": provider.provider,
                    "model": provider.model,
                    "message": provider.message,
                    "questions_attempted": 0,
                    "successful_generations": 0,
                    "failed_generations": 0,
                },
                indent=2,
            )
        )
        return 0

    neo4j = probe_neo4j(settings)
    if not neo4j.available:
        print(
            json.dumps(
                {
                    "status": "blocked_neo4j_unavailable",
                    "provider": provider.provider,
                    "model": provider.model,
                    "message": neo4j.message,
                    "questions_attempted": 0,
                    "successful_generations": 0,
                    "failed_generations": 0,
                },
                indent=2,
            )
        )
        return 0

    try:
        evaluation_questions = load_evaluation_questions(settings)
    except (OSError, ValueError) as exc:
        print(
            json.dumps(
                {
                    "status": "blocked_evaluation_dataset_unavailable",
                    "error_type": type(exc).__name__,
                    "questions_attempted": 0,
                    "successful_generations": 0,
                    "failed_generations": 0,
                },
                indent=2,
            )
        )
        return 1

    try:
        runtime = create_runtime(settings)
    except Neo4jConnectionError as exc:
        print(
            json.dumps(
                {
                    "status": "blocked_neo4j_connection_error",
                    "message": str(exc),
                    "questions_attempted": 0,
                    "successful_generations": 0,
                    "failed_generations": 0,
                },
                indent=2,
            )
        )
        return 0

    reports: list[QuestionReport] = []
    try:
        retrieval_service = RetrievalService(runtime.retriever)
        options = RetrievalOptions(mode="vector", top_k=5)
        for article_id, question in evaluation_questions:
            (
                retrieval,
                decomposition,
                decomposition_error,
                decomposition_seconds,
            ) = _decompose_and_retrieve(question, retrieval_service, options, settings)
            reports.append(
                _report_question(
                    article_id,
                    question,
                    retrieval,
                    runtime,
                    settings,
                    decomposition=decomposition,
                    decomposition_error=decomposition_error,
                    decomposition_seconds=decomposition_seconds,
                )
            )
    finally:
        runtime.close()

    attempted = sum(report.generation_attempted for report in reports)
    successful = sum(report.answer is not None for report in reports)
    failed = attempted - successful
    citation_count = sum(report.citation_count for report in reports)
    verified_citation_count = sum(report.verified_citation_count for report in reports)
    generation_latencies = [
        report.generation_seconds for report in reports if report.generation_seconds is not None
    ]
    result = {
        "status": "completed",
        "provider": provider.provider,
        "model": provider.model,
        "question_source": "phase4_eval_dataset.jsonl (article_id and question fields only)",
        "sample_article_ids": QUESTION_SAMPLE_ARTICLE_IDS,
        "pubmedqa_reference_answers_supplied_to_generation": False,
        "questions_attempted": len(reports),
        "questions_with_retrieved_evidence": sum(
            report.retrieved_chunk_count > 0 for report in reports
        ),
        "generation_requests_attempted": attempted,
        "successful_generations": successful,
        "failed_generations": failed,
        "citation_count": citation_count,
        "verified_citation_count": verified_citation_count,
        "citation_validity": (verified_citation_count / citation_count if citation_count else None),
        "mean_generation_latency_seconds": (
            sum(generation_latencies) / len(generation_latencies) if generation_latencies else None
        ),
        "human_review_required": True,
        "claim_verification_applied": True,
        "supported_claims": sum(report.supported_claim_count for report in reports),
        "contradicted_claims": sum(report.contradicted_claim_count for report in reports),
        "not_established_claims": sum(report.not_established_claim_count for report in reports),
        "questions": [asdict(report) for report in reports],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
