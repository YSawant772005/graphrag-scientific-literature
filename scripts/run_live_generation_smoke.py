"""Run a small reproducible live-generation check on retrieved corpus evidence."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.generation_service import GenerationService, check_provider_availability
from app.services.graph_service import GraphService, GraphServiceError
from app.services.retrieval_service import (
    RetrievalOptions,
    RetrievalOutcome,
    RetrievalService,
)
from app.services.runtime import AppRuntime, create_runtime, probe_neo4j
from app.utils.formatting import article_titles_from_subgraph, build_citation_summary
from sci_graphrag.config import Settings, get_settings
from sci_graphrag.graph.neo4j import Neo4jConnectionError

QUESTIONS = (
    "What evidence links statin therapy to cardiovascular mortality in adults?",
    "What adverse effects of statin therapy are reported in adults?",
)


@dataclass(frozen=True)
class QuestionReport:
    question: str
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
    citations: tuple[dict[str, Any], ...]


def _report_question(
    question: str,
    retrieval: RetrievalOutcome,
    runtime: AppRuntime,
    settings: Settings,
) -> QuestionReport:
    if not retrieval.chunks:
        return QuestionReport(
            question=question,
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
            question=question,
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
    return QuestionReport(
        question=question,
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
        for question in QUESTIONS:
            retrieval = retrieval_service.search(question, options)
            reports.append(_report_question(question, retrieval, runtime, settings))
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
        "scientific_accuracy_or_hallucinations_assessed": False,
        "questions": [asdict(report) for report in reports],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
