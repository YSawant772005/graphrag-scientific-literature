"""Run scientific answer-quality and query-decomposition evaluation.

Supports live provider evaluation or precomputed JSONL predictions, exports a
human-annotation CSV worksheet, and compares single-query vs decomposed retrieval.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.generation_service import GenerationService, check_provider_availability
from app.services.graph_service import GraphService, GraphServiceError
from app.services.query_decomposition import (
    ProviderBackedQueryDecomposer,
    QueryDecompositionError,
    QueryDecompositionUnavailable,
)
from app.services.retrieval_service import (
    RetrievalOptions,
    RetrievalService,
    merge_retrieval_outcomes,
)
from app.services.runtime import create_runtime, probe_neo4j
from app.utils.formatting import article_titles_from_subgraph
from sci_graphrag.config import get_settings
from sci_graphrag.evaluation.answer_quality import (
    AnswerQualityRecord,
    DecompositionComparisonRecord,
    build_default_scientific_benchmark,
    compare_decomposition_retrieval,
    evaluate_answer_quality,
    export_human_annotation_template,
    save_answer_quality_report,
)
from sci_graphrag.generation import GenerationError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/tables/answer_quality_evaluation.json"),
    )
    parser.add_argument(
        "--annotation-csv",
        type=Path,
        default=Path("reports/tables/human_annotation_worksheet.csv"),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--compare-decomposition", action="store_true")
    args = parser.parse_args(argv)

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
                    "message": neo4j.message,
                },
                indent=2,
            )
        )
        return 0

    cases = build_default_scientific_benchmark()
    runtime = create_runtime(settings)
    quality_records: list[AnswerQualityRecord] = []
    decomposition_records: list[DecompositionComparisonRecord] = []
    annotation_items: list[tuple[Any, Any, dict[str, str]]] = []
    options = RetrievalOptions(mode="vector", top_k=args.top_k)

    try:
        retrieval_service = RetrievalService(runtime.retriever)
        generation_service = GenerationService(settings)
        decomposer = ProviderBackedQueryDecomposer(settings)

        for case in cases:
            baseline = retrieval_service.search(case.question, options)
            active_retrieval = baseline

            if args.compare_decomposition:
                started = time.perf_counter()
                used = False
                subquestions: tuple[str, ...] = ()
                try:
                    dec = decomposer.decompose(case.question)
                    used = dec.used
                    subquestions = dec.subquestions
                except (GenerationError, QueryDecompositionError, QueryDecompositionUnavailable):
                    used = False
                    subquestions = ()
                if used and subquestions:
                    outcomes = [baseline] + [
                        retrieval_service.search(subq, options) for subq in subquestions
                    ]
                    decomposed = merge_retrieval_outcomes(
                        outcomes,
                        original_query=case.question,
                        options=options,
                    )
                    decomposed_elapsed = time.perf_counter() - started
                else:
                    decomposed = baseline
                    decomposed_elapsed = time.perf_counter() - started

                decomposition_records.append(
                    compare_decomposition_retrieval(
                        case,
                        baseline.chunks,
                        decomposed.chunks,
                        decomposition_used=used,
                        subquestion_count=len(subquestions),
                        baseline_latency_seconds=baseline.elapsed_seconds,
                        decomposed_latency_seconds=decomposed_elapsed,
                    )
                )
                active_retrieval = decomposed

            titles: dict[str, str] = {}
            try:
                subgraph = GraphService(runtime.connection).fetch_subgraph(
                    [c.chunk_id for c in active_retrieval.chunks]
                )
                titles = article_titles_from_subgraph(subgraph)
            except GraphServiceError:
                titles = {}

            gen_started = time.perf_counter()
            outcome = generation_service.generate(
                case.question,
                active_retrieval.chunks,
                article_titles=titles,
            )
            gen_elapsed = time.perf_counter() - gen_started
            if outcome.answer is not None:
                record = evaluate_answer_quality(
                    case,
                    outcome.answer,
                    active_retrieval.chunks,
                    latency_seconds=gen_elapsed,
                    estimated_cost_usd=0.0,
                )
                quality_records.append(record)
                annotation_items.append(
                    (
                        case,
                        outcome.answer.claims,
                        {c.chunk_id: c.text for c in active_retrieval.chunks},
                    )
                )
    finally:
        runtime.close()

    report_path = save_answer_quality_report(
        quality_records,
        decomposition_records,
        args.output,
    )
    csv_path = export_human_annotation_template(annotation_items, args.annotation_csv)
    print(
        json.dumps(
            {
                "status": "completed",
                "cases_evaluated": len(quality_records),
                "report_path": str(report_path),
                "annotation_csv_path": str(csv_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
