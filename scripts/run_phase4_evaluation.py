"""Run the Phase 4 retrieval evaluation and optional generation evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sci_graphrag.config import get_settings
from sci_graphrag.evaluation.generation import (
    evaluate_generation,
    load_generation_predictions,
)
from sci_graphrag.evaluation.report import (
    build_report,
    detect_reference_leakage,
    write_dataset_artifact,
    write_evaluation_report,
)
from sci_graphrag.evaluation.runner import (
    generate_predictions,
    load_evaluation_dataset,
    run_neo4j_retrieval,
    run_offline_retrieval,
)
from sci_graphrag.evaluation.visualization import (
    plot_chunking_comparison,
    plot_generation_comparison,
    plot_retrieval_metrics,
)
from sci_graphrag.generation import GenerationError
from sci_graphrag.graph.neo4j import Neo4jConnectionError
from sci_graphrag.io import write_json
from sci_graphrag.logging import configure_logging
from sci_graphrag.retrieval import RetrievalError


def _generation_placeholder(reason: str) -> dict[str, Any]:
    return {
        "evaluated": False,
        "prediction_count": 0,
        "scored_prediction_count": 0,
        "reason": reason,
        "source": None,
        "configuration": None,
        "rouge_l": None,
        "bertscore": None,
        "per_prediction": [],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--mode",
        choices=("all", "offline", "neo4j"),
        default="all",
        help=(
            "offline uses exact in-memory retrieval for all three chunking strategies; "
            "neo4j adds semantic vector and graph-expanded retrieval; all attempts both."
        ),
    )
    parser.add_argument(
        "--dataset-output",
        type=Path,
        default=Path("data/evaluation/phase4_eval_dataset.jsonl"),
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=Path("data/manifests/phase4_evaluation_manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/tables/phase4_retrieval_evaluation.json"),
    )
    parser.add_argument(
        "--per-question-output",
        type=Path,
        default=Path("reports/tables/phase4_per_question.jsonl"),
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("reports/figures"),
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        help="Optional JSONL of generated answers to score with ROUGE-L and BERTScore.",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate answers with the configured provider (requires Neo4j).",
    )
    parser.add_argument(
        "--skip-bertscore",
        action="store_true",
        help="Score ROUGE-L only; useful when the BERTScore model is unavailable.",
    )
    parser.add_argument(
        "--bert-model",
        default=None,
        help="Override the configured BERTScore model.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings)

    k_values = settings.evaluation.recall_k_values
    if args.top_k < max(k_values):
        parser.error(f"--top-k must be at least {max(k_values)} for Recall@{max(k_values)}.")
    if args.generate and args.predictions:
        parser.error("--generate and --predictions are mutually exclusive.")
    if args.generate and args.mode == "offline":
        parser.error("--generate requires --mode all or --mode neo4j.")

    dataset = load_evaluation_dataset(
        settings,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    write_dataset_artifact(dataset, args.dataset_output)
    write_json(args.manifest_output, dict(dataset.manifest))

    retrieval_results = {}
    if args.mode in ("all", "offline"):
        retrieval_results = run_offline_retrieval(
            dataset.questions,
            settings,
            k_values=k_values,
        )

    neo4j_results: dict[str, Any] = {"attempted": False, "available": False}
    if args.mode in ("all", "neo4j"):
        neo4j_results = run_neo4j_retrieval(
            dataset.questions,
            settings,
            k_values=k_values,
        )

    generation_report = _generation_placeholder(
        "No generated answers were supplied; retrieval evaluation is independent of generation."
    )
    if args.predictions is not None:
        predictions = load_generation_predictions(args.predictions)
        unknown = sorted(
            {prediction.article_id for prediction in predictions} - set(dataset.references)
        )
        if unknown:
            parser.error(
                "Predictions include Article IDs outside the sampled evaluation set: "
                + ", ".join(unknown[:5])
            )
        generation_report = evaluate_generation(
            predictions,
            dataset.references,
            bert_model=args.bert_model or settings.evaluation.bert_score_model,
            include_bertscore=not args.skip_bertscore,
        )
        generation_report["source"] = str(args.predictions)
    elif args.generate:
        try:
            predictions = generate_predictions(
                dataset.questions,
                settings,
                k_values=k_values,
            )
        except (Neo4jConnectionError, RetrievalError, OSError, GenerationError) as exc:
            print(f"Generation evaluation failed: {exc}")
            return 2
        generation_report = evaluate_generation(
            predictions,
            dataset.references,
            bert_model=args.bert_model or settings.evaluation.bert_score_model,
            include_bertscore=not args.skip_bertscore,
        )
        generation_report["source"] = "configured_provider"

    report = build_report(
        dataset,
        retrieval_results,
        neo4j_results,
        generation_report,
        seed=args.seed,
        top_k=args.top_k,
        k_values=k_values,
    )
    leaked = detect_reference_leakage(report, dataset.references)
    if leaked:
        raise RuntimeError(
            "Reference-answer leakage detected for Article IDs: " + ", ".join(leaked)
        )

    write_evaluation_report(
        report,
        output_path=args.output,
        per_question_path=args.per_question_output,
    )

    figure_paths: list[str] = []
    for path in (
        plot_retrieval_metrics(report, args.figures_dir / "phase4_retrieval_metrics.png"),
        plot_chunking_comparison(report, args.figures_dir / "phase4_chunking_comparison.png"),
        plot_generation_comparison(report, args.figures_dir / "phase4_generation_metrics.png"),
    ):
        if path is not None:
            figure_paths.append(str(path))

    summary = {
        "dataset": {
            "sampled_count": dataset.manifest["sampled_count"],
            "eligible_count": dataset.manifest["eligible_count"],
            "excluded_count": dataset.manifest["excluded_count"],
            "excluded_by_reason": dataset.manifest["excluded_by_reason"],
            "seed": args.seed,
        },
        "retrieval": {
            strategy: section["vector_only"]
            for strategy, section in report["retrieval"]["strategies"].items()
        },
        "neo4j": {
            "attempted": report["retrieval"]["neo4j"]["attempted"],
            "available": report["retrieval"]["neo4j"]["available"],
            "error": report["retrieval"]["neo4j"].get("error"),
        },
        "generation": {
            "evaluated": report["generation"]["evaluated"],
            "reason": report["generation"].get("reason"),
        },
        "outputs": {
            "dataset": str(args.dataset_output),
            "manifest": str(args.manifest_output),
            "report": str(args.output),
            "per_question": str(args.per_question_output),
            "figures": figure_paths,
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
