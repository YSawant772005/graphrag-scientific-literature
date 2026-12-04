"""Run the Phase 4.2 controlled graph-retrieval ablation.

The script reads the existing evaluation sample, retrieves one fixed vector seed set
and one fixed graph candidate universe per question, then evaluates experimental
selection/reranking strategies. It never writes to Neo4j, changes production ranking,
or passes reference answers into retrieval.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from sci_graphrag.config import get_settings
from sci_graphrag.embeddings import SentenceTransformerEncoder
from sci_graphrag.evaluation.graph_optimization import (
    Candidate,
    EntityStatistics,
    StrategyOutcome,
    entity_statistics_from_counts,
    paired_bootstrap_difference,
    run_strategy,
    select_gate_threshold,
    split_questions,
    summarize_rank_changes,
)
from sci_graphrag.evaluation.graph_optimization_plots import (
    plot_development_vs_holdout,
    plot_gate_acceptance,
    plot_metric_comparison,
    plot_rank_changes,
)
from sci_graphrag.evaluation.metrics import (
    QuestionRetrievalResult,
    aggregate_retrieval_results,
    evaluate_retrieval_question,
)
from sci_graphrag.evaluation.runner import load_evaluation_dataset
from sci_graphrag.graph.neo4j import Neo4jConnection, Neo4jGraphStore
from sci_graphrag.io import write_json, write_jsonl
from sci_graphrag.logging import configure_logging
from sci_graphrag.retrieval import EvaluationQuestion, GraphRAGRetriever


@dataclass(frozen=True)
class StrategySpec:
    support_mode: str
    selection_mode: str
    gated: bool


STRATEGIES: dict[str, StrategySpec] = {
    "vector_only": StrategySpec("none", "production", False),
    "graph_production": StrategySpec("count", "production", False),
    "graph_idf_rerank": StrategySpec("idf", "production", False),
    "graph_idf": StrategySpec("idf", "idf", False),
    "graph_gate": StrategySpec("count", "production", True),
    "graph_idf_gate": StrategySpec("idf", "idf", True),
}

YES_NO_STARTERS = {
    "are",
    "can",
    "could",
    "did",
    "do",
    "does",
    "had",
    "has",
    "have",
    "is",
    "should",
    "was",
    "were",
    "will",
    "would",
}


@dataclass(frozen=True)
class QuestionRecord:
    question: EvaluationQuestion
    split: str
    seeds: tuple[Candidate, ...]
    graph_universe: tuple[Candidate, ...]
    outcomes: dict[str, StrategyOutcome]
    vector_rank: int | None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _cosine_scores(query_vector: list[float], rows: list[dict[str, Any]]) -> np.ndarray:
    if not rows:
        return np.asarray([], dtype=np.float64)
    query = np.asarray(query_vector, dtype=np.float64)
    matrix = np.asarray([row["embedding"] for row in rows], dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != query.shape[0]:
        raise RuntimeError("A Neo4j candidate returned an incompatible embedding shape.")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(query)):
        raise RuntimeError("Retrieval returned a non-finite embedding.")
    query_norm = float(np.linalg.norm(query))
    norms = np.linalg.norm(matrix, axis=1)
    if query_norm == 0.0 or np.any(norms == 0.0):
        raise RuntimeError("Retrieval returned a zero-norm embedding.")
    scores = matrix @ query / (norms * query_norm)
    return np.clip(scores, -1.0, 1.0)


def _seed_candidates(
    rows: list[dict[str, Any]],
    scores: np.ndarray,
) -> tuple[Candidate, ...]:
    candidates: list[Candidate] = []
    for row, score in zip(rows, scores.tolist(), strict=True):
        chunk_id = row.get("chunk_id")
        article_id = row.get("article_id")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise RuntimeError("Neo4j returned a seed without a valid chunk_id.")
        if not isinstance(article_id, str) or not article_id:
            raise RuntimeError(f"Neo4j returned seed {chunk_id!r} without an article_id.")
        candidates.append(
            Candidate(
                chunk_id=chunk_id,
                article_id=article_id,
                similarity=float(score),
                origin="vector",
                source_seed_ids=(chunk_id,),
            )
        )
    return tuple(candidates)


def _graph_candidates(
    rows: list[dict[str, Any]],
    scores: np.ndarray,
) -> tuple[Candidate, ...]:
    candidates: list[Candidate] = []
    for row, score in zip(rows, scores.tolist(), strict=True):
        chunk_id = row.get("chunk_id")
        article_id = row.get("article_id")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise RuntimeError("Neo4j returned a graph candidate without a valid chunk_id.")
        if not isinstance(article_id, str) or not article_id:
            raise RuntimeError(
                f"Neo4j returned graph candidate {chunk_id!r} without an article_id."
            )
        shared = tuple(
            sorted(
                {
                    entity
                    for entity in row.get("shared_entities", ())
                    if isinstance(entity, str) and entity
                }
            )
        )
        source_seeds = tuple(
            sorted(
                {
                    seed_id
                    for seed_id in row.get("source_seed_ids", ())
                    if isinstance(seed_id, str) and seed_id
                }
            )
        )
        distance = row.get("graph_distance", 2)
        if isinstance(distance, bool) or not isinstance(distance, int) or distance <= 0:
            raise RuntimeError(f"Graph candidate {chunk_id!r} has an invalid graph distance.")
        candidates.append(
            Candidate(
                chunk_id=chunk_id,
                article_id=article_id,
                similarity=float(score),
                origin="graph",
                graph_distance=distance,
                shared_entities=shared,
                source_seed_ids=source_seeds,
            )
        )
    return tuple(candidates)


def _run_outcome(
    record: QuestionRecord,
    strategy: str,
    *,
    threshold: float | None,
    stats: EntityStatistics,
    top_k: int,
    max_expanded: int,
) -> StrategyOutcome:
    spec = STRATEGIES[strategy]
    graph_universe = () if strategy == "vector_only" else record.graph_universe
    return run_strategy(
        record.seeds,
        graph_universe,
        name=strategy,
        support_mode=spec.support_mode,  # type: ignore[arg-type]
        selection_mode=spec.selection_mode,  # type: ignore[arg-type]
        gate_threshold=threshold if spec.gated else None,
        stats=stats,
        top_k=top_k,
        max_expanded=max_expanded,
    )


def _result_for(
    record: QuestionRecord,
    strategy: str,
    k_values: tuple[int, ...],
) -> QuestionRetrievalResult:
    return evaluate_retrieval_question(
        record.question,
        record.outcomes[strategy].ranked,
        strategy=strategy,
        mode="experimental",
        k_values=k_values,
    )


def _aggregate(
    records: list[QuestionRecord],
    strategy: str,
    k_values: tuple[int, ...],
) -> dict[str, Any]:
    results = [_result_for(record, strategy, k_values) for record in records]
    aggregate = aggregate_retrieval_results(results, k_values)
    outcomes = [record.outcomes[strategy] for record in records]
    aggregate["mean_graph_additions"] = _mean(
        [float(outcome.graph_additions) for outcome in outcomes]
    )
    aggregate["total_graph_candidates_considered"] = sum(
        outcome.graph_candidates_considered for outcome in outcomes
    )
    aggregate["total_graph_candidates_admitted"] = sum(
        outcome.graph_candidates_admitted for outcome in outcomes
    )
    aggregate["total_graph_candidates_rejected"] = sum(
        outcome.graph_candidates_rejected for outcome in outcomes
    )
    aggregate["mean_admitted_graph_similarity"] = _mean(
        [
            outcome.mean_admitted_graph_similarity
            for outcome in outcomes
            if outcome.mean_admitted_graph_similarity is not None
        ]
    )
    aggregate["rank_changes"] = summarize_rank_changes(
        [record.vector_rank for record in records],
        [result.target_rank for result in results],
    )
    aggregate["mean_rank_delta_positive_is_better"] = _mean(
        [
            float(record.vector_rank - result.target_rank)
            for record, result in zip(records, results, strict=True)
            if record.vector_rank is not None and result.target_rank is not None
        ]
    )
    return aggregate


def _bootstrap(
    records: list[QuestionRecord],
    strategy: str,
    k_values: tuple[int, ...],
) -> dict[str, Any]:
    baseline = [_result_for(record, "vector_only", k_values) for record in records]
    candidate = [_result_for(record, strategy, k_values) for record in records]
    return {
        "recall_at_5": paired_bootstrap_difference(
            [result.recall_at_k[5] for result in baseline],
            [result.recall_at_k[5] for result in candidate],
        ),
        "recall_at_10": paired_bootstrap_difference(
            [result.recall_at_k[10] for result in baseline],
            [result.recall_at_k[10] for result in candidate],
        ),
        "mrr": paired_bootstrap_difference(
            [result.reciprocal_rank for result in baseline],
            [result.reciprocal_rank for result in candidate],
        ),
    }


def _rank_bucket(rank: int | None) -> str:
    if rank is None:
        return "target_missing"
    if rank == 1:
        return "rank_1"
    if rank <= 5:
        return "rank_2_5"
    return "rank_6_10"


def _category_key(question: str, vector_rank: int | None) -> str:
    tokens = question.strip().split()
    first = tokens[0].casefold().strip("?.,:;") if tokens else ""
    question_type = "yes_no_interrogative" if first in YES_NO_STARTERS else "other"
    return f"{question_type}|{_rank_bucket(vector_rank)}"


def _categories(
    records: list[QuestionRecord],
    k_values: tuple[int, ...],
) -> dict[str, Any]:
    grouped: dict[str, list[QuestionRecord]] = defaultdict(list)
    for record in records:
        grouped[_category_key(record.question.question, record.vector_rank)].append(record)
    categories: dict[str, Any] = {}
    for key in sorted(grouped):
        subset = grouped[key]
        categories[key] = {
            "count": len(subset),
            "strategies": {
                strategy: _aggregate(subset, strategy, k_values) for strategy in STRATEGIES
            },
        }
    return categories


def _split_section(records: list[QuestionRecord], k_values: tuple[int, ...]) -> dict[str, Any]:
    return {
        "count": len(records),
        "candidate_pool": _candidate_pool_summary(records),
        "strategies": {
            strategy: _aggregate(records, strategy, k_values) for strategy in STRATEGIES
        },
        "bootstrap_vs_vector_only": {
            strategy: _bootstrap(records, strategy, k_values)
            for strategy in STRATEGIES
            if strategy != "vector_only"
        },
    }


def _entity_summary(stats: EntityStatistics, top_n: int = 10) -> dict[str, Any]:
    frequencies = sorted(
        stats.document_frequency.items(),
        key=lambda item: (-item[1], item[0]),
    )
    dfs = [df for _, df in frequencies]
    return {
        "corpus_chunk_count": stats.corpus_chunk_count,
        "entity_count": stats.entity_count,
        "document_frequency": {
            "min": min(dfs) if dfs else None,
            "median": statistics.median(dfs) if dfs else None,
            "mean": round(statistics.fmean(dfs), 4) if dfs else None,
            "max": max(dfs) if dfs else None,
        },
        "idf_examples": {
            "df_1": stats.idf_for_df(1),
            "df_100": stats.idf_for_df(100),
            "df_1000": stats.idf_for_df(1000),
        },
        "most_generic_entities": [
            {
                "entity": entity,
                "document_frequency": df,
                "idf": round(stats.idf(entity), 4),
            }
            for entity, df in frequencies[:top_n]
        ],
    }


def _entity_statistics(connection: Neo4jConnection) -> EntityStatistics:
    with connection.read_session() as session:
        total = session.run("MATCH (c:Chunk) RETURN count(c) AS count").single()["count"]
        rows = [
            record.data()
            for record in session.run(
                """
                MATCH (e:Entity)<-[:MENTIONS]-(c:Chunk)
                RETURN e.name AS name, count(DISTINCT c) AS df
                """
            )
        ]
    return entity_statistics_from_counts(int(total), rows)


def _threshold_grid(records: list[QuestionRecord]) -> list[float]:
    similarities = [
        candidate.similarity for record in records for candidate in record.graph_universe
    ]
    if not similarities:
        return [0.0, 1.0]
    quantiles = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
    values = {
        round(float(np.clip(np.quantile(similarities, quantile), 0.0, 1.0)), 4)
        for quantile in quantiles
    }
    values.add(0.0)
    values.add(1.0)
    return sorted(values)


def _similarity_summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": float(array.size),
        "min": float(array.min()),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "p90": float(np.quantile(array, 0.9)),
        "max": float(array.max()),
    }


def _candidate_pool_summary(records: list[QuestionRecord]) -> dict[str, Any]:
    """Summarize seed and graph-candidate cosine similarity for one split."""
    seed_values = [candidate.similarity for record in records for candidate in record.seeds]
    graph_values = [
        candidate.similarity for record in records for candidate in record.graph_universe
    ]
    return {
        "seeds": _similarity_summary(seed_values),
        "graph_candidates": _similarity_summary(graph_values),
    }


def _best_non_degenerate_threshold(grid: list[dict[str, Any]]) -> float | None:
    """Select the best development threshold that admits at least one candidate."""
    candidates = [
        (entry["threshold"], entry["metrics"])
        for entry in grid
        if entry["metrics"].get("total_graph_candidates_admitted", 0) > 0
    ]
    if not candidates:
        return None
    return select_gate_threshold(candidates)


def _strategy_metrics_on(
    records: list[QuestionRecord],
    strategy: str,
    threshold: float,
    *,
    stats: EntityStatistics,
    top_k: int,
    max_expanded: int,
    k_values: tuple[int, ...],
) -> dict[str, Any]:
    results: list[QuestionRetrievalResult] = []
    outcomes: list[StrategyOutcome] = []
    for record in records:
        outcome = _run_outcome(
            record,
            strategy,
            threshold=threshold,
            stats=stats,
            top_k=top_k,
            max_expanded=max_expanded,
        )
        outcomes.append(outcome)
        results.append(
            evaluate_retrieval_question(
                record.question,
                outcome.ranked,
                strategy=strategy,
                mode="experimental",
                k_values=k_values,
            )
        )
    aggregate = aggregate_retrieval_results(results, k_values)
    aggregate["mean_graph_additions"] = _mean(
        [float(outcome.graph_additions) for outcome in outcomes]
    )
    aggregate["total_graph_candidates_considered"] = sum(
        outcome.graph_candidates_considered for outcome in outcomes
    )
    aggregate["total_graph_candidates_admitted"] = sum(
        outcome.graph_candidates_admitted for outcome in outcomes
    )
    aggregate["total_graph_candidates_rejected"] = sum(
        outcome.graph_candidates_rejected for outcome in outcomes
    )
    aggregate["mean_admitted_graph_similarity"] = _mean(
        [
            outcome.mean_admitted_graph_similarity
            for outcome in outcomes
            if outcome.mean_admitted_graph_similarity is not None
        ]
    )
    return aggregate


def _reproduction_check(
    retriever: GraphRAGRetriever,
    records: list[QuestionRecord],
    *,
    limit: int,
    top_k: int,
) -> dict[str, Any]:
    checked = 0
    matched = 0
    for record in records[:limit]:
        expected = [
            candidate.chunk_id
            for candidate in retriever.retrieve(
                record.question.question,
                top_k=top_k,
                expand_graph=True,
            ).ranked_results
        ]
        actual = [candidate.chunk_id for candidate in record.outcomes["graph_production"].ranked]
        checked += 1
        matched += int(expected == actual)
    return {"checked": checked, "matched": matched, "ok": checked == matched}


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--dev-fraction", type=float, default=0.5)
    parser.add_argument("--split-seed", type=int, default=1042)
    parser.add_argument(
        "--universe-limit",
        type=int,
        default=200,
        help="Maximum graph candidates fetched per question for experimental selection.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/tables/phase4_2_graph_ablation.json"),
    )
    parser.add_argument(
        "--per-question-output",
        type=Path,
        default=Path("reports/tables/phase4_2_per_question.jsonl"),
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("reports/figures"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings)

    k_values = tuple(settings.evaluation.recall_k_values)
    if args.top_k < max(k_values):
        parser.error(f"--top-k must be at least {max(k_values)} for Recall@{max(k_values)}.")
    if args.universe_limit < args.top_k:
        parser.error("--universe-limit must be at least --top-k.")
    max_expanded = settings.graph.max_expanded_chunks

    dataset = load_evaluation_dataset(
        settings,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    questions = list(dataset.questions)
    split = split_questions(
        questions,
        dev_fraction=args.dev_fraction,
        seed=args.split_seed,
    )
    split_names = {
        question.article_id: ("development" if question in split.development else "holdout")
        for question in questions
    }

    connection = Neo4jConnection(settings.graph)
    connection.connect()
    try:
        store = Neo4jGraphStore(connection, settings.graph)
        stats = _entity_statistics(connection)
        encoder = SentenceTransformerEncoder(settings)
        query_matrix = encoder.encode([question.question for question in questions])
        expected_shape = (len(questions), settings.embedding.dimension)
        if getattr(query_matrix, "shape", None) != expected_shape:
            raise RuntimeError(
                f"Question encoder returned {getattr(query_matrix, 'shape', None)}; "
                f"expected {expected_shape}."
            )

        records: list[QuestionRecord] = []
        for index, question in enumerate(questions):
            query_vector = [float(value) for value in query_matrix[index].tolist()]
            vector_rows = store.vector_search(query_vector, top_k=args.top_k)
            vector_scores = _cosine_scores(query_vector, vector_rows)
            seeds = _seed_candidates(vector_rows, vector_scores)
            seed_ids = [candidate.chunk_id for candidate in seeds]
            graph_rows = (
                store.expand_chunks_by_entities(seed_ids, limit=args.universe_limit)
                if seed_ids
                else []
            )
            graph_scores = _cosine_scores(query_vector, graph_rows)
            graph_universe = _graph_candidates(graph_rows, graph_scores)
            records.append(
                QuestionRecord(
                    question=question,
                    split=split_names[question.article_id],
                    seeds=seeds,
                    graph_universe=graph_universe,
                    outcomes={},
                    vector_rank=None,
                )
            )
    finally:
        connection.close()

    development_records = [record for record in records if record.split == "development"]
    threshold_grid = _threshold_grid(development_records)
    gated_strategies = ("graph_gate", "graph_idf_gate")
    gate_grids: dict[str, list[dict[str, Any]]] = {}
    selected_thresholds: dict[str, float] = {}
    sensitivity_thresholds: dict[str, float | None] = {}
    for strategy in gated_strategies:
        grid: list[dict[str, Any]] = []
        for threshold in threshold_grid:
            metrics = _strategy_metrics_on(
                development_records,
                strategy,
                threshold,
                stats=stats,
                top_k=args.top_k,
                max_expanded=max_expanded,
                k_values=k_values,
            )
            grid.append({"threshold": threshold, "metrics": metrics})
        gate_grids[strategy] = grid
        selected_thresholds[strategy] = select_gate_threshold(
            [(entry["threshold"], entry["metrics"]) for entry in grid]
        )
        sensitivity_thresholds[strategy] = _best_non_degenerate_threshold(grid)

    final_records: list[QuestionRecord] = []
    for record in records:
        outcomes = {
            strategy: _run_outcome(
                record,
                strategy,
                threshold=(selected_thresholds[strategy] if spec.gated else None),
                stats=stats,
                top_k=args.top_k,
                max_expanded=max_expanded,
            )
            for strategy, spec in STRATEGIES.items()
        }
        vector_result = evaluate_retrieval_question(
            record.question,
            outcomes["vector_only"].ranked,
            strategy="vector_only",
            mode="experimental",
            k_values=k_values,
        )
        final_records.append(
            QuestionRecord(
                question=record.question,
                split=record.split,
                seeds=record.seeds,
                graph_universe=record.graph_universe,
                outcomes=outcomes,
                vector_rank=vector_result.target_rank,
            )
        )

    connection = Neo4jConnection(settings.graph)
    connection.connect()
    try:
        retriever = GraphRAGRetriever(
            settings, encoder, Neo4jGraphStore(connection, settings.graph)
        )
        reproduction = _reproduction_check(
            retriever,
            final_records,
            limit=min(10, len(final_records)),
            top_k=args.top_k,
        )
    finally:
        connection.close()
    if not reproduction["ok"]:
        raise RuntimeError(
            "The experimental graph_production strategy did not reproduce production ranking."
        )

    development_final = [record for record in final_records if record.split == "development"]
    holdout_final = [record for record in final_records if record.split == "holdout"]

    sensitivity: dict[str, Any] = {
        "thresholds": sensitivity_thresholds,
        "label": "secondary sensitivity analysis, not the selected configuration",
        "note": (
            "For each gated strategy, the best development threshold that admits at "
            "least one graph candidate. Reported to show what a non-degenerate gate does; "
            "the primary result uses the per-strategy selected thresholds above."
        ),
        "splits": {},
    }
    for split_name, split_records in (
        ("full", final_records),
        ("development", development_final),
        ("holdout", holdout_final),
    ):
        sensitivity["splits"][split_name] = {}
        for strategy in gated_strategies:
            threshold = sensitivity_thresholds[strategy]
            if threshold is None:
                continue
            sensitivity["splits"][split_name][strategy] = _strategy_metrics_on(
                split_records,
                strategy,
                threshold,
                stats=stats,
                top_k=args.top_k,
                max_expanded=max_expanded,
                k_values=k_values,
            )

    per_question_rows: list[dict[str, Any]] = []
    for record in final_records:
        for strategy in STRATEGIES:
            result = _result_for(record, strategy, k_values)
            outcome = record.outcomes[strategy]
            rank_delta = (
                record.vector_rank - result.target_rank
                if record.vector_rank is not None and result.target_rank is not None
                else None
            )
            per_question_rows.append(
                {
                    "article_id": record.question.article_id,
                    "question": record.question.question,
                    "split": record.split,
                    "strategy": strategy,
                    "target_rank": result.target_rank,
                    "recall_at_k": {
                        str(k): result.recall_at_k[k] for k in sorted(result.recall_at_k)
                    },
                    "reciprocal_rank": result.reciprocal_rank,
                    "retrieved_chunk_ids": list(result.retrieved_chunk_ids),
                    "graph_additions": outcome.graph_additions,
                    "graph_candidates_considered": outcome.graph_candidates_considered,
                    "graph_candidates_admitted": outcome.graph_candidates_admitted,
                    "graph_candidates_rejected": outcome.graph_candidates_rejected,
                    "mean_admitted_graph_similarity": (outcome.mean_admitted_graph_similarity),
                    "baseline_vector_rank": record.vector_rank,
                    "rank_delta_positive_is_better": rank_delta,
                    "target_displaced": (
                        record.vector_rank is not None and result.target_rank is None
                    ),
                }
            )

    report = {
        "phase": "4.2",
        "created_at": datetime.now(UTC).isoformat(),
        "production_ranking_changed": False,
        "reference_answers_used": False,
        "dataset": {
            **dict(dataset.manifest),
            "split": {
                "seed": args.split_seed,
                "dev_fraction": args.dev_fraction,
                "development_count": len(development_final),
                "holdout_count": len(holdout_final),
            },
        },
        "configuration": {
            "sample_size": args.sample_size,
            "sample_seed": args.seed,
            "top_k": args.top_k,
            "k_values": list(k_values),
            "max_expanded": max_expanded,
            "universe_limit": args.universe_limit,
            "gate_grid": threshold_grid,
            "selected_gate_thresholds": selected_thresholds,
            "non_degenerate_sensitivity_thresholds": sensitivity_thresholds,
            "gate_selection": (
                "development MRR, then Recall@10, then fewer mean graph additions, "
                "then the higher threshold"
            ),
            "idf_formula": "idf(e) = ln((N + 1) / (df(e) + 1)) + 1",
            "idf_support_formula": "sum(idf) / (sum(idf) + max_idf)",
            "rerank_formula": ("((cosine + 1) / 2 + 1 / (1 + distance) + entity_support) / 3"),
        },
        "entity_statistics": _entity_summary(stats),
        "production_reproduction_check": reproduction,
        "threshold_selection": {
            "development_grids": gate_grids,
            "selected_thresholds": selected_thresholds,
        },
        "non_degenerate_gate_sensitivity": sensitivity,
        "results": {
            "full": _split_section(final_records, k_values),
            "development": _split_section(development_final, k_values),
            "holdout": _split_section(holdout_final, k_values),
        },
        "categories": {
            "full": _categories(final_records, k_values),
            "holdout": _categories(holdout_final, k_values),
        },
        "per_question_output": str(args.per_question_output),
    }

    write_json(args.output, report)
    write_jsonl(args.per_question_output, per_question_rows)

    strategy_rows: list[dict[str, Any]] = []
    for split in ("full", "development", "holdout"):
        for strategy, metrics in report["results"][split]["strategies"].items():
            rank_changes = metrics["rank_changes"]
            strategy_rows.append(
                {
                    "split": split,
                    "strategy": strategy,
                    "count": metrics["count"],
                    "recall_at_5": metrics["recall_at_5"],
                    "recall_at_10": metrics["recall_at_10"],
                    "mrr": metrics["mrr"],
                    "mean_graph_additions": metrics["mean_graph_additions"],
                    "mean_admitted_graph_similarity": metrics["mean_admitted_graph_similarity"],
                    "improved": rank_changes["improved"],
                    "degraded": rank_changes["degraded"],
                    "unchanged": rank_changes["unchanged"],
                    "both_missing": rank_changes["both_missing"],
                    "target_displaced": rank_changes["target_displaced"],
                    "mean_rank_delta_positive_is_better": metrics[
                        "mean_rank_delta_positive_is_better"
                    ],
                }
            )
    _write_csv(
        args.output.with_name("phase4_2_strategy_metrics.csv"),
        list(strategy_rows[0]),
        strategy_rows,
    )

    grid_rows = [
        {
            "strategy": strategy,
            "threshold": entry["threshold"],
            **{key: value for key, value in entry["metrics"].items() if key != "rank_changes"},
        }
        for strategy, grid in gate_grids.items()
        for entry in grid
    ]
    _write_csv(
        args.output.with_name("phase4_2_gate_grid.csv"),
        list(grid_rows[0]),
        grid_rows,
    )

    sensitivity_rows: list[dict[str, Any]] = []
    for split, strategies in sensitivity["splits"].items():
        for strategy, metrics in strategies.items():
            sensitivity_rows.append(
                {
                    "threshold": sensitivity_thresholds[strategy],
                    "split": split,
                    "strategy": strategy,
                    "recall_at_5": metrics["recall_at_5"],
                    "recall_at_10": metrics["recall_at_10"],
                    "mrr": metrics["mrr"],
                    "mean_graph_additions": metrics["mean_graph_additions"],
                    "mean_admitted_graph_similarity": metrics["mean_admitted_graph_similarity"],
                }
            )
    if sensitivity_rows:
        _write_csv(
            args.output.with_name("phase4_2_gate_sensitivity.csv"),
            list(sensitivity_rows[0]),
            sensitivity_rows,
        )

    figures = [
        plot_metric_comparison(report, "recall_at_5", args.figures_dir / "phase4_2_recall5.png"),
        plot_metric_comparison(report, "recall_at_10", args.figures_dir / "phase4_2_recall10.png"),
        plot_metric_comparison(report, "mrr", args.figures_dir / "phase4_2_mrr.png"),
        plot_rank_changes(report, args.figures_dir / "phase4_2_rank_changes.png"),
        plot_gate_acceptance(report, args.figures_dir / "phase4_2_gate_acceptance.png"),
        plot_development_vs_holdout(report, args.figures_dir / "phase4_2_dev_vs_holdout.png"),
    ]

    summary = {
        "selected_gate_thresholds": selected_thresholds,
        "production_reproduction_check": reproduction,
        "holdout": {
            strategy: {
                "recall_at_5": report["results"]["holdout"]["strategies"][strategy]["recall_at_5"],
                "recall_at_10": report["results"]["holdout"]["strategies"][strategy][
                    "recall_at_10"
                ],
                "mrr": report["results"]["holdout"]["strategies"][strategy]["mrr"],
            }
            for strategy in STRATEGIES
        },
        "outputs": {
            "report": str(args.output),
            "per_question": str(args.per_question_output),
            "figures": [str(path) for path in figures if path is not None],
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
