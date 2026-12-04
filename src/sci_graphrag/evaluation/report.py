"""Phase 4 report assembly and leakage checks."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sci_graphrag.evaluation.dataset import EvaluationDataset
from sci_graphrag.evaluation.metrics import (
    QuestionRetrievalResult,
    aggregate_retrieval_results,
    validate_k_values,
)
from sci_graphrag.io import write_json, write_jsonl

STRATEGY_ORDER = ("fixed", "sentence", "semantic")

RELEVANCE_DEFINITION = (
    "The PubMedQA-linked target Article is treated as the single relevant Article. "
    "Retrieved chunks are ranked in returned order and duplicate Article identifiers "
    "are removed at their first occurrence. Recall@k is 1 when the target Article is "
    "present in the first k distinct Articles; MRR is the reciprocal rank of the first "
    "target Article. This is a retrieval proxy, not proof that the retrieved evidence "
    "correctly answers the clinical question."
)


def _aggregate_for_mode(
    results: Sequence[QuestionRetrievalResult] | None,
    k_values: Sequence[int],
) -> dict[str, Any] | None:
    if not results:
        return None
    return aggregate_retrieval_results(results, k_values)


def build_report(
    dataset: EvaluationDataset,
    retrieval_results: Mapping[str, Sequence[QuestionRetrievalResult]],
    neo4j_results: Mapping[str, Any],
    generation_report: Mapping[str, Any],
    *,
    seed: int,
    top_k: int,
    k_values: Sequence[int],
) -> dict[str, Any]:
    """Assemble a report whose retrieval section contains no reference answers."""
    cutoffs = validate_k_values(k_values)
    strategies: dict[str, Any] = {}
    per_question: list[dict[str, Any]] = []
    for strategy in STRATEGY_ORDER:
        results = retrieval_results.get(strategy)
        if results is None:
            continue
        strategies[strategy] = {
            "retrieval_backend": "exact_in_memory_cosine",
            "vector_only": _aggregate_for_mode(results, cutoffs),
            "graph_expanded": None,
            "graph_expansion_supported": False,
        }
        per_question.extend(result.to_dict() for result in results)

    neo4j_section: dict[str, Any] = {
        "attempted": bool(neo4j_results.get("attempted", False)),
        "available": bool(neo4j_results.get("available", False)),
        "strategy": "semantic",
        "retrieval_backend": "neo4j_vector_index",
        "graph_expansion_supported": True,
        "vector_only": None,
        "graph_expanded": None,
    }
    if neo4j_section["available"]:
        vector_results = neo4j_results.get("vector_only")
        expanded_results = neo4j_results.get("graph_expanded")
        neo4j_section["vector_only"] = _aggregate_for_mode(vector_results, cutoffs)
        neo4j_section["graph_expanded"] = _aggregate_for_mode(expanded_results, cutoffs)
        if vector_results is not None:
            per_question.extend(result.to_dict() for result in vector_results)
        if expanded_results is not None:
            per_question.extend(result.to_dict() for result in expanded_results)
    elif neo4j_results.get("error"):
        neo4j_section["error"] = str(neo4j_results["error"])

    return {
        "phase": 4,
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": dict(dataset.manifest),
        "retrieval": {
            "seed": seed,
            "top_k": top_k,
            "k_values": list(cutoffs),
            "relevance_definition": RELEVANCE_DEFINITION,
            "strategies": strategies,
            "neo4j": neo4j_section,
        },
        "generation": dict(generation_report),
        "per_question": per_question,
    }


def write_dataset_artifact(dataset: EvaluationDataset, path: Path) -> int:
    """Write the evaluation-only dataset, including reference answers, to JSONL."""
    rows: list[dict[str, Any]] = []
    for question in dataset.questions:
        pmid = int(question.article_id.split(":", 1)[1])
        rows.append(
            {
                "article_id": question.article_id,
                "pmid": pmid,
                "question": question.question,
                "reference_answer": dataset.references[question.article_id],
                "evaluation_only": True,
            }
        )
    return write_jsonl(path, rows)


def write_evaluation_report(
    report: Mapping[str, Any],
    *,
    output_path: Path,
    per_question_path: Path,
) -> tuple[Path, Path]:
    write_json(output_path, dict(report))
    write_jsonl(per_question_path, report["per_question"])
    return output_path, per_question_path


def detect_reference_leakage(
    payload: object,
    references: Mapping[str, str],
    *,
    min_length: int = 40,
) -> tuple[str, ...]:
    """Return Article IDs whose full reference text appears in the payload."""
    serialized = json.dumps(payload, ensure_ascii=False)
    leaked: list[str] = []
    for article_id, reference in references.items():
        text = reference.strip()
        if len(text) >= min_length and text in serialized:
            leaked.append(article_id)
    return tuple(leaked)
