"""Phase 4 evaluation orchestration shared by the CLI runner and tests."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sci_graphrag.config import Settings
from sci_graphrag.embeddings import SentenceTransformerEncoder
from sci_graphrag.evaluation.dataset import (
    EvaluationDataset,
    prepare_evaluation_dataset,
)
from sci_graphrag.evaluation.generation import GenerationPrediction
from sci_graphrag.evaluation.metrics import (
    QuestionRetrievalResult,
    evaluate_retrieval_question,
    validate_k_values,
)
from sci_graphrag.evaluation.offline import (
    OfflineRetrievalError,
    evaluate_offline_strategy,
    load_embedding_index,
)
from sci_graphrag.evaluation.report import STRATEGY_ORDER
from sci_graphrag.generation import AnswerGenerator, GenerationError
from sci_graphrag.graph.neo4j import Neo4jConnectionError
from sci_graphrag.io import read_jsonl
from sci_graphrag.retrieval import RetrievalError, configured_retriever

LOGGER = logging.getLogger(__name__)


def load_articles(path: Path) -> dict[int, dict[str, Any]]:
    """Load an article JSONL artifact keyed by integer PMID."""
    articles: dict[int, dict[str, Any]] = {}
    for row in read_jsonl(path):
        pmid = row.get("pmid")
        if isinstance(pmid, bool) or not isinstance(pmid, (int, str)):
            raise ValueError(f"Article record in {path} has no valid PMID.")
        try:
            key = int(pmid)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Article record in {path} has no valid PMID.") from exc
        articles[key] = row
    return articles


def load_evaluation_dataset(
    settings: Settings,
    *,
    sample_size: int = 200,
    seed: int = 42,
) -> EvaluationDataset:
    """Load the Phase 1 artifacts and prepare the Phase 4 evaluation sample."""
    evaluation_path = settings.paths.evaluation_dir / "pubmedqa_eval.jsonl"
    chunkable_path = settings.paths.processed_data_dir / "articles_chunkable.jsonl"
    all_articles_path = settings.paths.processed_data_dir / "articles_all.jsonl"
    if not evaluation_path.is_file():
        raise FileNotFoundError(f"Missing evaluation artifact: {evaluation_path}")
    if not chunkable_path.is_file():
        raise FileNotFoundError(f"Missing chunkable article artifact: {chunkable_path}")
    if not all_articles_path.is_file():
        raise FileNotFoundError(f"Missing article artifact: {all_articles_path}")

    records = list(read_jsonl(evaluation_path))
    chunkable = load_articles(chunkable_path)
    all_articles = load_articles(all_articles_path)
    return prepare_evaluation_dataset(
        records,
        set(chunkable),
        all_articles,
        sample_size=sample_size,
        seed=seed,
    )


def encode_questions(
    questions: Sequence[Any],
    settings: Settings,
    *,
    encoder: SentenceTransformerEncoder | None = None,
) -> np.ndarray:
    """Encode evaluation questions once for reuse across chunking strategies."""
    active_encoder = encoder or SentenceTransformerEncoder(settings)
    matrix = np.asarray(
        active_encoder.encode([question.question for question in questions]),
        dtype=np.float32,
    )
    expected = (len(questions), settings.embedding.dimension)
    if matrix.shape != expected:
        raise OfflineRetrievalError(
            f"Question encoder returned shape {matrix.shape}; expected {expected}."
        )
    if not np.all(np.isfinite(matrix)):
        raise OfflineRetrievalError("Question embeddings contain non-finite values.")
    return matrix


def run_offline_retrieval(
    questions: Sequence[Any],
    settings: Settings,
    *,
    k_values: Sequence[int],
    strategies: Sequence[str] = STRATEGY_ORDER,
    encoder: SentenceTransformerEncoder | None = None,
    embeddings_dir: Path | None = None,
) -> dict[str, tuple[QuestionRetrievalResult, ...]]:
    """Run exact vector retrieval for each available chunking artifact."""
    cutoffs = validate_k_values(k_values)
    query_matrix = encode_questions(questions, settings, encoder=encoder)
    directory = embeddings_dir or settings.paths.embeddings_dir
    results: dict[str, tuple[QuestionRetrievalResult, ...]] = {}
    for strategy in strategies:
        path = directory / f"embeddings_{strategy}.jsonl"
        if not path.is_file():
            LOGGER.warning("Skipping %s: missing embedding artifact %s", strategy, path)
            continue
        LOGGER.info("Evaluating %s embeddings from %s", strategy, path)
        index = load_embedding_index(
            path,
            strategy=strategy,
            expected_dimension=settings.embedding.dimension,
        )
        results[strategy] = evaluate_offline_strategy(
            questions,
            index,
            query_matrix,
            strategy=strategy,
            k_values=cutoffs,
        )
    return results


def run_neo4j_retrieval(
    questions: Sequence[Any],
    settings: Settings,
    *,
    k_values: Sequence[int],
) -> dict[str, Any]:
    """Run semantic vector and graph-expanded retrieval against Neo4j.

    Neo4j unavailability is reported rather than hidden so the offline chunking
    comparison can still complete on a machine without Docker running.
    """
    cutoffs = validate_k_values(k_values)
    top_k = max(cutoffs)
    try:
        with configured_retriever(settings) as retriever:
            vector_results: list[QuestionRetrievalResult] = []
            expanded_results: list[QuestionRetrievalResult] = []
            for question in questions:
                result = retriever.retrieve(question.question, top_k=top_k, expand_graph=True)
                vector_results.append(
                    evaluate_retrieval_question(
                        question,
                        result.vector_results,
                        strategy="semantic_neo4j",
                        mode="vector_only",
                        k_values=cutoffs,
                    )
                )
                expanded_results.append(
                    evaluate_retrieval_question(
                        question,
                        result.ranked_results,
                        strategy="semantic_neo4j",
                        mode="graph_expanded",
                        k_values=cutoffs,
                    )
                )
    except (Neo4jConnectionError, RetrievalError, OSError) as exc:
        LOGGER.warning("Neo4j retrieval evaluation unavailable: %s", exc)
        return {"attempted": True, "available": False, "error": str(exc)}
    return {
        "attempted": True,
        "available": True,
        "vector_only": tuple(vector_results),
        "graph_expanded": tuple(expanded_results),
    }


def generate_predictions(
    questions: Sequence[Any],
    settings: Settings,
    *,
    k_values: Sequence[int],
) -> tuple[GenerationPrediction, ...]:
    """Generate vector-only and graph-expanded answers for later metric scoring."""
    cutoffs = validate_k_values(k_values)
    top_k = max(cutoffs)
    predictions: list[GenerationPrediction] = []
    with configured_retriever(settings) as retriever:
        answer_service = AnswerGenerator(settings)
        for question in questions:
            result = retriever.retrieve(question.question, top_k=top_k, expand_graph=True)
            for mode, evidence in (
                ("vector_only", result.vector_results),
                ("graph_expanded", result.ranked_results),
            ):
                try:
                    answer = answer_service.generate(question.question, evidence)
                except GenerationError as exc:
                    raise GenerationError(
                        f"Generation failed for {question.article_id} ({mode}): {exc}"
                    ) from exc
                predictions.append(
                    GenerationPrediction(
                        article_id=question.article_id,
                        question=question.question,
                        mode=mode,
                        answer=answer.answer,
                        provider=answer.provider,
                        model=answer.model,
                    )
                )
    return tuple(predictions)
