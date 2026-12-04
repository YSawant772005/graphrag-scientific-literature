"""Phase 4 evaluation dataset, metrics, reporting, and visualisation."""

from sci_graphrag.evaluation.dataset import (
    EvaluationDataset,
    ExcludedQuestion,
    prepare_evaluation_dataset,
)
from sci_graphrag.evaluation.generation import (
    GenerationMetricError,
    GenerationPrediction,
    evaluate_bertscore,
    evaluate_generation,
    evaluate_rouge_l,
    load_generation_predictions,
    rouge_l_score,
)
from sci_graphrag.evaluation.metrics import (
    QuestionRetrievalResult,
    aggregate_retrieval_results,
    evaluate_retrieval_question,
    first_relevant_rank,
    recall_at_k,
    reciprocal_rank,
    unique_article_ranking,
    validate_k_values,
)
from sci_graphrag.evaluation.offline import (
    OfflineRetrievalError,
    OfflineVectorIndex,
    evaluate_offline_strategy,
    load_embedding_index,
    normalize_article_id,
)
from sci_graphrag.evaluation.report import (
    RELEVANCE_DEFINITION,
    STRATEGY_ORDER,
    build_report,
    detect_reference_leakage,
    write_dataset_artifact,
    write_evaluation_report,
)

__all__ = [
    "RELEVANCE_DEFINITION",
    "STRATEGY_ORDER",
    "EvaluationDataset",
    "ExcludedQuestion",
    "GenerationMetricError",
    "GenerationPrediction",
    "OfflineRetrievalError",
    "OfflineVectorIndex",
    "QuestionRetrievalResult",
    "aggregate_retrieval_results",
    "build_report",
    "detect_reference_leakage",
    "evaluate_bertscore",
    "evaluate_generation",
    "evaluate_offline_strategy",
    "evaluate_retrieval_question",
    "evaluate_rouge_l",
    "first_relevant_rank",
    "load_embedding_index",
    "load_generation_predictions",
    "normalize_article_id",
    "prepare_evaluation_dataset",
    "recall_at_k",
    "reciprocal_rank",
    "rouge_l_score",
    "unique_article_ranking",
    "validate_k_values",
    "write_dataset_artifact",
    "write_evaluation_report",
]
