"""Generation metrics (ROUGE-L and BERTScore) with evaluation-only references."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sci_graphrag.io import read_jsonl


class GenerationMetricError(RuntimeError):
    """Raised when a generation metric cannot be computed."""


@dataclass(frozen=True)
class GenerationPrediction:
    """One generated answer, without any reference answer text."""

    article_id: str
    question: str
    mode: str
    answer: str | None
    provider: str | None = None
    model: str | None = None


BertScoreFunction = Callable[..., Sequence[float]]


def load_generation_predictions(path: Path) -> tuple[GenerationPrediction, ...]:
    """Load externally produced answers from JSONL.

    Expected fields are ``article_id``, ``question``, ``mode``, and ``answer``.
    A missing or blank answer is retained as ``None`` rather than fabricated.
    """
    predictions: list[GenerationPrediction] = []
    seen: set[tuple[str, str]] = set()
    for line_number, row in enumerate(read_jsonl(path), start=1):
        article_id = row.get("article_id")
        question = row.get("question")
        mode = row.get("mode")
        if not isinstance(article_id, str) or not article_id:
            raise ValueError(f"Prediction line {line_number} has no valid article_id.")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Prediction line {line_number} has no valid question.")
        if not isinstance(mode, str) or not mode:
            raise ValueError(f"Prediction line {line_number} has no valid mode.")
        key = (article_id, mode)
        if key in seen:
            raise ValueError(f"Duplicate prediction for {article_id!r} and mode {mode!r}.")
        seen.add(key)
        raw_answer = row.get("answer")
        if raw_answer is not None and not isinstance(raw_answer, str):
            raise ValueError(f"Prediction line {line_number} has a non-string answer.")
        answer = raw_answer.strip() if isinstance(raw_answer, str) else None
        if not answer:
            answer = None
        provider = row.get("provider")
        model = row.get("model")
        predictions.append(
            GenerationPrediction(
                article_id=article_id,
                question=question.strip(),
                mode=mode,
                answer=answer,
                provider=provider if isinstance(provider, str) else None,
                model=model if isinstance(model, str) else None,
            )
        )
    return tuple(predictions)


def rouge_l_score(
    answer: str | None,
    reference: str | None,
    *,
    use_stemmer: bool = True,
) -> float | None:
    """Return ROUGE-L F-measure, or ``None`` when either text is unavailable."""
    if not isinstance(answer, str) or not answer.strip():
        return None
    if not isinstance(reference, str) or not reference.strip():
        return None
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=use_stemmer)
    return float(scorer.score(reference, answer)["rougeL"].fmeasure)


def _missing_reason(answer: str | None, reference: str | None) -> str | None:
    if not isinstance(answer, str) or not answer.strip():
        return "missing_generated_answer"
    if not isinstance(reference, str) or not reference.strip():
        return "missing_reference_answer"
    return None


def evaluate_rouge_l(
    predictions: Sequence[GenerationPrediction],
    references: Mapping[str, str],
    *,
    use_stemmer: bool = True,
) -> dict[str, Any]:
    """Score every prediction and aggregate the available ROUGE-L values."""
    per_prediction: list[dict[str, Any]] = []
    available: list[float] = []
    missing = 0
    for prediction in predictions:
        reference = references.get(prediction.article_id)
        score = rouge_l_score(prediction.answer, reference, use_stemmer=use_stemmer)
        reason = _missing_reason(prediction.answer, reference)
        if score is None:
            missing += 1
        else:
            available.append(score)
        per_prediction.append(
            {
                "article_id": prediction.article_id,
                "mode": prediction.mode,
                "rouge_l": score,
                "missing_reason": reason,
            }
        )
    return {
        "metric": "rougeL",
        "use_stemmer": use_stemmer,
        "available": len(available),
        "missing": missing,
        "mean": sum(available) / len(available) if available else None,
        "per_prediction": per_prediction,
    }


def _default_bertscore_score_fn(
    candidates: Sequence[str],
    references: Sequence[str],
    *,
    model_type: str,
    batch_size: int,
) -> Sequence[float]:
    from bert_score import score as bert_score

    _, _, f1 = bert_score(
        list(candidates),
        list(references),
        model_type=model_type,
        batch_size=batch_size,
        verbose=False,
    )
    values = f1.tolist() if hasattr(f1, "tolist") else list(f1)
    return [float(value) for value in values]


def evaluate_bertscore(
    predictions: Sequence[GenerationPrediction],
    references: Mapping[str, str],
    *,
    model_type: str,
    batch_size: int = 16,
    score_fn: BertScoreFunction | None = None,
) -> dict[str, Any]:
    """Score available prediction/reference pairs with BERTScore F1.

    ``score_fn`` is injectable so unit tests can verify the metric pipeline without
    downloading a model. The default implementation calls the ``bert-score`` package.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    available_pairs: list[tuple[GenerationPrediction, str]] = []
    per_prediction: list[dict[str, Any]] = []
    for prediction in predictions:
        reference = references.get(prediction.article_id)
        reason = _missing_reason(prediction.answer, reference)
        if reason is None and prediction.answer is not None and reference is not None:
            available_pairs.append((prediction, reference))
        per_prediction.append(
            {
                "article_id": prediction.article_id,
                "mode": prediction.mode,
                "bertscore_f1": None,
                "missing_reason": reason,
            }
        )

    if not available_pairs:
        return {
            "metric": "bertscore_f1",
            "model_type": model_type,
            "status": "no_available_predictions",
            "available": 0,
            "missing": len(predictions),
            "mean": None,
            "per_prediction": per_prediction,
        }

    scorer = score_fn or _default_bertscore_score_fn
    try:
        values = scorer(
            [prediction.answer or "" for prediction, _ in available_pairs],
            [reference for _, reference in available_pairs],
            model_type=model_type,
            batch_size=batch_size,
        )
        scores = [float(value) for value in values]
    except Exception as exc:
        raise GenerationMetricError(f"BERTScore failed: {exc}") from exc

    if len(scores) != len(available_pairs):
        raise GenerationMetricError(
            f"BERTScore returned {len(scores)} scores for {len(available_pairs)} pairs."
        )
    if not all(math.isfinite(score) for score in scores):
        raise GenerationMetricError("BERTScore returned a non-finite value.")

    by_key = {
        (prediction.article_id, prediction.mode): score
        for (prediction, _), score in zip(available_pairs, scores, strict=True)
    }
    for item in per_prediction:
        item["bertscore_f1"] = by_key.get((item["article_id"], item["mode"]))
    return {
        "metric": "bertscore_f1",
        "model_type": model_type,
        "status": "ok",
        "available": len(scores),
        "missing": len(predictions) - len(scores),
        "mean": sum(scores) / len(scores),
        "per_prediction": per_prediction,
    }


def evaluate_generation(
    predictions: Sequence[GenerationPrediction],
    references: Mapping[str, str],
    *,
    bert_model: str,
    include_bertscore: bool = True,
    bertscore_score_fn: BertScoreFunction | None = None,
) -> dict[str, Any]:
    """Build a generation-evaluation report without exposing reference text."""
    if not predictions:
        return {
            "evaluated": False,
            "prediction_count": 0,
            "reason": "No generated answers were supplied.",
            "configuration": None,
            "rouge_l": None,
            "bertscore": None,
            "per_prediction": [],
        }

    rouge = evaluate_rouge_l(predictions, references)
    if include_bertscore:
        try:
            bertscore = evaluate_bertscore(
                predictions,
                references,
                model_type=bert_model,
                score_fn=bertscore_score_fn,
            )
        except GenerationMetricError as exc:
            bertscore = {
                "metric": "bertscore_f1",
                "model_type": bert_model,
                "status": "failed",
                "error": str(exc),
                "available": 0,
                "missing": len(predictions),
                "mean": None,
                "per_prediction": [],
            }
    else:
        bertscore = {
            "metric": "bertscore_f1",
            "model_type": bert_model,
            "status": "skipped",
            "available": 0,
            "missing": len(predictions),
            "mean": None,
            "per_prediction": [],
        }

    rouge_by_key = {(item["article_id"], item["mode"]): item for item in rouge["per_prediction"]}
    bert_by_key = {
        (item["article_id"], item["mode"]): item for item in bertscore.get("per_prediction", [])
    }
    per_prediction: list[dict[str, Any]] = []
    for prediction in predictions:
        key = (prediction.article_id, prediction.mode)
        rouge_item = rouge_by_key[key]
        bert_item = bert_by_key.get(key, {})
        per_prediction.append(
            {
                "article_id": prediction.article_id,
                "question": prediction.question,
                "mode": prediction.mode,
                "answer": prediction.answer,
                "provider": prediction.provider,
                "model": prediction.model,
                "rouge_l": rouge_item["rouge_l"],
                "bertscore_f1": bert_item.get("bertscore_f1"),
                "missing_reason": rouge_item["missing_reason"],
            }
        )

    evaluated = rouge["available"] > 0
    return {
        "evaluated": evaluated,
        "prediction_count": len(predictions),
        "scored_prediction_count": rouge["available"],
        "reason": (
            None
            if evaluated
            else "No generated answer could be scored because answers or references were missing."
        ),
        "configuration": {
            "bert_score_model": bert_model,
            "include_bertscore": include_bertscore,
            "providers": sorted(
                {prediction.provider for prediction in predictions if prediction.provider}
            ),
            "models": sorted({prediction.model for prediction in predictions if prediction.model}),
        },
        "rouge_l": rouge,
        "bertscore": bertscore,
        "per_prediction": per_prediction,
    }
