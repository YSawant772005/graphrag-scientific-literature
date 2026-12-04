"""Phase 4 evaluation dataset preparation with strict reference isolation."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from sci_graphrag.retrieval import EvaluationQuestion

REFERENCE_FIELD = "long_answer"


@dataclass(frozen=True)
class ExcludedQuestion:
    """A PubMedQA row that cannot be used, with a stable reason code."""

    pmid: int | None
    reason: str
    detail: str


@dataclass(frozen=True)
class EvaluationDataset:
    """Retrieval questions and separately held evaluation-only references.

    ``questions`` contains only the Article identifier and question text. Reference
    answers are available through ``references`` and must be used only by metric code
    after retrieval and generation have completed.
    """

    questions: tuple[EvaluationQuestion, ...]
    references: Mapping[str, str]
    manifest: Mapping[str, Any]

    def reference_for(self, article_id: str) -> str | None:
        return self.references.get(article_id)


def _coerce_pmid(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    try:
        pmid = int(value)
    except (TypeError, ValueError):
        return None
    return pmid if pmid > 0 else None


def _validate_sample_size(sample_size: int) -> None:
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size <= 0:
        raise ValueError("sample_size must be a positive integer.")


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")


def prepare_evaluation_dataset(
    records: Sequence[Mapping[str, Any]],
    chunkable_pmids: set[int],
    articles_by_pmid: Mapping[int, Mapping[str, Any]],
    *,
    sample_size: int = 200,
    seed: int = 42,
    reference_field: str = REFERENCE_FIELD,
) -> EvaluationDataset:
    """Match PubMedQA rows to the corpus and sample deterministically.

    Only ``pubid``, ``question``, and the configured reference field are read from a
    PubMedQA record. ``context`` and ``final_decision`` are never inspected. Every row
    that cannot be used is retained in the manifest with a reason.
    """
    _validate_sample_size(sample_size)
    _validate_seed(seed)
    if not reference_field:
        raise ValueError("reference_field must be a non-empty string.")

    exclusions: list[ExcludedQuestion] = []
    eligible: list[EvaluationQuestion] = []
    references: dict[str, str] = {}
    seen_pmids: set[int] = set()
    corpus_match_count = 0
    chunkable_match_count = 0

    for index, record in enumerate(records, start=1):
        pmid = _coerce_pmid(record.get("pubid"))
        if pmid is None:
            exclusions.append(
                ExcludedQuestion(None, "invalid_pmid", f"record {index} has no usable pubid")
            )
            continue
        if pmid in seen_pmids:
            exclusions.append(
                ExcludedQuestion(pmid, "duplicate_pmid", "PMID appears more than once")
            )
            continue
        seen_pmids.add(pmid)

        article = articles_by_pmid.get(pmid)
        if article is None:
            exclusions.append(
                ExcludedQuestion(
                    pmid,
                    "unmatched_corpus_article",
                    "PMID is not present in the 5,000-article corpus",
                )
            )
            continue
        corpus_match_count += 1
        if pmid not in chunkable_pmids:
            retraction = bool(article.get("retraction_flag"))
            reason = "retraction_excluded" if retraction else "not_chunkable"
            detail = (
                "article was excluded during Phase 1 retraction screening"
                if retraction
                else "article has no retrievable Phase 1 chunks"
            )
            exclusions.append(ExcludedQuestion(pmid, reason, detail))
            continue
        chunkable_match_count += 1

        question = record.get("question")
        if not isinstance(question, str) or not question.strip():
            exclusions.append(
                ExcludedQuestion(pmid, "invalid_question", "question is missing or blank")
            )
            continue
        reference = record.get(reference_field)
        if not isinstance(reference, str) or not reference.strip():
            exclusions.append(
                ExcludedQuestion(
                    pmid,
                    "missing_reference_answer",
                    f"{reference_field} is missing or blank",
                )
            )
            continue

        article_id = f"pmid:{pmid}"
        eligible.append(EvaluationQuestion(article_id=article_id, question=question.strip()))
        references[article_id] = reference.strip()

    eligible.sort(key=lambda item: item.article_id)
    if len(eligible) < sample_size:
        raise ValueError(f"Need {sample_size} eligible PubMedQA questions; found {len(eligible)}.")

    sampled = tuple(random.Random(seed).sample(eligible, sample_size))
    sampled_references = {
        question.article_id: references[question.article_id] for question in sampled
    }
    question_payload = "\n".join(
        f"{question.article_id}\t{question.question}\t{sampled_references[question.article_id]}"
        for question in sampled
    )
    excluded_by_reason: dict[str, int] = {}
    for exclusion in exclusions:
        excluded_by_reason[exclusion.reason] = excluded_by_reason.get(exclusion.reason, 0) + 1

    manifest: dict[str, Any] = {
        "phase": 4,
        "dataset": "PubMedQA pqa_labeled (evaluation-only artifact)",
        "source_file": "data/evaluation/pubmedqa_eval.jsonl",
        "reference_field": reference_field,
        "seed": seed,
        "requested_sample_size": sample_size,
        "evaluation_record_count": len(records),
        "corpus_article_count": len(chunkable_pmids),
        "corpus_match_count": corpus_match_count,
        "chunkable_match_count": chunkable_match_count,
        "eligible_count": len(eligible),
        "sampled_count": len(sampled),
        "excluded_count": len(exclusions),
        "excluded_by_reason": excluded_by_reason,
        "exclusions": [asdict(exclusion) for exclusion in exclusions],
        "sampling_method": (
            "eligible questions sorted by article_id; "
            "random.Random(seed).sample(eligible, sample_size)"
        ),
        "questions_sha256": hashlib.sha256(question_payload.encode("utf-8")).hexdigest(),
    }
    return EvaluationDataset(
        questions=sampled,
        references=sampled_references,
        manifest=manifest,
    )
