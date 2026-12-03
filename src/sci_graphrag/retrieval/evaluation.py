"""Reproducible, evaluation-only comparison of vector and graph retrieval."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from sci_graphrag.generation.answer import GeneratedAnswer
from sci_graphrag.retrieval.retriever import (
    GraphRAGRetriever,
    RetrievalResult,
    RetrievedChunk,
)


@dataclass(frozen=True)
class EvaluationQuestion:
    """A PubMedQA question and its matched Article identifier, without labels."""

    article_id: str
    question: str


class AnswerService(Protocol):
    def generate(
        self,
        question: str,
        evidence: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer: ...


@dataclass(frozen=True)
class RetrievalComparison:
    """Paired retrieval evidence and optional generation outputs for one question."""

    article_id: str
    question: str
    vector_chunks: tuple[RetrievedChunk, ...]
    graph_additions: tuple[RetrievedChunk, ...]
    expanded_chunks: tuple[RetrievedChunk, ...]
    vector_target_hit: bool
    expanded_target_hit: bool
    vector_answer: GeneratedAnswer | None
    expanded_answer: GeneratedAnswer | None


def select_pubmedqa_questions(
    records: Sequence[Mapping[str, object]],
    article_ids: set[str],
    *,
    sample_size: int = 10,
    seed: int = 42,
) -> tuple[EvaluationQuestion, ...]:
    """Select eligible PubMedQA question/PMID pairs deterministically.

    Only ``pubid`` and ``question`` are read from each record. Evaluation answers
    and context labels are deliberately excluded from the returned value.
    """
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size <= 0:
        raise ValueError("sample_size must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    eligible: list[EvaluationQuestion] = []
    seen_article_ids: set[str] = set()
    for record in records:
        pubid = record.get("pubid")
        question = record.get("question")
        if isinstance(pubid, bool) or not isinstance(pubid, (str, int)):
            continue
        article_id = f"pmid:{pubid}"
        if article_id not in article_ids:
            continue
        if article_id in seen_article_ids:
            raise ValueError(f"Duplicate PubMedQA PMID in evaluation data: {article_id}.")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"PubMedQA record for {article_id} has an invalid question.")
        seen_article_ids.add(article_id)
        eligible.append(EvaluationQuestion(article_id=article_id, question=question.strip()))

    if len(eligible) < sample_size:
        raise ValueError(f"Need {sample_size} eligible PubMedQA questions; found {len(eligible)}.")
    eligible.sort(key=lambda item: item.article_id)
    return tuple(random.Random(seed).sample(eligible, sample_size))


def compare_retrieval(
    questions: Sequence[EvaluationQuestion],
    retriever: GraphRAGRetriever,
    *,
    top_k: int = 5,
    answer_service: AnswerService | None = None,
) -> tuple[RetrievalComparison, ...]:
    """Compare vector-only evidence with graph-augmented evidence.

    The evaluation target PMID is used only to calculate a retrieval-hit proxy.
    It is not passed to the retriever or answer service.
    """
    comparisons: list[RetrievalComparison] = []
    for item in questions:
        result: RetrievalResult = retriever.retrieve(
            item.question,
            top_k=top_k,
            expand_graph=True,
        )
        vector_chunks = result.vector_results[:top_k]
        expanded_chunks = result.ranked_results[:top_k]
        vector_ids = {chunk.chunk_id for chunk in vector_chunks}
        graph_additions = tuple(
            chunk for chunk in expanded_chunks if chunk.chunk_id not in vector_ids
        )
        vector_answer = (
            answer_service.generate(item.question, vector_chunks)
            if answer_service is not None
            else None
        )
        expanded_answer = (
            answer_service.generate(item.question, expanded_chunks)
            if answer_service is not None
            else None
        )
        comparisons.append(
            RetrievalComparison(
                article_id=item.article_id,
                question=item.question,
                vector_chunks=vector_chunks,
                graph_additions=graph_additions,
                expanded_chunks=expanded_chunks,
                vector_target_hit=any(
                    chunk.article_id == item.article_id for chunk in vector_chunks
                ),
                expanded_target_hit=any(
                    chunk.article_id == item.article_id for chunk in expanded_chunks
                ),
                vector_answer=vector_answer,
                expanded_answer=expanded_answer,
            )
        )
    return tuple(comparisons)
