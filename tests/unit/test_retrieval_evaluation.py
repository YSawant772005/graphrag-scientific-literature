"""Tests for deterministic retrieval comparison and evaluation-data isolation."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

from sci_graphrag.generation import GeneratedAnswer
from sci_graphrag.retrieval import (
    EvaluationQuestion,
    RetrievalComparison,
    RetrievalResult,
    RetrievedChunk,
    compare_retrieval,
    select_pubmedqa_questions,
)


class GuardedEvaluationRecord(Mapping[str, object]):
    def __init__(self, pubid: int, question: str) -> None:
        self.values = {
            "pubid": pubid,
            "question": question,
            "long_answer": "evaluation-only-answer",
            "final_decision": "evaluation-only-label",
            "context": {"labels": ["evaluation-only-context"]},
        }

    def __getitem__(self, key: str) -> object:
        if key in {"long_answer", "final_decision", "context"}:
            raise AssertionError(f"Evaluation-only field read: {key}")
        return self.values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.values)

    def __len__(self) -> int:
        return len(self.values)


class FakeRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self.result = result
        self.calls: list[tuple[str, int, bool]] = []

    def retrieve(self, query: str, *, top_k: int, expand_graph: bool) -> RetrievalResult:
        self.calls.append((query, top_k, expand_graph))
        return self.result


class SpyAnswerService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Sequence[RetrievedChunk]]] = []

    def generate(
        self,
        question: str,
        evidence: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer:
        self.calls.append((question, evidence))
        return GeneratedAnswer("answer", True, (), "mock", "mock-model")


def _chunk(chunk_id: str, article_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        article_id=article_id,
        text=f"evidence {chunk_id}",
        similarity_score=0.9,
        vector_index_score=0.95,
        vector_rank=1,
        graph_distance=0,
        shared_entities=(),
        source_seed_ids=(chunk_id,),
        rerank_score=0.8,
        source="vector",
    )


def test_seeded_sample_is_reproducible_and_filters_unmatched_articles() -> None:
    records = [GuardedEvaluationRecord(pmid, f"Question {pmid}") for pmid in range(1, 14)]
    articles = {f"pmid:{pmid}" for pmid in range(1, 13)}

    first = select_pubmedqa_questions(records, articles, sample_size=5, seed=42)
    second = select_pubmedqa_questions(records, articles, sample_size=5, seed=42)

    assert first == second
    assert len(first) == 5
    assert all(item.article_id != "pmid:13" for item in first)
    assert all(isinstance(item, EvaluationQuestion) for item in first)


def test_evaluation_labels_never_reach_retrieval_or_generation() -> None:
    records = [GuardedEvaluationRecord(1, "question without labels")]
    questions = select_pubmedqa_questions(records, {"pmid:1"}, sample_size=1)
    vector = _chunk("1:semantic:0000", "pmid:1")
    graph = RetrievedChunk(
        chunk_id="2:semantic:0000",
        article_id="pmid:2",
        text="additional evidence",
        similarity_score=0.8,
        vector_index_score=None,
        vector_rank=None,
        graph_distance=2,
        shared_entities=("entity",),
        source_seed_ids=(vector.chunk_id,),
        rerank_score=0.6,
        source="graph",
    )
    result = RetrievalResult(
        query=questions[0].question,
        vector_results=(vector,),
        graph_expanded_results=(graph,),
        ranked_results=(vector, graph),
    )
    retriever = FakeRetriever(result)
    generator = SpyAnswerService()

    comparison: tuple[RetrievalComparison, ...] = compare_retrieval(
        questions,
        retriever,  # type: ignore[arg-type]
        top_k=2,
        answer_service=generator,
    )

    assert retriever.calls == [("question without labels", 2, True)]
    assert len(generator.calls) == 2
    assert all(question == "question without labels" for question, _ in generator.calls)
    assert all(
        "evaluation-only" not in repr((question, evidence))
        for question, evidence in generator.calls
    )
    assert comparison[0].vector_target_hit
    assert comparison[0].expanded_target_hit
    assert comparison[0].graph_additions == (graph,)
