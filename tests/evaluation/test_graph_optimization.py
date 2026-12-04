"""Tests for the Phase 4.2 experimental graph-retrieval strategies."""

from __future__ import annotations

import math

import pytest

from sci_graphrag.evaluation.graph_optimization import (
    Candidate,
    EntityStatistics,
    GraphOptimizationError,
    apply_relevance_gate,
    candidate_score,
    deduplicate_candidates,
    entity_statistics_from_counts,
    paired_bootstrap_difference,
    run_strategy,
    select_gate_threshold,
    select_graph_candidates,
    split_questions,
    summarize_rank_changes,
)
from sci_graphrag.retrieval import EvaluationQuestion


def _seed(chunk_id: str, article_id: str = "pmid:1", similarity: float = 0.8) -> Candidate:
    return Candidate(
        chunk_id=chunk_id,
        article_id=article_id,
        similarity=similarity,
        origin="vector",
        source_seed_ids=(chunk_id,),
    )


def _graph(
    chunk_id: str,
    entities: tuple[str, ...],
    *,
    similarity: float = 0.2,
    article_id: str = "pmid:2",
    seed_id: str = "1:semantic:0000",
) -> Candidate:
    return Candidate(
        chunk_id=chunk_id,
        article_id=article_id,
        similarity=similarity,
        origin="graph",
        graph_distance=2,
        shared_entities=entities,
        source_seed_ids=(seed_id,),
    )


def _stats() -> EntityStatistics:
    return EntityStatistics(
        corpus_chunk_count=1000,
        document_frequency={
            "patients": 900,
            "study": 800,
            "results": 700,
            "rare": 1,
            "mid": 10,
        },
    )


def test_idf_decreases_with_document_frequency_and_treats_unknown_as_generic() -> None:
    stats = _stats()
    assert stats.max_idf == pytest.approx(math.log(1001 / 2) + 1)
    assert stats.idf("rare") > stats.idf("mid") > stats.idf("patients")
    assert stats.idf("patients") == stats.idf_for_df(900)
    assert stats.idf("not-in-graph") == stats.idf_for_df(1000)
    assert stats.entity_count == 5


def test_entity_statistics_validation() -> None:
    with pytest.raises(GraphOptimizationError):
        EntityStatistics(0, {})
    with pytest.raises(GraphOptimizationError):
        EntityStatistics(True, {})  # type: ignore[arg-type]
    with pytest.raises(GraphOptimizationError):
        EntityStatistics(10, {"entity": -1})
    with pytest.raises(GraphOptimizationError):
        EntityStatistics(10, {"entity": 11})
    with pytest.raises(GraphOptimizationError):
        EntityStatistics(10, {"": 1})
    with pytest.raises(GraphOptimizationError):
        _stats().idf_for_df(-1)


def test_idf_support_prefers_specific_entities_and_is_bounded() -> None:
    stats = _stats()
    generic_only = stats.idf_support(("patients", "study", "results"))
    specific = stats.idf_support(("rare",))
    two_specific = stats.idf_support(("rare", "mid"))
    assert 0.0 <= generic_only < specific < two_specific < 1.0
    assert stats.idf_support(()) == 0.0
    assert stats.idf_support(("rare", "rare", "")) == specific  # type: ignore[arg-type]


def test_candidate_validation_rejects_inconsistent_provenance() -> None:
    with pytest.raises(GraphOptimizationError):
        Candidate("", "pmid:1", 0.5, "vector")
    with pytest.raises(GraphOptimizationError):
        Candidate("1:semantic:0000", "", 0.5, "vector")
    with pytest.raises(GraphOptimizationError):
        Candidate("1:semantic:0000", "pmid:1", math.nan, "vector")
    with pytest.raises(GraphOptimizationError):
        Candidate("1:semantic:0000", "pmid:1", 1.2, "vector")
    with pytest.raises(GraphOptimizationError):
        Candidate("1:semantic:0000", "pmid:1", 0.5, "vector", graph_distance=2)
    with pytest.raises(GraphOptimizationError):
        Candidate("1:semantic:0000", "pmid:1", 0.5, "vector", shared_entities=("x",))
    with pytest.raises(GraphOptimizationError):
        Candidate("1:semantic:0000", "pmid:1", 0.5, "graph", graph_distance=0)
    with pytest.raises(GraphOptimizationError):
        Candidate("1:semantic:0000", "pmid:1", 0.5, "graph", shared_entities=())
    with pytest.raises(GraphOptimizationError):
        Candidate("1:semantic:0000", "pmid:1", 0.5, "graph", shared_entities=("x",))


def test_candidate_score_matches_production_and_idf_formulas() -> None:
    seed = _seed("1:semantic:0000", similarity=0.5)
    graph = _graph("2:semantic:0000", ("rare",), similarity=0.2)

    assert candidate_score(seed, support_mode="count") == pytest.approx((0.75 + 1.0) / 3.0)
    assert candidate_score(graph, support_mode="count") == pytest.approx(
        ((0.2 + 1.0) / 2.0 + 1.0 / 3.0 + 0.5) / 3.0
    )
    assert candidate_score(graph, support_mode="none") == pytest.approx(
        ((0.2 + 1.0) / 2.0 + 1.0 / 3.0) / 3.0
    )
    # A singleton df=1 entity has the maximum IDF, so IDF support equals the
    # production count support. Generic entities reduce the IDF support instead.
    assert candidate_score(graph, support_mode="idf", stats=_stats()) == pytest.approx(
        candidate_score(graph, support_mode="count")
    )
    generic = _graph("3:semantic:0000", ("patients", "study", "results"), similarity=0.2)
    assert candidate_score(generic, support_mode="idf", stats=_stats()) < candidate_score(
        generic, support_mode="count"
    )
    with pytest.raises(GraphOptimizationError):
        candidate_score(graph, support_mode="idf")
    with pytest.raises(GraphOptimizationError):
        candidate_score(graph, support_mode="bogus")  # type: ignore[arg-type]


def test_idf_support_prevents_generic_entities_from_outweighing_specific_ones() -> None:
    stats = _stats()
    generic = _graph("2:semantic:0000", ("patients", "study", "results"), similarity=0.4)
    specific = _graph("3:semantic:0000", ("rare",), similarity=0.4)
    assert candidate_score(specific, support_mode="idf", stats=stats) > candidate_score(
        generic, support_mode="idf", stats=stats
    )


def test_selection_modes_order_candidates_differently() -> None:
    stats = _stats()
    generic = _graph("a", ("patients", "study", "results"))
    specific = _graph("b", ("rare",))
    medium = _graph("c", ("mid", "patients"))

    production = select_graph_candidates([specific, generic, medium], limit=2, mode="production")
    assert [item.chunk_id for item in production] == ["a", "c"]

    idf = select_graph_candidates([specific, generic, medium], limit=2, mode="idf", stats=stats)
    assert [item.chunk_id for item in idf] == ["b", "c"]

    with pytest.raises(GraphOptimizationError):
        select_graph_candidates([specific], limit=0, mode="production")
    with pytest.raises(GraphOptimizationError):
        select_graph_candidates([specific], limit=1, mode="idf")
    with pytest.raises(GraphOptimizationError):
        select_graph_candidates([_seed("x")], limit=1, mode="production")


def test_relevance_gate_boundaries_and_validation() -> None:
    candidates = [
        _graph("a", ("rare",), similarity=0.49),
        _graph("b", ("rare",), similarity=0.5),
        _graph("c", ("rare",), similarity=0.75),
    ]
    admitted, rejected = apply_relevance_gate(candidates, 0.5)
    assert [item.chunk_id for item in admitted] == ["b", "c"]
    assert rejected == 1

    for invalid in (-0.1, 1.1, math.nan, True, "0.5"):
        with pytest.raises(GraphOptimizationError):
            apply_relevance_gate(candidates, invalid)  # type: ignore[arg-type]


def test_run_strategy_vector_only_returns_seed_order_and_deduplicates() -> None:
    seeds = [_seed("1:semantic:0000", similarity=0.6), _seed("1:semantic:0001", similarity=0.7)]
    outcome = run_strategy(
        seeds,
        [],
        name="vector_only",
        support_mode="none",
        top_k=5,
    )
    assert [item.chunk_id for item in outcome.ranked] == [
        "1:semantic:0001",
        "1:semantic:0000",
    ]
    assert outcome.graph_additions == 0
    assert outcome.graph_candidates_considered == 0
    assert outcome.mean_admitted_graph_similarity is None


def test_run_strategy_production_ranking_reproduces_formula() -> None:
    seeds = [_seed("1:semantic:0000", similarity=0.9)]
    graph = [_graph("2:semantic:0000", ("patients", "study"), similarity=0.2)]
    outcome = run_strategy(
        seeds,
        graph,
        name="graph_production",
        support_mode="count",
        top_k=2,
    )
    expected_seed = ((0.9 + 1.0) / 2.0 + 1.0) / 3.0
    expected_graph = ((0.2 + 1.0) / 2.0 + 1.0 / 3.0 + 2.0 / 3.0) / 3.0
    assert [item.chunk_id for item in outcome.ranked] == [
        "1:semantic:0000",
        "2:semantic:0000",
    ]
    assert outcome.ranked[0].score == pytest.approx(expected_seed)
    assert outcome.ranked[1].score == pytest.approx(expected_graph)
    assert outcome.graph_additions == 1


def test_run_strategy_gate_filters_graph_candidates_but_keeps_seeds() -> None:
    seeds = [_seed("1:semantic:0000", similarity=0.9)]
    graph = [
        _graph("2:semantic:0000", ("rare",), similarity=0.2),
        _graph("3:semantic:0000", ("rare",), similarity=0.7),
    ]
    outcome = run_strategy(
        seeds,
        graph,
        name="graph_gate",
        support_mode="count",
        top_k=5,
        gate_threshold=0.5,
    )
    assert [item.chunk_id for item in outcome.ranked] == ["1:semantic:0000", "3:semantic:0000"]
    assert outcome.graph_candidates_considered == 2
    assert outcome.graph_candidates_admitted == 1
    assert outcome.graph_candidates_rejected == 1
    assert outcome.mean_admitted_graph_similarity == pytest.approx(0.7)


def test_run_strategy_excludes_seed_duplicates_and_empty_graph_equals_vector_only() -> None:
    seeds = [_seed("1:semantic:0000"), _seed("1:semantic:0000", similarity=0.4)]
    graph = [_graph("1:semantic:0000", ("rare",)), _graph("2:semantic:0000", ("rare",))]
    outcome = run_strategy(
        seeds,
        graph,
        name="graph_production",
        support_mode="count",
        top_k=5,
    )
    assert [item.chunk_id for item in outcome.ranked] == ["1:semantic:0000", "2:semantic:0000"]

    empty = run_strategy(
        seeds,
        [],
        name="graph_production",
        support_mode="count",
        top_k=5,
    )
    assert [item.chunk_id for item in empty.ranked] == ["1:semantic:0000"]


def test_run_strategy_invalid_inputs() -> None:
    seed = [_seed("1:semantic:0000")]
    with pytest.raises(GraphOptimizationError):
        run_strategy(seed, [], name="x", support_mode="count", top_k=0)
    with pytest.raises(GraphOptimizationError):
        run_strategy(seed, [], name="x", support_mode="count", max_expanded=0)
    with pytest.raises(GraphOptimizationError):
        run_strategy(seed, [], name="", support_mode="count")
    with pytest.raises(GraphOptimizationError):
        run_strategy(seed, [], name="x", support_mode="idf")
    with pytest.raises(GraphOptimizationError):
        run_strategy(seed, [], name="x", support_mode="count", selection_mode="idf")
    with pytest.raises(GraphOptimizationError):
        run_strategy([_graph("2:semantic:0000", ("rare",))], [], name="x", support_mode="count")
    with pytest.raises(GraphOptimizationError):
        run_strategy(seed, [_seed("2:semantic:0000")], name="x", support_mode="count")


def test_deduplicate_candidates_respects_seen_ids() -> None:
    candidates = [
        _seed("1:semantic:0000"),
        _seed("2:semantic:0000"),
        _seed("1:semantic:0000"),
        _seed("3:semantic:0000"),
    ]
    kept = deduplicate_candidates(candidates, seen_chunk_ids={"2:semantic:0000"})
    assert [item.chunk_id for item in kept] == ["1:semantic:0000", "3:semantic:0000"]


def test_split_questions_is_deterministic_disjoint_and_balanced() -> None:
    questions = tuple(
        EvaluationQuestion(article_id=f"pmid:{index}", question=f"Question {index}?")
        for index in range(1, 11)
    )
    first = split_questions(questions, dev_fraction=0.5, seed=7)
    second = split_questions(questions, dev_fraction=0.5, seed=7)
    assert first == second
    assert len(first.development) == 5
    assert len(first.holdout) == 5
    assert {item.article_id for item in first.development}.isdisjoint(
        item.article_id for item in first.holdout
    )
    assert [item.article_id for item in first.development] == sorted(
        item.article_id for item in first.development
    )
    assert len(first.development) + len(first.holdout) == len(questions)


def test_split_questions_rejects_invalid_inputs() -> None:
    questions = tuple(
        EvaluationQuestion(article_id=f"pmid:{index}", question="q") for index in range(2)
    )
    with pytest.raises(GraphOptimizationError):
        split_questions((questions[0],))
    with pytest.raises(GraphOptimizationError):
        split_questions(questions, dev_fraction=0.0)
    with pytest.raises(GraphOptimizationError):
        split_questions(questions, dev_fraction=1.0)
    with pytest.raises(GraphOptimizationError):
        split_questions(questions, seed=True)  # type: ignore[arg-type]
    with pytest.raises(GraphOptimizationError):
        split_questions((questions[0], questions[0]))


def test_select_gate_threshold_uses_dev_order_and_conservative_ties() -> None:
    metrics = [
        (0.0, {"mrr": 0.40, "recall_at_10": 0.90, "mean_graph_additions": 8.0}),
        (0.4, {"mrr": 0.60, "recall_at_10": 0.95, "mean_graph_additions": 2.0}),
        (0.6, {"mrr": 0.60, "recall_at_10": 0.95, "mean_graph_additions": 1.0}),
        (0.8, {"mrr": 0.60, "recall_at_10": 0.94, "mean_graph_additions": 0.0}),
    ]
    assert select_gate_threshold(metrics) == 0.6
    with pytest.raises(GraphOptimizationError):
        select_gate_threshold([])
    with pytest.raises(GraphOptimizationError):
        select_gate_threshold([(math.inf, {"mrr": 1.0})])


def test_paired_bootstrap_is_deterministic_and_bounded() -> None:
    baseline = [0.0, 0.0, 0.0, 0.0]
    strategy = [1.0, 1.0, 1.0, 1.0]
    result = paired_bootstrap_difference(baseline, strategy, resamples=200, seed=3)
    assert result["observed"] == pytest.approx(1.0)
    assert result["lower"] == pytest.approx(1.0)
    assert result["upper"] == pytest.approx(1.0)
    repeated = paired_bootstrap_difference(baseline, strategy, resamples=200, seed=3)
    assert repeated == result

    mixed = paired_bootstrap_difference(
        [0.0, 1.0, 0.5, 0.25],
        [1.0, 1.0, 0.75, 0.25],
        resamples=500,
        seed=11,
    )
    assert mixed["lower"] <= mixed["observed"] <= mixed["upper"]


def test_paired_bootstrap_validation() -> None:
    with pytest.raises(GraphOptimizationError):
        paired_bootstrap_difference([], [])
    with pytest.raises(GraphOptimizationError):
        paired_bootstrap_difference([1.0], [1.0, 2.0])
    with pytest.raises(GraphOptimizationError):
        paired_bootstrap_difference([1.0], [2.0], resamples=0)
    with pytest.raises(GraphOptimizationError):
        paired_bootstrap_difference([1.0], [2.0], confidence=1.0)
    with pytest.raises(GraphOptimizationError):
        paired_bootstrap_difference([1.0], [2.0], seed=True)  # type: ignore[arg-type]


def test_entity_statistics_from_counts_validates_rows() -> None:
    stats = entity_statistics_from_counts(
        10,
        [
            {"name": "rare", "df": 1},
            {"name": "patients", "df": 9},
        ],
    )
    assert stats.corpus_chunk_count == 10
    assert stats.entity_count == 2
    assert stats.idf("rare") > stats.idf("patients")

    with pytest.raises(GraphOptimizationError):
        entity_statistics_from_counts(0, [])
    for bad_rows in (
        [{"name": "", "df": 1}],
        [{"name": "x", "df": 0}],
        [{"name": "x", "df": True}],
        [{"name": "x", "df": 1.5}],
        [{"name": "x", "df": 11}],
        [{"name": "x", "df": 1}, {"name": "x", "df": 2}],
    ):
        with pytest.raises(GraphOptimizationError):
            entity_statistics_from_counts(10, bad_rows)


def test_summarize_rank_changes_counts_displacement_and_validation() -> None:
    baseline = [1, 2, None, 5, 3, None]
    strategy = [1, 3, 4, None, 2, None]
    summary = summarize_rank_changes(baseline, strategy)
    assert summary == {
        "improved": 2,
        "degraded": 2,
        "unchanged": 1,
        "both_missing": 1,
        "target_displaced": 1,
    }
    with pytest.raises(GraphOptimizationError):
        summarize_rank_changes([1], [1, 2])
    with pytest.raises(GraphOptimizationError):
        summarize_rank_changes([0], [1])
