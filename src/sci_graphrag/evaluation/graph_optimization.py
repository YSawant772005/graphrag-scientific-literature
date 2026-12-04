"""Experimental graph-retrieval strategies isolated from production ranking.

This module deliberately does not import or modify the production retriever. It
re-implements the production score for the ``graph_production`` baseline and adds
IDF-weighted support, query-relevance gating, and a combined strategy. All
strategies receive the same vector seeds and the same graph candidate universe,
so differences come only from candidate selection and reranking.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from sci_graphrag.retrieval.graph_reranking import (
    CentralityAlgorithm,
    compute_local_subgraph_centrality,
    filter_generic_entities,
)

Origin = Literal["vector", "graph"]
SupportMode = Literal["none", "count", "idf"]
SelectionMode = Literal["production", "idf"]


class GraphOptimizationError(ValueError):
    """Raised when an experimental input violates the ablation contract."""


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise GraphOptimizationError(f"{name} must be a positive integer.")
    return value


def _non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise GraphOptimizationError(f"{name} must be a non-negative integer.")
    return value


def _finite_similarity(value: object, name: str = "similarity") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GraphOptimizationError(f"{name} must be a finite number.")
    result = float(value)
    if not math.isfinite(result):
        raise GraphOptimizationError(f"{name} must be a finite number.")
    if result < -1.0 or result > 1.0:
        raise GraphOptimizationError(f"{name} must be within [-1, 1].")
    return result


def _non_empty_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise GraphOptimizationError(f"{name} must be a non-empty string.")
    return value


@dataclass(frozen=True)
class EntityStatistics:
    """Entity document frequencies and smoothed inverse document frequency.

    ``document_frequency[entity]`` is the number of distinct Chunks that mention the
    entity. IDF uses add-one smoothing over Chunks::

        idf(e) = ln((N + 1) / (df(e) + 1)) + 1

    where ``N`` is the number of Chunks in the graph. An entity that is absent from
    the frequency map is treated as maximally generic (``df = N``), so a missing
    entity cannot receive an inflated specificity bonus.
    """

    corpus_chunk_count: int
    document_frequency: Mapping[str, int]

    def __post_init__(self) -> None:
        _positive_int(self.corpus_chunk_count, "corpus_chunk_count")
        for entity, df in self.document_frequency.items():
            _non_empty_string(entity, "entity name")
            if isinstance(df, bool) or not isinstance(df, int) or df < 0:
                raise GraphOptimizationError(
                    f"document frequency for {entity!r} must be a non-negative integer."
                )
            if df > self.corpus_chunk_count:
                raise GraphOptimizationError(
                    f"document frequency for {entity!r} exceeds the corpus size."
                )

    @property
    def entity_count(self) -> int:
        return len(self.document_frequency)

    def idf_for_df(self, df: int) -> float:
        _non_negative_int(df, "document frequency")
        if df > self.corpus_chunk_count:
            raise GraphOptimizationError("document frequency exceeds the corpus size.")
        return math.log((self.corpus_chunk_count + 1) / (df + 1)) + 1.0

    @property
    def max_idf(self) -> float:
        """IDF of a singleton entity (``df = 1``), used as the support scale."""
        return self.idf_for_df(1)

    def idf(self, entity: str) -> float:
        _non_empty_string(entity, "entity name")
        df = self.document_frequency.get(entity, self.corpus_chunk_count)
        return self.idf_for_df(df)

    def idf_support(self, entities: Iterable[str]) -> float:
        """Bounded specificity support in ``[0, 1)``.

        ``sum(idf) / (sum(idf) + max_idf)`` is monotonic in both the number and the
        specificity of shared entities, but unlike raw counts it cannot be dominated
        by entities that appear in a large fraction of the corpus.
        """
        unique = {entity for entity in entities if isinstance(entity, str) and entity}
        if not unique:
            return 0.0
        raw = math.fsum(self.idf(entity) for entity in sorted(unique))
        scale = self.max_idf
        return raw / (raw + scale) if raw + scale > 0.0 else 0.0


def entity_statistics_from_counts(
    corpus_chunk_count: int,
    rows: Iterable[Mapping[str, Any]],
) -> EntityStatistics:
    """Build entity statistics from ``name``/``df`` rows returned by Neo4j.

    Raises when a row is malformed, a frequency is non-positive, or an entity name
    appears more than once. The corpus size is validated by ``EntityStatistics``.
    """
    _positive_int(corpus_chunk_count, "corpus_chunk_count")
    document_frequency: dict[str, int] = {}
    for row in rows:
        name = row.get("name")
        df = row.get("df")
        if not isinstance(name, str) or not name:
            raise GraphOptimizationError("Neo4j returned an Entity without a valid name.")
        if isinstance(df, bool) or not isinstance(df, int) or df <= 0:
            raise GraphOptimizationError(
                f"Neo4j returned an invalid document frequency for {name!r}."
            )
        if name in document_frequency:
            raise GraphOptimizationError(f"Duplicate document-frequency row for {name!r}.")
        document_frequency[name] = df
    return EntityStatistics(
        corpus_chunk_count=corpus_chunk_count,
        document_frequency=document_frequency,
    )


@dataclass(frozen=True)
class Candidate:
    """One vector seed or graph-expanded candidate with shared-Entity provenance."""

    chunk_id: str
    article_id: str
    similarity: float
    origin: Origin
    graph_distance: int = 0
    shared_entities: tuple[str, ...] = ()
    source_seed_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _non_empty_string(self.chunk_id, "chunk_id")
        _non_empty_string(self.article_id, "article_id")
        similarity = _finite_similarity(self.similarity)
        object.__setattr__(self, "similarity", similarity)
        if self.origin not in {"vector", "graph"}:
            raise GraphOptimizationError("origin must be 'vector' or 'graph'.")
        _non_negative_int(self.graph_distance, "graph_distance")
        for entity in self.shared_entities:
            _non_empty_string(entity, "shared entity")
        for seed_id in self.source_seed_ids:
            _non_empty_string(seed_id, "source seed id")
        if self.origin == "vector":
            if self.graph_distance != 0 or self.shared_entities:
                raise GraphOptimizationError(
                    "Vector candidates must have distance 0 and no shared Entities."
                )
        else:
            if self.graph_distance < 1:
                raise GraphOptimizationError("Graph candidates must have distance >= 1.")
            if not self.shared_entities:
                raise GraphOptimizationError("Graph candidates must have shared Entities.")
            if not self.source_seed_ids:
                raise GraphOptimizationError("Graph candidates must have source seed Chunks.")


@dataclass(frozen=True)
class RankedCandidate:
    """A scored candidate in one strategy's final ranking."""

    chunk_id: str
    article_id: str
    similarity: float
    origin: Origin
    graph_distance: int
    shared_entities: tuple[str, ...]
    score: float
    rank: int


@dataclass(frozen=True)
class StrategyOutcome:
    """Final ranking plus candidate-pool diagnostics for one question."""

    name: str
    ranked: tuple[RankedCandidate, ...]
    graph_candidates_considered: int
    graph_candidates_admitted: int
    graph_candidates_rejected: int
    mean_admitted_graph_similarity: float | None
    graph_additions: int


def candidate_score(
    candidate: Candidate,
    *,
    support_mode: SupportMode,
    stats: EntityStatistics | None = None,
) -> float:
    """Score one candidate with a production-compatible equal-weight formula.

    ``vector`` candidates receive the production distance-0 proximity term and zero
    Entity support. Graph candidates receive ``1 / (1 + distance)`` and either the
    production count support ``n / (n + 1)`` or IDF support.
    """
    if support_mode not in {"none", "count", "idf"}:
        raise GraphOptimizationError(f"Unsupported support mode {support_mode!r}.")
    if support_mode == "idf" and stats is None:
        raise GraphOptimizationError("IDF support requires entity statistics.")

    vector_relevance = (candidate.similarity + 1.0) / 2.0
    graph_proximity = 1.0 / (1.0 + candidate.graph_distance)
    if candidate.origin == "vector" or support_mode == "none":
        entity_support = 0.0
    elif support_mode == "count":
        count = len(candidate.shared_entities)
        entity_support = count / (count + 1.0)
    else:
        assert stats is not None
        entity_support = stats.idf_support(candidate.shared_entities)
    return (vector_relevance + graph_proximity + entity_support) / 3.0


def deduplicate_candidates(
    candidates: Iterable[Candidate],
    *,
    seen_chunk_ids: Iterable[str] = (),
) -> tuple[Candidate, ...]:
    """Keep the first occurrence of each Chunk ID, preserving input order."""
    seen = set(seen_chunk_ids)
    kept: list[Candidate] = []
    for candidate in candidates:
        if candidate.chunk_id in seen:
            continue
        seen.add(candidate.chunk_id)
        kept.append(candidate)
    return tuple(kept)


def select_graph_candidates(
    candidates: Sequence[Candidate],
    *,
    limit: int,
    mode: SelectionMode,
    stats: EntityStatistics | None = None,
) -> tuple[Candidate, ...]:
    """Select at most ``limit`` graph candidates by the requested ordering.

    ``production`` reproduces the Phase 2 expansion order: shared-Entity count
    descending, then Chunk ID. ``idf`` orders by IDF support descending, then count,
    then Chunk ID.
    """
    _positive_int(limit, "limit")
    if mode not in {"production", "idf"}:
        raise GraphOptimizationError(f"Unsupported selection mode {mode!r}.")
    if mode == "idf" and stats is None:
        raise GraphOptimizationError("IDF selection requires entity statistics.")
    for candidate in candidates:
        if candidate.origin != "graph":
            raise GraphOptimizationError("Graph selection accepts graph candidates only.")

    if mode == "production":
        ordered = sorted(
            candidates,
            key=lambda item: (-len(item.shared_entities), item.chunk_id),
        )
    else:
        assert stats is not None
        ordered = sorted(
            candidates,
            key=lambda item: (
                -stats.idf_support(item.shared_entities),
                -len(item.shared_entities),
                item.chunk_id,
            ),
        )
    return tuple(ordered[:limit])


def apply_relevance_gate(
    candidates: Sequence[Candidate],
    threshold: float,
) -> tuple[tuple[Candidate, ...], int]:
    """Admit graph candidates whose query cosine is at least ``threshold``."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise GraphOptimizationError("Gate threshold must be a finite number.")
    value = float(threshold)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise GraphOptimizationError("Gate threshold must be within [0, 1].")
    admitted = tuple(candidate for candidate in candidates if candidate.similarity >= value)
    return admitted, len(candidates) - len(admitted)


def run_strategy(
    seeds: Sequence[Candidate],
    graph_universe: Sequence[Candidate],
    *,
    name: str,
    support_mode: SupportMode,
    top_k: int = 10,
    max_expanded: int = 20,
    selection_mode: SelectionMode = "production",
    gate_threshold: float | None = None,
    stats: EntityStatistics | None = None,
) -> StrategyOutcome:
    """Run one experimental strategy over a fixed seed set and graph universe."""
    _positive_int(top_k, "top_k")
    _positive_int(max_expanded, "max_expanded")
    _non_empty_string(name, "name")
    if support_mode not in {"none", "count", "idf"}:
        raise GraphOptimizationError(f"Unsupported support mode {support_mode!r}.")
    if selection_mode not in {"production", "idf"}:
        raise GraphOptimizationError(f"Unsupported selection mode {selection_mode!r}.")
    if support_mode == "idf" and stats is None:
        raise GraphOptimizationError("IDF support requires entity statistics.")
    if selection_mode == "idf" and stats is None:
        raise GraphOptimizationError("IDF selection requires entity statistics.")

    seed_candidates = deduplicate_candidates(seeds)
    for candidate in seed_candidates:
        if candidate.origin != "vector":
            raise GraphOptimizationError("Seeds must be vector candidates.")
    graph_candidates = deduplicate_candidates(
        graph_universe,
        seen_chunk_ids=(candidate.chunk_id for candidate in seed_candidates),
    )
    for candidate in graph_candidates:
        if candidate.origin != "graph":
            raise GraphOptimizationError("The graph universe must contain graph candidates.")

    selected = select_graph_candidates(
        graph_candidates,
        limit=max_expanded,
        mode=selection_mode,
        stats=stats,
    )
    if gate_threshold is None:
        admitted, rejected = selected, 0
    else:
        admitted, rejected = apply_relevance_gate(selected, gate_threshold)

    scored = [
        (candidate_score(candidate, support_mode=support_mode, stats=stats), candidate)
        for candidate in (*seed_candidates, *admitted)
    ]
    scored.sort(key=lambda pair: (-pair[0], -pair[1].similarity, pair[1].chunk_id))
    ranked = tuple(
        RankedCandidate(
            chunk_id=candidate.chunk_id,
            article_id=candidate.article_id,
            similarity=candidate.similarity,
            origin=candidate.origin,
            graph_distance=candidate.graph_distance,
            shared_entities=candidate.shared_entities,
            score=score,
            rank=rank,
        )
        for rank, (score, candidate) in enumerate(scored[:top_k], start=1)
    )
    admitted_similarities = [candidate.similarity for candidate in admitted]
    return StrategyOutcome(
        name=name,
        ranked=ranked,
        graph_candidates_considered=len(selected),
        graph_candidates_admitted=len(admitted),
        graph_candidates_rejected=rejected,
        mean_admitted_graph_similarity=(
            sum(admitted_similarities) / len(admitted_similarities)
            if admitted_similarities
            else None
        ),
        graph_additions=sum(1 for candidate in ranked if candidate.origin == "graph"),
    )


def run_centrality_strategy(
    seeds: Sequence[Candidate],
    graph_universe: Sequence[Candidate],
    *,
    name: str,
    algorithm: CentralityAlgorithm = "pagerank",
    top_k: int = 10,
    max_expanded: int = 20,
    gate_threshold: float | None = None,
    filter_generic: bool = True,
    centrality_weight: float = 0.25,
    stats: EntityStatistics | None = None,
) -> StrategyOutcome:
    """Experimental subgraph-centrality + generic-entity-filtering reranking strategy."""
    _positive_int(top_k, "top_k")
    _positive_int(max_expanded, "max_expanded")
    _non_empty_string(name, "name")
    if not 0.0 <= centrality_weight <= 1.0 or not math.isfinite(centrality_weight):
        raise GraphOptimizationError("centrality_weight must be between 0.0 and 1.0.")

    seed_candidates = deduplicate_candidates(seeds)
    graph_candidates = deduplicate_candidates(
        graph_universe,
        seen_chunk_ids=(candidate.chunk_id for candidate in seed_candidates),
    )

    def _active_entities(candidate: Candidate) -> tuple[str, ...]:
        if not filter_generic:
            return candidate.shared_entities
        return filter_generic_entities(
            candidate.shared_entities,
            corpus_df=stats.document_frequency if stats is not None else None,
            corpus_chunk_count=stats.corpus_chunk_count if stats is not None else None,
        )

    ordered_graph = sorted(
        graph_candidates,
        key=lambda item: (-len(_active_entities(item)), item.chunk_id),
    )[:max_expanded]
    if gate_threshold is None:
        admitted, rejected = tuple(ordered_graph), 0
    else:
        admitted, rejected = apply_relevance_gate(ordered_graph, gate_threshold)

    pool = (*seed_candidates, *admitted)
    chunk_entities = {candidate.chunk_id: _active_entities(candidate) for candidate in pool}
    centrality = compute_local_subgraph_centrality(
        chunk_entities,
        algorithm=algorithm,
        filter_generic=filter_generic,
    )
    vector_weight = 1.0 - centrality_weight
    scored = [
        (
            vector_weight * ((candidate.similarity + 1.0) / 2.0)
            + centrality_weight * centrality.get(candidate.chunk_id, 0.0),
            candidate,
        )
        for candidate in pool
    ]
    scored.sort(key=lambda pair: (-pair[0], -pair[1].similarity, pair[1].chunk_id))
    ranked = tuple(
        RankedCandidate(
            chunk_id=candidate.chunk_id,
            article_id=candidate.article_id,
            similarity=candidate.similarity,
            origin=candidate.origin,
            graph_distance=candidate.graph_distance,
            shared_entities=_active_entities(candidate),
            score=score,
            rank=rank,
        )
        for rank, (score, candidate) in enumerate(scored[:top_k], start=1)
    )
    admitted_similarities = [candidate.similarity for candidate in admitted]
    return StrategyOutcome(
        name=name,
        ranked=ranked,
        graph_candidates_considered=len(ordered_graph),
        graph_candidates_admitted=len(admitted),
        graph_candidates_rejected=rejected,
        mean_admitted_graph_similarity=(
            sum(admitted_similarities) / len(admitted_similarities)
            if admitted_similarities
            else None
        ),
        graph_additions=sum(1 for candidate in ranked if candidate.origin == "graph"),
    )


@dataclass(frozen=True)
class DatasetSplit:
    """Deterministic development and untouched holdout portions."""

    development: tuple[Any, ...]
    holdout: tuple[Any, ...]


def split_questions(
    questions: Sequence[Any],
    *,
    dev_fraction: float = 0.5,
    seed: int = 1042,
) -> DatasetSplit:
    """Split questions deterministically, sorted by Article ID before shuffling."""
    if len(questions) < 2:
        raise GraphOptimizationError("At least two questions are required for a split.")
    if isinstance(dev_fraction, bool) or not isinstance(dev_fraction, (int, float)):
        raise GraphOptimizationError("dev_fraction must be between 0 and 1.")
    fraction = float(dev_fraction)
    if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise GraphOptimizationError("dev_fraction must be between 0 and 1.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise GraphOptimizationError("seed must be an integer.")

    ordered = tuple(sorted(questions, key=lambda item: item.article_id))
    article_ids = [item.article_id for item in ordered]
    if len(set(article_ids)) != len(article_ids):
        raise GraphOptimizationError("Questions must have unique Article IDs.")

    indices = list(range(len(ordered)))
    random.Random(seed).shuffle(indices)
    development_size = int(round(len(ordered) * fraction))
    development_size = max(1, min(len(ordered) - 1, development_size))
    development_indices = sorted(indices[:development_size])
    holdout_indices = sorted(indices[development_size:])
    return DatasetSplit(
        development=tuple(ordered[index] for index in development_indices),
        holdout=tuple(ordered[index] for index in holdout_indices),
    )


def select_gate_threshold(
    threshold_metrics: Sequence[tuple[float, Mapping[str, Any]]],
) -> float:
    """Choose a gate threshold from development metrics only.

    Selection order is: highest MRR, highest Recall@10, fewest mean graph additions,
    then highest threshold. The last tie-break keeps the most conservative gate.
    """
    if not threshold_metrics:
        raise GraphOptimizationError("At least one threshold result is required.")

    def sort_key(item: tuple[float, Mapping[str, Any]]) -> tuple[float, float, float, float]:
        threshold, metrics = item
        value = float(threshold)
        if not math.isfinite(value):
            raise GraphOptimizationError("Thresholds must be finite.")
        mrr = metrics.get("mrr")
        recall = metrics.get("recall_at_10")
        additions = metrics.get("mean_graph_additions")
        return (
            -float(mrr) if mrr is not None else math.inf,
            -float(recall) if recall is not None else math.inf,
            float(additions) if additions is not None else math.inf,
            -value,
        )

    return min(threshold_metrics, key=sort_key)[0]


def paired_bootstrap_difference(
    baseline_values: Sequence[float],
    strategy_values: Sequence[float],
    *,
    resamples: int = 2000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Return a deterministic paired bootstrap interval for a mean difference."""
    if len(baseline_values) != len(strategy_values):
        raise GraphOptimizationError("Paired bootstrap requires equal-length sequences.")
    if not baseline_values:
        raise GraphOptimizationError("Paired bootstrap requires at least one pair.")
    _positive_int(resamples, "resamples")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise GraphOptimizationError("seed must be an integer.")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise GraphOptimizationError("confidence must be between 0 and 1.")
    level = float(confidence)
    if not math.isfinite(level) or not 0.0 < level < 1.0:
        raise GraphOptimizationError("confidence must be between 0 and 1.")

    differences = [
        float(strategy) - float(baseline)
        for baseline, strategy in zip(baseline_values, strategy_values, strict=True)
    ]
    observed = math.fsum(differences) / len(differences)
    rng = random.Random(seed)
    sample_size = len(differences)
    bootstrapped: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(sample_size):
            total += differences[rng.randrange(sample_size)]
        bootstrapped.append(total / sample_size)
    bootstrapped.sort()
    alpha = (1.0 - level) / 2.0
    lower_index = int(alpha * (resamples - 1))
    upper_index = int((1.0 - alpha) * (resamples - 1))
    return {
        "observed": observed,
        "lower": bootstrapped[lower_index],
        "upper": bootstrapped[upper_index],
        "resamples": float(resamples),
        "confidence": level,
    }


def summarize_rank_changes(
    baseline_ranks: Sequence[int | None],
    strategy_ranks: Sequence[int | None],
) -> dict[str, int]:
    """Count improved, degraded, unchanged, and displaced target ranks."""
    if len(baseline_ranks) != len(strategy_ranks):
        raise GraphOptimizationError("Rank sequences must have equal length.")
    counts = {
        "improved": 0,
        "degraded": 0,
        "unchanged": 0,
        "both_missing": 0,
        "target_displaced": 0,
    }
    for baseline, strategy in zip(baseline_ranks, strategy_ranks, strict=True):
        if baseline is not None and (
            isinstance(baseline, bool) or not isinstance(baseline, int) or baseline <= 0
        ):
            raise GraphOptimizationError("Baseline ranks must be positive integers or None.")
        if strategy is not None and (
            isinstance(strategy, bool) or not isinstance(strategy, int) or strategy <= 0
        ):
            raise GraphOptimizationError("Strategy ranks must be positive integers or None.")
        if baseline is None and strategy is None:
            counts["both_missing"] += 1
        elif baseline is None:
            counts["improved"] += 1
        elif strategy is None:
            counts["degraded"] += 1
            counts["target_displaced"] += 1
        elif strategy < baseline:
            counts["improved"] += 1
        elif strategy > baseline:
            counts["degraded"] += 1
        else:
            counts["unchanged"] += 1
    return counts


__all__ = [
    "Candidate",
    "DatasetSplit",
    "EntityStatistics",
    "GraphOptimizationError",
    "RankedCandidate",
    "StrategyOutcome",
    "apply_relevance_gate",
    "candidate_score",
    "deduplicate_candidates",
    "entity_statistics_from_counts",
    "paired_bootstrap_difference",
    "run_centrality_strategy",
    "run_strategy",
    "select_gate_threshold",
    "select_graph_candidates",
    "split_questions",
    "summarize_rank_changes",
]
