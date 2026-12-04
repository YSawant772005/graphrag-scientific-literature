"""Unit tests for experimental entity filtering and GDS subgraph-centrality reranking."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from sci_graphrag.evaluation.graph_optimization import Candidate, run_centrality_strategy
from sci_graphrag.retrieval import (
    GdsSubgraphRanker,
    compute_local_subgraph_centrality,
    filter_generic_entities,
    rerank_by_centrality,
)


@dataclass(frozen=True)
class _FakeChunk:
    chunk_id: str
    article_id: str
    similarity_score: float


def test_filter_generic_entities_removes_boilerplate_and_high_df_terms() -> None:
    entities = ["patients", "Study", "statin therapy", "cardiovascular mortality", "statin therapy"]
    corpus_df = {"statin therapy": 50, "cardiovascular mortality": 1200}

    filtered = filter_generic_entities(
        entities,
        corpus_df=corpus_df,
        corpus_chunk_count=10000,
        max_df_fraction=0.05,
    )

    assert filtered == ("statin therapy",)


def test_local_subgraph_centrality_supports_pagerank_and_betweenness() -> None:
    chunk_entities = {
        "c1": ["vitamin d", "myocardial infarction", "patients"],
        "c2": ["vitamin d", "endothelial dysfunction", "study"],
        "c3": ["endothelial dysfunction", "hypertension"],
        "c4": ["patients", "study"],  # only generic entities
    }

    pagerank = compute_local_subgraph_centrality(
        chunk_entities, algorithm="pagerank", filter_generic=True
    )
    betweenness = compute_local_subgraph_centrality(
        chunk_entities, algorithm="betweenness", filter_generic=True
    )

    assert set(pagerank) == {"c1", "c2", "c3", "c4"}
    assert pagerank["c4"] == 0.0
    assert max(pagerank.values()) == pytest.approx(1.0)
    assert betweenness["c2"] == pytest.approx(1.0)
    assert betweenness["c4"] == 0.0


def test_rerank_by_centrality_combines_vector_and_graph_centrality() -> None:
    chunks = [
        _FakeChunk("c1", "pmid:1", 0.80),
        _FakeChunk("c2", "pmid:2", 0.78),
    ]
    centrality = {"c1": 0.1, "c2": 1.0}

    reranked = rerank_by_centrality(chunks, centrality, centrality_weight=0.3)

    assert [item.chunk_id for item in reranked] == ["c2", "c1"]
    assert reranked[0].rank == 1
    assert reranked[1].rank == 2


def test_gds_ranker_projects_scores_and_drops_graph_in_finally() -> None:
    queries: list[tuple[str, dict[str, object] | None]] = []

    class FakeResult:
        def __init__(self, rows: list[dict[str, object]]) -> None:
            self._rows = rows

        def single(self):
            return self._rows[0] if self._rows else None

        def consume(self) -> None:
            return None

        def __iter__(self):
            class Record:
                def __init__(self, row: dict[str, object]) -> None:
                    self._row = row

                def data(self) -> dict[str, object]:
                    return self._row

            return iter(Record(row) for row in self._rows)

    class FakeSession:
        def run(self, query: str, parameters=None):
            queries.append((query, parameters))
            if "gds.graph.project" in query:
                return FakeResult([{"graphName": "g", "nodeCount": 4, "relationshipCount": 3}])
            if "gds.pageRank.stream" in query:
                return FakeResult(
                    [
                        {"chunk_id": "c1", "score": 0.4},
                        {"chunk_id": "c2", "score": 0.8},
                    ]
                )
            return FakeResult([])

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    class FakeConnection:
        def read_session(self):
            return FakeSession()

    scores = GdsSubgraphRanker(FakeConnection()).score_chunks(["c1", "c2"], algorithm="pagerank")

    assert scores == {"c1": pytest.approx(0.5), "c2": pytest.approx(1.0)}
    assert any("gds.graph.project" in q for q, _ in queries)
    assert any("gds.pageRank.stream" in q for q, _ in queries)
    assert any("gds.graph.drop" in q for q, _ in queries)


def test_run_centrality_strategy_isolated_from_production() -> None:
    seeds = [
        Candidate("c1", "pmid:1", 0.85, "vector"),
        Candidate("c2", "pmid:2", 0.80, "vector"),
    ]
    graph_universe = [
        Candidate(
            "g1",
            "pmid:3",
            0.55,
            "graph",
            graph_distance=2,
            shared_entities=("statin", "patients"),
            source_seed_ids=("c1",),
        )
    ]

    outcome = run_centrality_strategy(
        seeds,
        graph_universe,
        name="graph_pagerank_filtered",
        algorithm="pagerank",
        top_k=3,
        filter_generic=True,
    )

    assert outcome.name == "graph_pagerank_filtered"
    assert len(outcome.ranked) == 3
    by_id = {item.chunk_id: item for item in outcome.ranked}
    assert by_id["g1"].shared_entities == ("statin",)
