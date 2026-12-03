"""Tests for Phase 2 batching, provenance, isolation, and idempotence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from sci_graphrag.config import reload_settings
from sci_graphrag.graph.entities import EntityMention
from sci_graphrag.graph.pipeline import Phase2ValidationError, build_phase2_graph
from sci_graphrag.io import read_json, write_jsonl


class FakeEntityExtractor:
    def extract_many(self, texts: Sequence[str]) -> list[tuple[EntityMention, ...]]:
        return [
            (
                EntityMention(name="cancer", entity_type="ENTITY"),
                EntityMention(name="cancer", entity_type="ENTITY"),
            )
            if "cancer" in text
            else (EntityMention(name="kinase", entity_type="ENTITY"),)
            for text in texts
        ]


class FakeGraphStore:
    def __init__(self) -> None:
        self.articles: set[str] = set()
        self.chunks: set[str] = set()
        self.entities: set[tuple[str, str]] = set()
        self.article_chunk_links: set[tuple[str, str]] = set()
        self.mentions: set[tuple[str, str, str]] = set()
        self.similar: set[tuple[str, str]] = set()
        self.schema_ready = False
        self.writes: list[tuple[str, int]] = []

    def ensure_schema(self) -> None:
        self.schema_ready = True

    def upsert_articles(self, rows: Sequence[Mapping[str, Any]]) -> int:
        self.articles.update(str(row["article_id"]) for row in rows)
        self.writes.append(("articles", len(rows)))
        return len(rows)

    def upsert_chunks(self, rows: Sequence[Mapping[str, Any]]) -> int:
        self.chunks.update(str(row["chunk_id"]) for row in rows)
        self.writes.append(("chunks", len(rows)))
        return len(rows)

    def upsert_entities(self, rows: Sequence[Mapping[str, Any]]) -> int:
        self.entities.update((str(row["name"]), str(row["type"])) for row in rows)
        self.writes.append(("entities", len(rows)))
        return len(rows)

    def link_articles_to_chunks(self, rows: Sequence[Mapping[str, Any]]) -> int:
        self.article_chunk_links.update(
            (str(row["article_id"]), str(row["chunk_id"])) for row in rows
        )
        return len(rows)

    def link_chunks_to_entities(self, rows: Sequence[Mapping[str, Any]]) -> int:
        self.mentions.update(
            (str(row["chunk_id"]), str(row["name"]), str(row["type"])) for row in rows
        )
        return len(rows)

    def ensure_vector_index(self) -> Mapping[str, Any]:
        return {"name": "chunk_embedding", "state": "ONLINE"}

    def create_semantic_similarity_relationships(
        self,
        *,
        expected_chunk_count: int,
        batch_size: int,
        top_k: int,
        concurrency: int,
        random_seed: int,
    ) -> Mapping[str, int]:
        assert expected_chunk_count == len(self.chunks)
        assert batch_size > 0 and top_k > 0 and concurrency > 0
        self.similar.add(("pmid:1:semantic:0000", "pmid:2:semantic:0000"))
        return {
            "relationships": 1,
            "write_batches": 1,
            "candidate_limit_per_chunk": top_k,
        }

    def graph_counts(self) -> Mapping[str, int]:
        return {
            "articles": len(self.articles),
            "chunks": len(self.chunks),
            "entities": len(self.entities),
            "has_chunk": len(self.article_chunk_links),
            "mentions": len(self.mentions),
            "semantic_similar": len(self.similar),
        }


def _settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    data_dir = tmp_path / "data"
    monkeypatch.setenv("GRAPHRAG_PATHS__DATA_DIR", str(data_dir))
    monkeypatch.setenv("GRAPHRAG_GRAPH__BATCH_SIZE", "2")
    monkeypatch.setenv("GRAPHRAG_GRAPH__ENTITY_EXTRACTION_BATCH_SIZE", "2")
    return reload_settings(), data_dir


def _write_phase1_inputs(data_dir: Path, *, bad_embedding: bool = False) -> None:
    articles = [
        {"pmid": 1, "title": "Article One", "publication_date": "2021-01-01"},
        {"pmid": 2, "title": "Article Two", "publication_date": "2022-01-01"},
    ]
    chunks = [
        {
            "chunk_id": f"pmid:{pmid}:semantic:{index:04d}",
            "article_id": str(pmid),
            "strategy": "semantic",
            "text": text,
        }
        for pmid, index, text in (
            (1, 0, "cancer treatment"),
            (2, 0, "kinase pathway"),
            (2, 1, "cancer study"),
        )
    ]
    embeddings = [
        {
            "chunk_id": row["chunk_id"],
            "embedding": [0.25] * (383 if bad_embedding and index == 0 else 384),
        }
        for index, row in enumerate(chunks)
    ]
    write_jsonl(data_dir / "processed" / "articles_chunkable.jsonl", articles)
    write_jsonl(data_dir / "chunks" / "chunks_semantic.jsonl", chunks)
    write_jsonl(data_dir / "embeddings" / "embeddings_semantic.jsonl", embeddings)
    write_jsonl(
        data_dir / "evaluation" / "pubmedqa_eval.jsonl",
        [
            {
                "pubid": 1,
                "question": "evaluation-only-question",
                "long_answer": "evaluation-only-answer",
                "final_decision": "yes",
                "context": {"labels": ["evaluation-only-label"]},
            }
        ],
    )


def test_build_phase2_graph_batches_data_and_keeps_evaluation_separate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings, data_dir = _settings(monkeypatch, tmp_path)
    _write_phase1_inputs(data_dir)
    store = FakeGraphStore()

    summary = build_phase2_graph(settings, store, entity_extractor=FakeEntityExtractor())

    assert store.schema_ready
    assert summary["counts"] == {
        "articles": 2,
        "chunks": 3,
        "entities": 2,
        "has_chunk": 3,
        "mentions": 3,
        "semantic_similar": 1,
    }
    assert summary["entity_extraction"]["unique_entities"] == 2
    assert summary["entity_extraction"]["unique_chunk_entity_mentions"] == 3
    assert summary["entity_extraction"]["chunks_with_entities"] == 3
    assert summary["source"]["primary_chunk_strategy"] == "semantic"
    assert summary["source"]["evaluation_data_read"] is False
    assert summary["ingestion"]["article_batches"] == 1
    assert summary["ingestion"]["chunk_batches"] == 2
    assert summary["vector_index"]["state"] == "ONLINE"
    assert "evaluation-only-question" not in repr(store.articles | store.chunks | store.entities)
    manifest = read_json(data_dir / "manifests" / "graph_manifest.json")
    assert manifest["counts"]["chunks"] == 3


def test_repeated_ingestion_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings, data_dir = _settings(monkeypatch, tmp_path)
    _write_phase1_inputs(data_dir)
    store = FakeGraphStore()

    first = build_phase2_graph(settings, store, entity_extractor=FakeEntityExtractor())
    second = build_phase2_graph(settings, store, entity_extractor=FakeEntityExtractor())

    assert first["counts"] == second["counts"]
    assert second["counts"]["articles"] == 2
    assert second["counts"]["chunks"] == 3
    assert second["counts"]["has_chunk"] == 3
    assert second["counts"]["mentions"] == 3
    assert second["counts"]["semantic_similar"] == 1


def test_phase2_rejects_bad_embedding_before_writing_chunks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings, data_dir = _settings(monkeypatch, tmp_path)
    _write_phase1_inputs(data_dir, bad_embedding=True)
    store = FakeGraphStore()

    with pytest.raises(Phase2ValidationError, match="384-value embedding"):
        build_phase2_graph(settings, store, entity_extractor=FakeEntityExtractor())

    assert store.articles == {"pmid:1", "pmid:2"}
    assert store.chunks == set()


def test_missing_entity_model_is_reported_without_losing_article_and_chunk_data(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings, data_dir = _settings(monkeypatch, tmp_path)
    _write_phase1_inputs(data_dir)
    store = FakeGraphStore()

    def unavailable(model_name: str, *, batch_size: int):
        from sci_graphrag.graph.entities import EntityExtractionUnavailable

        raise EntityExtractionUnavailable(f"Missing model {model_name}")

    monkeypatch.setattr(
        "sci_graphrag.graph.pipeline.ScispaCyEntityExtractor",
        unavailable,
    )
    summary = build_phase2_graph(settings, store)

    assert summary["entity_extraction"]["status"] == "unavailable"
    assert summary["entity_extraction"]["unique_entities"] == 0
    assert len(store.articles) == 2
    assert len(store.chunks) == 3


def test_entity_batch_failure_is_counted_and_later_batches_continue(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings, data_dir = _settings(monkeypatch, tmp_path)
    _write_phase1_inputs(data_dir)
    store = FakeGraphStore()

    class FailFirstBatch:
        calls = 0

        def extract_many(self, texts: Sequence[str]) -> list[tuple[EntityMention, ...]]:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("model inference failure")
            return FakeEntityExtractor().extract_many(texts)

    summary = build_phase2_graph(settings, store, entity_extractor=FailFirstBatch())

    assert summary["entity_extraction"]["status"] == "partial_failure"
    assert summary["entity_extraction"]["chunks_failed"] == 2
    assert summary["entity_extraction"]["chunks_with_entities"] == 1
    assert len(store.chunks) == 3
