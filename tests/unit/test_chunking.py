"""Unit tests for fixed, sentence, and semantic chunking."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import sci_graphrag.chunking.strategies as strategies
from sci_graphrag.chunking import (
    chunk_article,
    chunk_corpus,
    chunk_fixed,
    chunk_semantic,
    chunk_sentences,
)


def test_fixed_chunking_preserves_source_spans_and_overlap() -> None:
    text = "one two three four five six seven eight nine ten"
    chunks = chunk_fixed("42", text, max_tokens=4, overlap_tokens=1)

    assert [chunk.token_count for chunk in chunks] == [4, 4, 4]
    assert [chunk.start_token for chunk in chunks] == [0, 3, 6]
    assert [chunk.end_token for chunk in chunks] == [4, 7, 10]
    assert [chunk.text for chunk in chunks] == [
        "one two three four",
        "four five six seven",
        "seven eight nine ten",
    ]
    assert len({chunk.chunk_id for chunk in chunks}) == 3
    assert all(chunk.chunk_id.startswith("42:fixed:") for chunk in chunks)


def test_sentence_chunking_respects_sentence_boundaries() -> None:
    text = "First sentence here. Second sentence here. Third sentence here."
    chunks = chunk_sentences("7", text, max_tokens=100)

    assert len(chunks) == 1
    assert chunks[0].text == text
    assert chunks[0].token_count == 9

    split = chunk_sentences("7", text, max_tokens=5)
    assert len(split) == 3
    assert [chunk.text for chunk in split] == [
        "First sentence here.",
        "Second sentence here.",
        "Third sentence here.",
    ]
    assert len({chunk.chunk_id for chunk in split}) == 3


def _topic_embeddings(sentences: list[str]) -> np.ndarray:
    rows = []
    for sentence in sentences:
        if sentence.startswith("Alpha"):
            rows.append([1.0, 0.0, 0.0])
        elif sentence.startswith("Zeta"):
            rows.append([0.0, 1.0, 0.0])
        else:
            rows.append([0.0, 0.0, 1.0])
    return np.asarray(rows, dtype=float)


def test_semantic_chunking_groups_sentences_and_records_diagnostics() -> None:
    text = (
        "Alpha beta gamma. Alpha delta epsilon. "
        "Zeta eta theta. Zeta iota kappa."
    )
    diagnostics: list[dict[str, object]] = []
    chunks = chunk_semantic(
        "99",
        text,
        max_tokens=7,
        embed_fn=_topic_embeddings,
        diagnostics=diagnostics,
    )

    assert len(chunks) == 2
    assert chunks[0].cluster_label is not None
    assert chunks[1].cluster_label is not None
    assert "Alpha" in chunks[0].text
    assert "Zeta" in chunks[1].text
    assert len(diagnostics) == 4
    assert all(len(row["embedding"]) == 3 for row in diagnostics)
    assert {row["cluster_label"] for row in diagnostics} == {0, 1}


def test_semantic_noise_sentences_are_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_labels(embeddings: np.ndarray, **_: object) -> np.ndarray:
        return np.asarray([0, -1, 0])

    monkeypatch.setattr(strategies, "_cluster_labels", fake_labels)
    text = "Alpha beta. Noise sentence. Alpha gamma."
    chunks = chunk_semantic(
        "5",
        text,
        max_tokens=100,
        embed_fn=_topic_embeddings,
    )

    assert len(chunks) == 3
    assert "Noise sentence." in [chunk.text for chunk in chunks]
    assert any(chunk.cluster_label == -1 for chunk in chunks)


def test_chunk_corpus_runs_all_three_strategies() -> None:
    article = SimpleNamespace(
        pmid=123,
        abstract="Alpha beta gamma. Zeta delta epsilon. Alpha zeta theta.",
    )
    chunks = chunk_corpus(
        [article],
        fixed_max_tokens=4,
        fixed_overlap_tokens=0,
        sentence_max_tokens=100,
        semantic_max_tokens=6,
        embed_fn=_topic_embeddings,
    )

    assert set(chunks) == {"fixed", "sentence", "semantic"}
    assert chunks["fixed"]
    assert chunks["sentence"]
    assert chunks["semantic"]
    assert all(chunk.article_id == "123" for values in chunks.values() for chunk in values)


def test_sentence_chunking_splits_an_oversized_sentence() -> None:
    text = "one two three four five six seven eight nine ten"
    chunks = chunk_sentences("8", text, max_tokens=4)

    assert [chunk.token_count for chunk in chunks] == [4, 4, 2]
    assert len({chunk.chunk_id for chunk in chunks}) == 3


def test_fixed_chunking_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="overlap_tokens"):
        chunk_fixed("1", "one two", max_tokens=2, overlap_tokens=2)


def test_chunk_article_rejects_unknown_strategy() -> None:
    with pytest.raises(ValueError, match="Unknown chunking strategy"):
        chunk_article("1", "text", strategy="unknown", max_tokens=4)  # type: ignore[arg-type]
