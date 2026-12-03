"""Unit tests for the 384-dimensional embedding wrapper."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sci_graphrag.config import get_settings
from sci_graphrag.embeddings import EmbeddingDimensionError, SentenceTransformerEncoder


class FakeModel:
    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(self, texts: list[str], **_: object) -> np.ndarray:
        return np.ones((len(texts), self.dimension), dtype=np.float32)


def test_empty_encode_has_expected_shape_without_loading_model() -> None:
    encoder = SentenceTransformerEncoder(get_settings())
    matrix = encoder.encode([])

    assert matrix.shape == (0, 384)
    assert matrix.dtype == np.float32
    assert encoder._model is None


def test_encode_and_encode_chunks_validate_shape() -> None:
    encoder = SentenceTransformerEncoder(get_settings())
    encoder._model = FakeModel(384)
    encoder._dimension = 384

    matrix = encoder.encode(["one", "two"])
    assert matrix.shape == (2, 384)

    chunk = SimpleNamespace(
        chunk_id="1:fixed:0000",
        article_id="1",
        strategy="fixed",
        text="one two",
        token_count=2,
    )
    rows = encoder.encode_chunks([chunk])
    assert rows[0]["chunk_id"] == "1:fixed:0000"
    assert len(rows[0]["embedding"]) == 384


def test_wrong_model_dimension_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    def fake_sentence_transformer(*args: object, **kwargs: object) -> FakeModel:
        return FakeModel(768)

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = fake_sentence_transformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    encoder = SentenceTransformerEncoder(get_settings())

    with pytest.raises(EmbeddingDimensionError, match="requires 384"):
        _ = encoder.dimension
