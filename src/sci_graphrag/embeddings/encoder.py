"""Sentence-transformer embeddings for Phase 1 chunks."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np

from sci_graphrag.config import Settings

LOGGER = logging.getLogger(__name__)


class EmbeddingDimensionError(RuntimeError):
    """Raised when the loaded model does not match the approved 384-dim contract."""


class SentenceTransformerEncoder:
    """Lazy wrapper around ``sentence-transformers/all-MiniLM-L6-v2``."""

    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.embedding.model_name
        self.expected_dimension = settings.embedding.dimension
        self.batch_size = settings.embedding.batch_size
        self.normalize_embeddings = settings.embedding.normalize_embeddings
        self.device = None if settings.embedding.device == "auto" else settings.embedding.device
        self._model: Any | None = None
        self._dimension: int | None = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer

        LOGGER.info("Loading embedding model %s", self.model_name)
        model = SentenceTransformer(self.model_name, device=self.device)
        dimension = model.get_sentence_embedding_dimension()
        if dimension != self.expected_dimension:
            raise EmbeddingDimensionError(
                f"{self.model_name} returns {dimension} dimensions; "
                f"the project requires {self.expected_dimension}"
            )
        self._model = model
        self._dimension = int(dimension)
        return model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._load_model()
        return int(self._dimension)  # type: ignore[arg-type]

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into a float32 matrix of shape ``(n, 384)``."""
        if not texts:
            return np.empty((0, self.expected_dimension), dtype=np.float32)
        model = self._load_model()
        embeddings = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != self.expected_dimension:
            raise EmbeddingDimensionError(
                f"Expected embedding shape (n, {self.expected_dimension}), got {matrix.shape}"
            )
        if matrix.shape[0] != len(texts):
            raise EmbeddingDimensionError(
                f"Expected {len(texts)} embedding rows, got {matrix.shape[0]}"
            )
        return matrix

    def encode_chunks(self, chunks: Sequence[Any]) -> list[dict[str, Any]]:
        """Encode chunk objects and return JSON-ready records."""
        matrix = self.encode([chunk.text for chunk in chunks])
        rows: list[dict[str, Any]] = []
        for chunk, embedding in zip(chunks, matrix, strict=True):
            rows.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "article_id": chunk.article_id,
                    "strategy": chunk.strategy,
                    "text": chunk.text,
                    "token_count": chunk.token_count,
                    "embedding": [float(value) for value in embedding],
                }
            )
        return rows
