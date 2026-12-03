"""Chunk records shared by all three Phase 1 chunking strategies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ChunkStrategy = str


@dataclass(frozen=True)
class Chunk:
    """A retrievable text segment with full article provenance."""

    chunk_id: str
    article_id: str
    strategy: ChunkStrategy
    text: str
    token_count: int
    chunk_index: int
    start_token: int
    end_token: int
    sentence_start: int | None = None
    sentence_end: int | None = None
    cluster_label: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "article_id": self.article_id,
            "strategy": self.strategy,
            "text": self.text,
            "token_count": self.token_count,
            "chunk_index": self.chunk_index,
            "start_token": self.start_token,
            "end_token": self.end_token,
            "sentence_start": self.sentence_start,
            "sentence_end": self.sentence_end,
            "cluster_label": self.cluster_label,
            "metadata": self.metadata,
        }
