"""Biomedical entity extraction and normalization for graph construction."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

LOGGER = logging.getLogger(__name__)
_WHITESPACE = re.compile(r"\s+")


class EntityExtractionUnavailable(RuntimeError):
    """Raised when the configured spaCy model cannot be loaded."""


@dataclass(frozen=True)
class EntityMention:
    """A normalized entity mention connected to its source chunk."""

    name: str
    entity_type: str


class EntityExtractor(Protocol):
    """Batch interface implemented by biomedical entity extractors."""

    def extract_many(self, texts: Sequence[str]) -> list[tuple[EntityMention, ...]]:
        """Return deduplicated entity mentions for each input text."""


def normalize_entity_name(value: str) -> str:
    """Normalize an entity surface form for stable matching."""
    return _WHITESPACE.sub(" ", value).strip().casefold()


def normalize_entity_type(value: str) -> str:
    """Normalize a model-provided entity label."""
    normalized = _WHITESPACE.sub(" ", value).strip().replace(" ", "_").upper()
    return normalized or "ENTITY"


class ScispaCyEntityExtractor:
    """Extract mentions with the configured scispaCy model's own entity labels."""

    def __init__(self, model_name: str, *, batch_size: int = 64) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        try:
            import spacy
        except ImportError as exc:
            raise EntityExtractionUnavailable(
                "spaCy/scispaCy is not installed; install the Phase 2 dependencies."
            ) from exc

        try:
            self._nlp = spacy.load(model_name)
        except (OSError, ValueError) as exc:
            raise EntityExtractionUnavailable(
                f"Could not load configured biomedical model {model_name!r}."
            ) from exc
        self.batch_size = batch_size
        self.model_name = model_name

    def extract_many(self, texts: Sequence[str]) -> list[tuple[EntityMention, ...]]:
        """Extract model-recognized mentions, deduplicated within each chunk."""
        if not texts:
            return []

        extracted: list[tuple[EntityMention, ...]] = []
        for document in self._nlp.pipe(texts, batch_size=self.batch_size):
            unique: dict[tuple[str, str], EntityMention] = {}
            for span in document.ents:
                root_pos = getattr(getattr(span, "root", None), "pos_", "")
                if root_pos in {"VERB", "AUX", "PRON", "DET", "ADP"}:
                    continue
                name = normalize_entity_name(span.text)
                if len(name) < 2 or not any(character.isalpha() for character in name):
                    continue
                entity_type = normalize_entity_type(span.label_)
                unique.setdefault(
                    (name, entity_type),
                    EntityMention(name=name, entity_type=entity_type),
                )
            extracted.append(tuple(unique.values()))

        if len(extracted) != len(texts):
            raise RuntimeError(
                "Entity model returned a different number of documents than input chunks."
            )
        return extracted


__all__ = [
    "EntityExtractionUnavailable",
    "EntityExtractor",
    "EntityMention",
    "ScispaCyEntityExtractor",
    "normalize_entity_name",
    "normalize_entity_type",
]
