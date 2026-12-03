"""Tests for biomedical entity normalization and extraction."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from sci_graphrag.graph.entities import (
    EntityExtractionUnavailable,
    ScispaCyEntityExtractor,
    normalize_entity_name,
    normalize_entity_type,
)


def test_entity_names_and_labels_are_normalized() -> None:
    assert normalize_entity_name("  Tumor   Necrosis Factor ") == "tumor necrosis factor"
    assert normalize_entity_type("  gene or gene product ") == "GENE_OR_GENE_PRODUCT"
    assert normalize_entity_type("") == "ENTITY"


def test_scispacy_extractor_deduplicates_mentions_and_keeps_model_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeNLP:
        def pipe(self, texts: list[str], *, batch_size: int):
            assert texts == ["sample text", "empty"]
            assert batch_size == 8
            yield SimpleNamespace(
                ents=[
                    SimpleNamespace(
                        text=" Tumor  Necrosis Factor ",
                        label_="ENTITY",
                        root=SimpleNamespace(pos_="NOUN"),
                    ),
                    SimpleNamespace(
                        text="tumor necrosis factor",
                        label_="ENTITY",
                        root=SimpleNamespace(pos_="NOUN"),
                    ),
                    SimpleNamespace(
                        text="IL-6",
                        label_="GENE",
                        root=SimpleNamespace(pos_="PROPN"),
                    ),
                    SimpleNamespace(
                        text="accumulate",
                        label_="ENTITY",
                        root=SimpleNamespace(pos_="VERB"),
                    ),
                    SimpleNamespace(
                        text="x",
                        label_="ENTITY",
                        root=SimpleNamespace(pos_="NOUN"),
                    ),
                ]
            )
            yield SimpleNamespace(ents=[])

    spacy_module = types.ModuleType("spacy")
    spacy_module.load = lambda model: FakeNLP()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "spacy", spacy_module)

    extractor = ScispaCyEntityExtractor("en_core_sci_sm", batch_size=8)
    results = extractor.extract_many(["sample text", "empty"])

    assert [(mention.name, mention.entity_type) for mention in results[0]] == [
        ("tumor necrosis factor", "ENTITY"),
        ("il-6", "GENE"),
    ]
    assert results[1] == ()
    assert extractor.extract_many([]) == []


def test_missing_scispacy_model_is_reported_as_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spacy_module = types.ModuleType("spacy")

    def fail_load(model: str) -> object:
        raise OSError("model not installed")

    spacy_module.load = fail_load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "spacy", spacy_module)

    with pytest.raises(EntityExtractionUnavailable, match="en_core_sci_sm"):
        ScispaCyEntityExtractor("en_core_sci_sm")
