"""Unit tests for deterministic supplemental-PMID selection."""

from __future__ import annotations

import pytest

from sci_graphrag.ingestion.selection import (
    InsufficientPMIDPoolError,
    select_supplemental_pmids,
)


def test_supplemental_selection_is_seeded_and_exclusive() -> None:
    esearch = list(range(1, 21)) + [1, 2, 3]
    pubmedqa = [2, 4, 6]

    first = select_supplemental_pmids(esearch, pubmedqa, supplemental_size=8, seed=42)
    second = select_supplemental_pmids(esearch, pubmedqa, supplemental_size=8, seed=42)

    assert first.supplemental_pmids == second.supplemental_pmids
    assert len(first.supplemental_pmids) == 8
    assert len(set(first.supplemental_pmids)) == 8
    assert not set(first.supplemental_pmids) & set(pubmedqa)
    assert first.excluded_overlap == (2, 4, 6)
    assert first.esearch_pmids == tuple(range(1, 21))
    assert first.eligible_pmids == tuple(
        value for value in range(1, 21) if value not in {2, 4, 6}
    )
    assert first.final_pmids == tuple(sorted([*pubmedqa, *first.supplemental_pmids]))
    assert first.seed == 42
    assert "random.Random(seed)" in first.sampling_method


def test_different_seed_changes_sample() -> None:
    esearch = list(range(1, 101))
    first = select_supplemental_pmids(esearch, [], supplemental_size=10, seed=42)
    second = select_supplemental_pmids(esearch, [], supplemental_size=10, seed=43)

    assert first.supplemental_pmids != second.supplemental_pmids


def test_insufficient_pool_raises_without_substitution() -> None:
    with pytest.raises(InsufficientPMIDPoolError, match="Eligible pool has 2 PMIDs"):
        select_supplemental_pmids([1, 2, 3], [3], supplemental_size=3, seed=42)


def test_manifest_contains_hashes_and_counts() -> None:
    result = select_supplemental_pmids([10, 11, 12, 13], [10], supplemental_size=2, seed=7)
    manifest = result.to_manifest(
        query_id="test_query",
        query="test query string",
        sort="pub_date",
    )

    assert manifest["query_id"] == "test_query"
    assert manifest["esearch_count"] == 4
    assert manifest["esearch_pmids"] == [10, 11, 12, 13]
    assert manifest["eligible_pmids"] == [11, 12, 13]
    assert manifest["pubmedqa_pmids_count"] == 1
    assert manifest["supplemental_pmids_count"] == 2
    assert manifest["final_pmids_count"] == 3
    assert manifest["pmid_sorting"]["esearch_pool"] == "ascending integer PMID"
    assert len(manifest["eligible_pmids_sha256"]) == 64
    assert len(manifest["final_pmids_sha256"]) == 64
