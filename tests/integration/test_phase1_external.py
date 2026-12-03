"""Live Phase 1 source checks; opt in with RUN_INTEGRATION_TESTS=1."""

from __future__ import annotations

import os

import pytest

from sci_graphrag.config import reload_settings
from sci_graphrag.ingestion.pubmed import NCBIClient
from sci_graphrag.ingestion.pubmedqa import load_pubmedqa_rows

pytestmark = pytest.mark.integration

if os.getenv("RUN_INTEGRATION_TESTS") != "1":
    pytest.skip(
        "Set RUN_INTEGRATION_TESTS=1 to run live NCBI/PubMedQA checks.",
        allow_module_level=True,
    )

EMAIL = os.getenv("NCBI_EMAIL")
if not EMAIL:
    pytest.skip("Set NCBI_EMAIL to run live NCBI checks.", allow_module_level=True)


def test_pubmedqa_labeled_split_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    settings = reload_settings()
    rows = load_pubmedqa_rows(settings, max_records=2)

    assert len(rows) == 2
    assert {"pubid", "question", "long_answer", "final_decision", "context"} <= set(rows[0])


def test_ncbi_query_and_efetch_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NCBI_EMAIL", EMAIL)
    settings = reload_settings()
    client = NCBIClient(
        tool=settings.dataset.pubmed_tool,
        email=EMAIL,
        rate_limit=3.0,
    )
    narrow_query = (
        f"({settings.dataset.pubmed_query}) AND "
        '("2024/01/01"[Date - Publication] : "2024/01/07"[Date - Publication])'
    )
    count, pmids = client.esearch_all(
        narrow_query,
        range_width=settings.dataset.pubmed_pmid_range_width,
        max_pmid=settings.dataset.pubmed_max_pmid,
    )
    assert count > 0
    assert len(pmids) == count
    assert len(set(pmids)) == count

    report = client.fetch_records([21645374, 16418930], source_track="pubmedqa_linked")
    assert not report.missing_pmids
    assert len(report.records) == 2
    assert all(record.title for record in report.records)
    assert all(record.abstract for record in report.records)
