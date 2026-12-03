"""Unit tests for the ingestion orchestration using a fake NCBI client."""

from __future__ import annotations

from pathlib import Path

from sci_graphrag.config import reload_settings
from sci_graphrag.ingestion.models import (
    FetchReport,
    PubMedQARecord,
    PubMedRecord,
)
from sci_graphrag.ingestion.pipeline import run_ingestion
from sci_graphrag.io import read_json, read_jsonl


class FakeNCBIClient:
    tool = "test_tool"
    email = "test@example.org"
    api_key_used = False
    rate_limit = 3.0

    def esearch_all(
        self,
        term: str,
        *,
        range_width: int = 250000,
        max_pmid: int = 50000000,
        sort: str = "pub_date",
    ) -> tuple[int, list[int]]:
        return 20, list(range(1, 21))

    def fetch_records(
        self,
        pmids: list[int],
        *,
        source_track: str,
        batch_size: int = 100,
        raw_dir: Path | None = None,
    ) -> FetchReport:
        records = []
        for index, pmid in enumerate(pmids):
            retracted = source_track == "supplemental_query" and index == 0
            missing_abstract = source_track == "supplemental_query" and index == 1
            records.append(
                PubMedRecord(
                    pmid=pmid,
                    title=f"Title {pmid}",
                    abstract="" if missing_abstract else "Alpha beta gamma. Zeta delta epsilon.",
                    abstract_sections=(),
                    publication_date="2020-01-01",
                    publication_types=(
                        ("Retracted Publication",)
                        if retracted
                        else ("Journal Article",)
                    ),
                    retraction_flag=retracted,
                    has_abstract=not missing_abstract,
                    source_track=source_track,  # type: ignore[arg-type]
                    retrieved_at="2026-12-03T00:00:00+00:00",
                )
            )
        return FetchReport(
            records=tuple(records),
            requested_pmids=tuple(pmids),
            missing_pmids=(),
            duplicate_pmids=(),
            failed_batches=(),
            request_count=1,
        )


def test_run_ingestion_writes_manifests_and_flags_exclusions(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("GRAPHRAG_DATASET__TOTAL_CORPUS_SIZE", "5")
    monkeypatch.setenv("GRAPHRAG_DATASET__PUBMEDQA_EVAL_SIZE", "2")
    monkeypatch.setenv("GRAPHRAG_DATASET__SUPPLEMENTAL_SIZE", "3")
    monkeypatch.setenv("GRAPHRAG_DATASET__PUBMED_EMAIL", "test@example.org")
    monkeypatch.setenv("GRAPHRAG_PATHS__DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GRAPHRAG_PATHS__REPORTS_DIR", str(tmp_path / "reports"))
    settings = reload_settings()

    eval_records = [
        PubMedQARecord(
            pubid=1,
            question="Question 1?",
            long_answer="Answer 1.",
            final_decision="yes",
            context={"contexts": ["context"]},
        ),
        PubMedQARecord(
            pubid=2,
            question="Question 2?",
            long_answer="Answer 2.",
            final_decision="no",
            context={"contexts": ["context"]},
        ),
    ]
    monkeypatch.setattr(
        "sci_graphrag.ingestion.pipeline.load_pubmedqa_records",
        lambda settings: ([record.to_eval_dict() for record in eval_records], eval_records),
    )

    result = run_ingestion(settings, client=FakeNCBIClient())  # type: ignore[arg-type]

    assert len(result.articles) == 5
    assert len(result.selection.pubmedqa_pmids) == 2
    assert len(result.selection.supplemental_pmids) == 3
    assert len(set(result.selection.final_pmids)) == 5

    data_dir = tmp_path / "data"
    articles = list(read_jsonl(data_dir / "processed" / "articles_all.jsonl"))
    chunkable = list(read_jsonl(data_dir / "processed" / "articles_chunkable.jsonl"))
    excluded = list(read_jsonl(data_dir / "processed" / "excluded_records.jsonl"))
    eval_rows = list(read_jsonl(data_dir / "evaluation" / "pubmedqa_eval.jsonl"))
    metadata = read_json(data_dir / "manifests" / "retrieval_metadata.json")

    assert len(articles) == 5
    assert len(chunkable) == 3
    assert len(excluded) == 2
    assert len(eval_rows) == 2
    assert {row["pubid"] for row in eval_rows} == {1, 2}
    assert eval_rows[0]["question"] == "Question 1?"
    assert eval_rows[0]["long_answer"] == "Answer 1."
    assert eval_rows[0]["final_decision"] == "yes"
    assert "Question 1?" not in (data_dir / "processed" / "articles_all.jsonl").read_text(
        encoding="utf-8"
    )
    assert metadata["validation"]["retraction_related_count"] == 1
    assert metadata["validation"]["missing_abstract_count"] == 1
    assert metadata["ncbi"]["api_key_used"] is False
    assert metadata["ncbi"]["email_parameter_used"] is True
    assert "email" not in metadata["ncbi"]
    assert metadata["selection"]["seed"] == settings.dataset.seed
