"""Phase 1 ingestion orchestration: PubMedQA + NCBI PubMed E-utilities."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sci_graphrag.config import Settings
from sci_graphrag.ingestion.models import FetchReport, PubMedQARecord, PubMedRecord
from sci_graphrag.ingestion.pubmed import NCBIClient
from sci_graphrag.ingestion.pubmedqa import (
    load_pubmedqa_records,
    write_pubmedqa_artifacts,
)
from sci_graphrag.ingestion.selection import SelectionResult, select_supplemental_pmids
from sci_graphrag.io import ensure_dir, sha256_file, write_json, write_jsonl

LOGGER = logging.getLogger(__name__)


class Phase1ValidationError(RuntimeError):
    """Raised when Phase 1 validation cannot meet the approved corpus contract."""


@dataclass(frozen=True)
class IngestionResult:
    """In-memory result of the Phase 1 ingestion stage."""

    articles: tuple[PubMedRecord, ...]
    eval_records: tuple[PubMedQARecord, ...]
    selection: SelectionResult
    fetch_reports: tuple[FetchReport, ...]
    metadata: dict[str, Any]
    paths: dict[str, Path]


def _resolve_email(settings: Settings) -> str:
    email = settings.dataset.pubmed_email.strip()
    if not email:
        raise Phase1ValidationError(
            "NCBI email is required. Set GRAPHRAG_DATASET__PUBMED_EMAIL or NCBI_EMAIL."
        )
    return email


def _fetch_manifest(report: FetchReport) -> dict[str, Any]:
    return {
        "requested_pmids_count": len(report.requested_pmids),
        "returned_records_count": len(report.records),
        "missing_pmids": list(report.missing_pmids),
        "duplicate_pmids": list(report.duplicate_pmids),
        "failed_batches": list(report.failed_batches),
        "request_count": report.request_count,
        "raw_xml_files": len(report.raw_xml_paths),
    }


def _validate_selection_counts(*, settings: Settings, selection: SelectionResult) -> None:
    expected_eval = settings.dataset.pubmedqa_eval_size
    expected_supplemental = settings.dataset.supplemental_size
    expected_total = settings.dataset.total_corpus_size
    if selection.pubmedqa_size != expected_eval:
        raise Phase1ValidationError(
            "PubMedQA PMID count does not match the approved evaluation size: "
            f"expected {expected_eval}, got {selection.pubmedqa_size}"
        )
    if selection.supplemental_size != expected_supplemental:
        raise Phase1ValidationError(
            "Supplemental PMID count does not match the approved size: "
            f"expected {expected_supplemental}, got {selection.supplemental_size}"
        )
    if len(set(selection.final_pmids)) != expected_total:
        raise Phase1ValidationError(
            f"Final PMID union: expected {expected_total} unique PMIDs, "
            f"got {len(set(selection.final_pmids))}"
        )


def run_ingestion(
    settings: Settings,
    *,
    client: NCBIClient | None = None,
) -> IngestionResult:
    """Run the approved Phase 1 ingestion workflow and write auditable artifacts."""
    email = _resolve_email(settings)
    raw_dir = ensure_dir(Path(settings.paths.raw_data_dir))
    processed_dir = ensure_dir(Path(settings.paths.processed_data_dir))
    evaluation_dir = ensure_dir(Path(settings.paths.evaluation_dir))
    manifests_dir = ensure_dir(Path(settings.paths.manifests_dir))
    raw_qa_dir = ensure_dir(raw_dir / "pubmedqa")
    raw_pubmed_dir = ensure_dir(raw_dir / "pubmed")
    raw_esearch_dir = ensure_dir(raw_pubmed_dir / "esearch")
    raw_efetch_dir = ensure_dir(raw_pubmed_dir / "efetch")
    raw_pmid_dir = ensure_dir(raw_pubmed_dir / "selected_pmids")

    qa_rows, eval_records = load_pubmedqa_records(settings)
    qa_pmids = sorted({record.pubid for record in eval_records})
    if len(eval_records) != settings.dataset.pubmedqa_eval_size:
        raise Phase1ValidationError(
            "PubMedQA evaluation rows: expected "
            f"{settings.dataset.pubmedqa_eval_size}, got {len(eval_records)}"
        )

    active_client = client or NCBIClient(
        tool=settings.dataset.pubmed_tool,
        email=email,
        api_key=(
            settings.dataset.pubmed_api_key.get_secret_value()
            if settings.dataset.pubmed_api_key is not None
            else None
        ),
        rate_limit=settings.dataset.pubmed_rate_limit,
    )

    LOGGER.info("Fetching %d PubMedQA-linked PubMed records", len(qa_pmids))
    qa_fetch = active_client.fetch_records(
        qa_pmids,
        source_track="pubmedqa_linked",
        batch_size=settings.dataset.pubmed_fetch_batch_size,
        raw_dir=raw_efetch_dir,
    )

    LOGGER.info("Running ESearch for the approved supplemental query")
    esearch_count, esearch_pmids = active_client.esearch_all(
        settings.dataset.pubmed_query,
        range_width=settings.dataset.pubmed_pmid_range_width,
        max_pmid=settings.dataset.pubmed_max_pmid,
        sort="pub_date",
    )
    if esearch_count != len(set(esearch_pmids)):
        raise Phase1ValidationError(
            "Complete ESearch PMID pool verification failed: "
            f"reported {esearch_count} records but received "
            f"{len(set(esearch_pmids))} unique PMIDs."
        )
    selection = select_supplemental_pmids(
        esearch_pmids,
        qa_pmids,
        supplemental_size=settings.dataset.supplemental_size,
        seed=settings.dataset.seed,
    )
    _validate_selection_counts(settings=settings, selection=selection)
    selection_manifest = selection.to_manifest(
        query_id=settings.dataset.pubmed_query_id,
        query=settings.dataset.pubmed_query,
        sort="pub_date",
    )
    selection_manifest["verified_esearch_count"] = esearch_count
    selection_manifest["esearch_method"] = (
        "single ESearch result set"
        if esearch_count <= 9999
        else "non-overlapping PMID range partitions with recursive splitting"
    )
    selection_manifest["pmid_range_width"] = settings.dataset.pubmed_pmid_range_width
    selection_manifest["max_pmid"] = settings.dataset.pubmed_max_pmid
    write_json(raw_esearch_dir / f"{settings.dataset.pubmed_query_id}.json", selection_manifest)
    write_json(
        raw_pmid_dir / "pubmedqa_linked.json",
        {"pmids": list(qa_pmids), "count": len(qa_pmids)},
    )
    write_json(
        raw_pmid_dir / "supplemental_query.json",
        {"pmids": list(selection.supplemental_pmids), "count": selection.supplemental_size},
    )
    write_json(manifests_dir / "pmid_selection.json", selection_manifest)

    LOGGER.info("Fetching %d supplemental PubMed records", selection.supplemental_size)
    supplemental_fetch = active_client.fetch_records(
        list(selection.supplemental_pmids),
        source_track="supplemental_query",
        batch_size=settings.dataset.pubmed_fetch_batch_size,
        raw_dir=raw_efetch_dir,
    )

    by_pmid: dict[int, PubMedRecord] = {}
    duplicate_pmids: set[int] = set()
    for report in (qa_fetch, supplemental_fetch):
        for record in report.records:
            if record.pmid in by_pmid:
                duplicate_pmids.add(record.pmid)
                continue
            by_pmid[record.pmid] = record

    expected_pmids = set(selection.final_pmids)
    missing_pmids = sorted(expected_pmids - set(by_pmid))
    unexpected_pmids = sorted(set(by_pmid) - expected_pmids)
    articles = tuple(by_pmid[pmid] for pmid in selection.final_pmids if pmid in by_pmid)

    retraction_records = [record for record in articles if record.retraction_flag]
    missing_abstract_records = [record for record in articles if not record.has_abstract]
    excluded_rows: list[dict[str, Any]] = []
    for record in articles:
        reasons = []
        if not record.has_abstract:
            reasons.append("missing_abstract")
        if record.retraction_flag:
            reasons.append("retraction_related")
        if reasons:
            excluded_rows.append(
                {
                    "pmid": record.pmid,
                    "reasons": reasons,
                    "source_track": record.source_track,
                    "title": record.title,
                    "publication_types": list(record.publication_types),
                }
            )
    chunkable = tuple(
        record
        for record in articles
        if record.has_abstract and not record.retraction_flag
    )

    raw_qa_path = raw_qa_dir / f"{settings.dataset.pubmedqa_subset}.jsonl"
    eval_path = evaluation_dir / "pubmedqa_eval.jsonl"
    write_pubmedqa_artifacts(
        qa_rows,
        eval_records,
        raw_path=raw_qa_path,
        eval_path=eval_path,
    )
    articles_path = processed_dir / "articles_all.jsonl"
    chunkable_path = processed_dir / "articles_chunkable.jsonl"
    excluded_path = processed_dir / "excluded_records.jsonl"
    write_jsonl(articles_path, (record.to_dict() for record in articles))
    write_jsonl(chunkable_path, (record.to_dict() for record in chunkable))
    write_jsonl(excluded_path, excluded_rows)

    fetch_reports = (qa_fetch, supplemental_fetch)
    metadata = {
        "retrieved_at": datetime.now(UTC).isoformat(),
        "query_id": settings.dataset.pubmed_query_id,
        "query": settings.dataset.pubmed_query,
        "query_sort": "pub_date",
        "ncbi": {
            "tool": active_client.tool,
            "email_parameter_used": True,
            "api_key_used": active_client.api_key_used,
            "effective_rate_limit_per_second": active_client.rate_limit,
        },
        "settings": {
            "pubmedqa_dataset_id": settings.dataset.pubmedqa_dataset_id,
            "pubmedqa_subset": settings.dataset.pubmedqa_subset,
            "pubmedqa_split": settings.dataset.pubmedqa_split,
            "pubmed_pmid_range_width": settings.dataset.pubmed_pmid_range_width,
            "pubmed_max_pmid": settings.dataset.pubmed_max_pmid,
            "pubmed_fetch_batch_size": settings.dataset.pubmed_fetch_batch_size,
        },
        "esearch": {
            "method": (
                "single ESearch result set"
                if esearch_count <= 9999
                else "non-overlapping PMID range partitions with recursive splitting"
            ),
            "count": esearch_count,
            "pmids_returned": len(selection.esearch_pmids),
            "pmids_unique": len(set(selection.esearch_pmids)),
            "complete_pool_verified": len(selection.esearch_pmids) == esearch_count,
        },
        "fetch_reports": {
            "pubmedqa_linked": _fetch_manifest(qa_fetch),
            "supplemental_query": _fetch_manifest(supplemental_fetch),
        },
        "selection": {
            "seed": selection.seed,
            "sampling_method": selection.sampling_method,
            "excluded_overlap_pmids": list(selection.excluded_overlap),
            "eligible_pmids_count": len(selection.eligible_pmids),
        },
        "validation": {
            "expected_total": settings.dataset.total_corpus_size,
            "articles_all_count": len(articles),
            "articles_chunkable_count": len(chunkable),
            "missing_pmids": missing_pmids,
            "unexpected_pmids": unexpected_pmids,
            "duplicate_pmids": sorted(duplicate_pmids),
            "retraction_related_count": len(retraction_records),
            "missing_abstract_count": len(missing_abstract_records),
            "excluded_from_chunking_count": len(excluded_rows),
        },
    }
    write_json(manifests_dir / "retrieval_metadata.json", metadata)

    corpus_manifest = {
        "phase": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "source_tracks": Counter(record.source_track for record in articles),
        "counts": {
            "pubmedqa_eval_rows": len(eval_records),
            "pubmedqa_linked_articles": sum(
                1 for record in articles if record.source_track == "pubmedqa_linked"
            ),
            "supplemental_articles": sum(
                1 for record in articles if record.source_track == "supplemental_query"
            ),
            "articles_all": len(articles),
            "articles_chunkable": len(chunkable),
            "retraction_related": len(retraction_records),
            "missing_abstract": len(missing_abstract_records),
        },
        "unique_pmids": len({record.pmid for record in articles}),
        "files": {
            "articles_all": str(articles_path),
            "articles_all_sha256": sha256_file(articles_path),
            "articles_chunkable": str(chunkable_path),
            "articles_chunkable_sha256": sha256_file(chunkable_path),
            "excluded_records": str(excluded_path),
            "excluded_records_sha256": sha256_file(excluded_path),
            "pubmedqa_eval": str(eval_path),
            "pubmedqa_eval_sha256": sha256_file(eval_path),
            "pubmedqa_raw": str(raw_qa_path),
            "pubmedqa_raw_sha256": sha256_file(raw_qa_path),
        },
        "selection_manifest_sha256": sha256_file(manifests_dir / "pmid_selection.json"),
    }
    corpus_manifest["source_tracks"] = dict(corpus_manifest["source_tracks"])
    write_json(manifests_dir / "corpus_manifest.json", corpus_manifest)

    paths = {
        "articles_all": articles_path,
        "articles_chunkable": chunkable_path,
        "excluded_records": excluded_path,
        "pubmedqa_eval": eval_path,
        "pmid_selection": manifests_dir / "pmid_selection.json",
        "retrieval_metadata": manifests_dir / "retrieval_metadata.json",
        "corpus_manifest": manifests_dir / "corpus_manifest.json",
    }

    if len(articles) != settings.dataset.total_corpus_size:
        raise Phase1ValidationError(
            "Final corpus does not meet the approved 5,000-record target: "
            f"got {len(articles)} articles; missing PMIDs={len(missing_pmids)}, "
            f"failed batches={qa_fetch.failed_batches + supplemental_fetch.failed_batches}. "
            "No replacement PMIDs were silently selected."
        )
    if missing_pmids or unexpected_pmids or duplicate_pmids:
        raise Phase1ValidationError(
            "Final corpus validation failed: "
            f"missing={missing_pmids[:10]}, unexpected={unexpected_pmids[:10]}, "
            f"duplicates={sorted(duplicate_pmids)[:10]}"
        )

    LOGGER.info(
        "Ingestion complete: articles=%d chunkable=%d retracted=%d missing_abstract=%d",
        len(articles),
        len(chunkable),
        len(retraction_records),
        len(missing_abstract_records),
    )
    return IngestionResult(
        articles=articles,
        eval_records=tuple(eval_records),
        selection=selection,
        fetch_reports=fetch_reports,
        metadata=metadata,
        paths=paths,
    )
