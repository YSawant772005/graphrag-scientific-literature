"""PubMedQA loading and evaluation-only artifact writing."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sci_graphrag.config import Settings
from sci_graphrag.ingestion.models import PubMedQARecord
from sci_graphrag.io import write_jsonl

LOGGER = logging.getLogger(__name__)


def load_pubmedqa_rows(
    settings: Settings,
    *,
    max_records: int | None = None,
) -> list[dict[str, Any]]:
    """Load the approved PubMedQA split through Hugging Face Datasets."""
    from datasets import load_dataset

    token = (
        settings.dataset.hf_token.get_secret_value()
        if settings.dataset.hf_token is not None
        else None
    )
    dataset = load_dataset(
        settings.dataset.pubmedqa_dataset_id,
        settings.dataset.pubmedqa_subset,
        split=settings.dataset.pubmedqa_split,
        token=token,
    )
    if max_records is not None:
        dataset = dataset.select(range(min(len(dataset), max_records)))
    rows = [dict(row) for row in dataset]
    LOGGER.info(
        "Loaded %d PubMedQA rows from %s/%s",
        len(rows),
        settings.dataset.pubmedqa_dataset_id,
        settings.dataset.pubmedqa_subset,
    )
    return rows


def normalize_pubmedqa_row(row: Mapping[str, Any]) -> PubMedQARecord:
    """Convert a raw PubMedQA row into the evaluation-only record shape."""
    context = row.get("context") or {}
    if not isinstance(context, Mapping):
        raise ValueError("PubMedQA context must be a mapping")
    return PubMedQARecord(
        pubid=int(row["pubid"]),
        question=str(row["question"]),
        long_answer=str(row["long_answer"]),
        final_decision=str(row["final_decision"]),
        context=dict(context),
    )


def load_pubmedqa_records(
    settings: Settings,
    *,
    max_records: int | None = None,
) -> tuple[list[dict[str, Any]], list[PubMedQARecord]]:
    """Load raw rows and normalized evaluation records."""
    rows = load_pubmedqa_rows(settings, max_records=max_records)
    records = [normalize_pubmedqa_row(row) for row in rows]
    return rows, records


def write_pubmedqa_artifacts(
    rows: list[dict[str, Any]],
    records: list[PubMedQARecord],
    *,
    raw_path: Path,
    eval_path: Path,
) -> None:
    """Write raw PubMedQA rows and the separate evaluation-only JSONL file."""
    write_jsonl(raw_path, rows)
    write_jsonl(eval_path, (record.to_eval_dict() for record in records))
    LOGGER.info("Wrote PubMedQA raw rows to %s and evaluation rows to %s", raw_path, eval_path)
