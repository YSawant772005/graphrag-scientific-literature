"""Data models for the approved Phase 1 PubMed and PubMedQA ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

SourceTrack = Literal["pubmedqa_linked", "supplemental_query"]


@dataclass(frozen=True)
class PubMedQARecord:
    """Evaluation-only PubMedQA row. These fields are never embedded as corpus text."""

    pubid: int
    question: str
    long_answer: str
    final_decision: str
    context: dict[str, Any] = field(default_factory=dict)

    def to_eval_dict(self) -> dict[str, Any]:
        return {
            "pubid": self.pubid,
            "question": self.question,
            "long_answer": self.long_answer,
            "final_decision": self.final_decision,
            "context": self.context,
        }


@dataclass(frozen=True)
class PubMedRecord:
    """Normalized PubMed article retrieved through NCBI E-utilities."""

    pmid: int
    title: str
    abstract: str
    abstract_sections: tuple[dict[str, str], ...]
    publication_date: str
    publication_types: tuple[str, ...]
    retraction_flag: bool
    has_abstract: bool
    source_track: SourceTrack
    source: str = "ncbi_eutils"
    retrieved_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "pmid": self.pmid,
            "doc_id": f"pmid:{self.pmid}",
            "title": self.title,
            "abstract": self.abstract,
            "abstract_sections": list(self.abstract_sections),
            "publication_date": self.publication_date,
            "publication_types": list(self.publication_types),
            "retraction_flag": self.retraction_flag,
            "has_abstract": self.has_abstract,
            "source_track": self.source_track,
            "source": self.source,
            "retrieved_at": self.retrieved_at,
        }


@dataclass(frozen=True)
class FetchReport:
    """Result and audit information for a batched EFetch operation."""

    records: tuple[PubMedRecord, ...]
    requested_pmids: tuple[int, ...]
    missing_pmids: tuple[int, ...]
    duplicate_pmids: tuple[int, ...]
    failed_batches: tuple[int, ...]
    request_count: int
    raw_xml_paths: tuple[str, ...] = ()
