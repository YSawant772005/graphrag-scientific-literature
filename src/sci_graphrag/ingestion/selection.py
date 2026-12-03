"""Deterministic supplemental-PMID selection for the approved Phase 1 corpus."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from sci_graphrag.io import sha256_ints


class InsufficientPMIDPoolError(RuntimeError):
    """Raised when the eligible pool cannot provide the required supplemental PMIDs."""


@dataclass(frozen=True)
class SelectionResult:
    """Auditable result of exclusive PubMedQA + seeded supplemental PMID selection."""

    esearch_count: int
    esearch_pmids: tuple[int, ...]
    pubmedqa_pmids: tuple[int, ...]
    excluded_overlap: tuple[int, ...]
    eligible_pmids: tuple[int, ...]
    supplemental_pmids: tuple[int, ...]
    final_pmids: tuple[int, ...]
    seed: int
    sampling_method: str

    @property
    def supplemental_size(self) -> int:
        return len(self.supplemental_pmids)

    @property
    def pubmedqa_size(self) -> int:
        return len(self.pubmedqa_pmids)

    def to_manifest(self, *, query_id: str, query: str, sort: str) -> dict[str, Any]:
        return {
            "query_id": query_id,
            "query": query,
            "esearch_sort": sort,
            "pmid_sorting": {
                "esearch_pool": "ascending integer PMID",
                "eligible_pool": "ascending integer PMID after PubMedQA exclusion",
                "supplemental_selected": "ascending integer PMID after seeded sampling",
                "final_corpus": "ascending integer PMID",
            },
            "esearch_count": self.esearch_count,
            "esearch_pmids": list(self.esearch_pmids),
            "esearch_pmids_sha256": sha256_ints(self.esearch_pmids),
            "esearch_pmids_count": len(self.esearch_pmids),
            "pubmedqa_pmids": list(self.pubmedqa_pmids),
            "pubmedqa_pmids_sha256": sha256_ints(self.pubmedqa_pmids),
            "pubmedqa_pmids_count": len(self.pubmedqa_pmids),
            "excluded_overlap_pmids": list(self.excluded_overlap),
            "eligible_pmids": list(self.eligible_pmids),
            "eligible_pmids_count": len(self.eligible_pmids),
            "eligible_pmids_sha256": sha256_ints(self.eligible_pmids),
            "sampling_method": self.sampling_method,
            "random_seed": self.seed,
            "supplemental_pmids": list(self.supplemental_pmids),
            "supplemental_pmids_sha256": sha256_ints(self.supplemental_pmids),
            "supplemental_pmids_count": len(self.supplemental_pmids),
            "final_pmids": list(self.final_pmids),
            "final_pmids_sha256": sha256_ints(self.final_pmids),
            "final_pmids_count": len(self.final_pmids),
        }


def select_supplemental_pmids(
    esearch_pmids: list[int] | tuple[int, ...],
    pubmedqa_pmids: list[int] | tuple[int, ...],
    *,
    supplemental_size: int,
    seed: int,
) -> SelectionResult:
    """Select supplemental PMIDs using deterministic seeded random sampling.

    Procedure:
    1. Deduplicate both inputs.
    2. Sort the complete ESearch pool ascending by PMID.
    3. Remove every PubMedQA PMID from the supplemental pool.
    4. Randomly sample ``supplemental_size`` records with ``random.Random(seed)``.
    5. Sort the selected supplemental PMIDs and the final union for stable storage.
    """
    if supplemental_size <= 0:
        raise ValueError("supplemental_size must be positive")

    full_pool = sorted({int(value) for value in esearch_pmids})
    qa_pool = sorted({int(value) for value in pubmedqa_pmids})
    qa_set = set(qa_pool)
    overlap = tuple(sorted(qa_set & set(full_pool)))
    eligible = tuple(value for value in full_pool if value not in qa_set)
    if len(eligible) < supplemental_size:
        raise InsufficientPMIDPoolError(
            f"Eligible pool has {len(eligible)} PMIDs after excluding {len(qa_pool)} "
            f"PubMedQA PMIDs; {supplemental_size} supplemental PMIDs are required."
        )

    rng = random.Random(seed)
    sampled = rng.sample(list(eligible), supplemental_size)
    supplemental = tuple(sorted(sampled))
    final = tuple(sorted(qa_set | set(supplemental)))
    if len(set(supplemental)) != supplemental_size:
        raise RuntimeError("Supplemental sampling produced duplicate PMIDs")
    if len(final) != len(qa_set) + supplemental_size:
        raise RuntimeError("Final PMID union contains unexpected overlap")

    return SelectionResult(
        esearch_count=len(full_pool),
        esearch_pmids=tuple(full_pool),
        pubmedqa_pmids=tuple(qa_pool),
        excluded_overlap=overlap,
        eligible_pmids=tuple(eligible),
        supplemental_pmids=supplemental,
        final_pmids=final,
        seed=seed,
        sampling_method=(
            "random.Random(seed).sample(sorted(set(esearch_pmids) - set(pubmedqa_pmids)), "
            "supplemental_size); selected list sorted ascending"
        ),
    )
