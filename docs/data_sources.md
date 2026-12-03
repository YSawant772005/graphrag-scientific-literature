# Phase 1 data sources and selection

## Approved sources

| Source | Use | Records |
| --- | --- | --- |
| `qiaojin/PubMedQA`, config `pqa_labeled`, split `train` | Evaluation-only questions, long answers, decisions, context labels; PMID mapping | 1,000 |
| NCBI PubMed E-utilities | Retrieval corpus: titles, abstracts, publication dates, publication types | 1,000 PubMedQA-linked + 4,000 supplemental |

The 1,000 PubMedQA-linked abstracts are included in the retrieval corpus by design. The evaluation fields are stored separately and are never chunked, embedded, or inserted into the graph.

## Exact supplemental query

```text
((clinical trial[Publication Type]) OR (observational study[Publication Type]) OR (randomized controlled trial[Publication Type])) AND humans[MeSH Terms] AND hasabstract[text] AND English[lang] AND ("2018/01/01"[Date - Publication] : "2024/12/31"[Date - Publication])
```

Query ID:

```text
clinical_human_trials_observational_2018_2024_v1
```

ESearch parameters:

| Parameter | Value |
| --- | --- |
| `db` | `pubmed` |
| `retmode` | `json` |
| `sort` | `pub_date` |
| `retmax` | `9,999` per request |
| `tool` | `sci_graphrag_phase1` (configurable) |
| `email` | Configured contact email; value is not persisted |
| `api_key` | Optional, from environment only |

A read-only feasibility check on 2026-12-03 returned **316,103** matching records. Its first
9,999-ID response was only a preflight sample, not the overlap check used for selection.
The full Phase 1 run partitioned the query by non-overlapping PMID ranges, recursively split
any range above the 9,999-result ceiling, and verified the complete pool against ESearch's
reported count.

## Full-run results (2026-12-03)

| Validation | Result |
| --- | ---: |
| Complete ESearch PMID pool | 316,103 unique; verified against reported count |
| PubMedQA PMID matches | 1,000 of 1,000 |
| Overlap between full query pool and PubMedQA | 0 |
| Eligible supplemental pool | 316,103 |
| Seeded supplemental PMIDs selected | 4,000 |
| Final unique corpus PMIDs | 5,000 |
| PubMedQA EFetch records | 1,000; none missing or duplicated |
| Supplemental EFetch records | 4,000; none missing or duplicated |
| Missing abstracts | 0 |
| Retraction-related records | 10 flagged; excluded from chunking |
| Chunkable articles | 4,990 |

The fixed-size, sentence-based, and semantic strategies generated 15,567, 16,891, and
33,683 chunks respectively (1,312,042 total chunk tokens per strategy). Every chunk has a
matching 384-dimensional embedding. The selection manifest stores the complete PMID pool,
the PubMedQA and eligible lists, the random seed, sorting procedure, selected PMIDs, and
SHA-256 hashes.

## Selection procedure

1. Load all 1,000 PubMedQA `pubid` values.
2. Run the exact ESearch query and collect its complete PMID pool through non-overlapping
   PMID ranges, recursively splitting any range that exceeds the ESearch result ceiling.
   Verify the collected unique-ID count against the query's reported total.
3. Deduplicate the ESearch PMIDs and sort ascending.
4. Remove every PubMedQA PMID from the supplemental pool.
5. Select 4,000 PMIDs with:

   ```text
   random.Random(seed).sample(sorted(eligible_pmids), 4000)
   ```

6. Sort the selected supplemental PMIDs ascending for stable storage.
7. Build the final corpus as the union of the 1,000 PubMedQA PMIDs and the 4,000 supplemental PMIDs.
8. Save the query, complete PMID pool, seed, sorting rule, selected lists, hashes, and retrieval metadata under `data/manifests/` and `data/raw/pubmed/`.

The default seed is `42` and can be changed with `GRAPHRAG_DATASET__SEED`.

## Duplicate and missing-record rules

- Deduplicate by PMID at selection and parse time.
- Do not use approximate text matching.
- Do not silently replace a missing PMID.
- Missing abstracts and retraction-related publication types are flagged in `data/processed/excluded_records.jsonl`.
- Flagged records remain in `articles_all.jsonl`; they are excluded from `articles_chunkable.jsonl` and reported.
- If the final unique PMID count is not exactly 5,000, ingestion fails after writing the audit artifacts. No replacement PMIDs are selected automatically.

## Provenance fields

The retrieval metadata records:

- Exact query and query ID.
- ESearch count and returned PMID count.
- Complete ESearch PMID pool and the final selected PMID lists.
- Effective NCBI tool, whether the contact-email parameter was used (not its value),
  API-key-used flag (never the key value), and rate limit.
- Retrieval timestamp.
- Fetch batch sizes and request counts.
- Missing PMIDs, duplicate PMIDs, and failed batches.
- Selection seed, sampling method, eligible-pool size, and SHA-256 hashes for the full and selected PMID lists.

## Known limitations

- NCBI PubMed content can change after retrieval; the saved PMID lists and raw XML snapshots are the reproducible snapshot.
- `pub_date` ESearch ordering is not used as the final selection criterion; the complete saved PMID pool plus the seeded sample is authoritative.
- PMID order is not a guarantee of publication date; actual dates are preserved from EFetch.
- The query is scoped to human clinical research, not all biomedical literature. This is intentional and aligned with PubMedQA.
- HDBSCAN is optional and requires an additional package; the default semantic strategy is deterministic agglomerative clustering.
- The full run used the default CPU device and required substantial time for semantic
  clustering and embedding generation; a GPU may reduce runtime.
