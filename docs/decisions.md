# Architecture decision records

Later phases may supersede an accepted decision only with a new record and explicit approval.

## ADR-001 — Isolated Python 3.11 environment

**Decision:** Use Python 3.11, `pyproject.toml`, and a project-local `.venv`.

**Reason:** The machine's global environment has NumPy 2.1.3, while SciSpacy 0.6.x requires NumPy <2.0. Isolation prevents conflicts with DevAssist TurboVec and other projects.

**Status:** Accepted in Phase 0.

## ADR-002 — Import package name

**Decision:** Use `sci_graphrag` as the Python import package; distribution name is `sci-graphrag`.

**Reason:** Avoids collision with Microsoft's `graphrag` package while keeping the repository name unchanged.

**Status:** Accepted in Phase 0.

## ADR-003 — Neo4j via Docker Compose with verified versions

**Decision:** Use Docker Compose for Neo4j Community with APOC and GDS plugins. Defaults recorded on 2026-12-03:

| Component | Default | Verification |
| --- | --- | --- |
| Neo4j image | `neo4j:2026.10.2` | Docker Hub tag API returned an active tag with amd64 and arm64 images; digest `sha256:49a4f9f3267b4631ff67ea722b7685bd9e66d8167d21a80d3d2e4f6ac6f95186` for amd64. |
| APOC | `2026.10.2` | APOC release matching convention: APOC year/month must match Neo4j year/month. |
| GDS | `2026.10` | GDS 2026.10 supports Neo4j 2026.10.x. |
| Vector storage | `LIST<FLOAT>` on `Chunk.embedding` | Neo4j Community supports `LIST<FLOAT>` vector indices; cosine similarity and dimensions 1–4096 are supported. |

Sources checked:

- `https://hub.docker.com/v2/repositories/library/neo4j/tags?page_size=20&name=2026.10.2`
- Neo4j APOC installation documentation: `https://neo4j.com/docs/apoc/current/installation/`
- Neo4j GDS installation documentation: `https://neo4j.com/docs/graph-data-science/current/installation/`
- Neo4j vector index documentation: `https://neo4j.com/docs/cypher-manual/current/indexes/semantic-indexes/vector-indexes/`

All values are configurable in `.env` and mirrored in `Settings.graph`. Docker was not running during Phase 0, so no container was started and no integration test was claimed.

**Status:** Accepted with actual database testing deferred.

## ADR-004 — Primary semantic chunking method

**Decision:** Use embedding-based agglomerative clustering as the default semantic chunking strategy in Phase 1. Keep HDBSCAN as a configurable alternative; use t-SNE only for diagnostics/visualization.

**Reason:** Agglomerative clustering is deterministic, needs no minimum-cluster-size tuning, and is easier to justify with a small corpus. HDBSCAN is useful for irregular cluster shapes but adds sensitivity to parameters.

**Status:** Proposed for Phase 1; no implementation in Phase 0.

## ADR-005 — Demo frontend

**Decision:** Use Streamlit for Phase 5.

**Reason:** Faster iteration for a research demo and sufficient for showing retrieved chunks, graph neighborhoods, and answers. Gradio remains a fallback if deployment constraints change.

**Status:** Proposed for Phase 5; no implementation in Phase 0.

## ADR-006 — Dataset access issue is not a replacement trigger

**Decision:** Keep `alexaapo/scientific_papers` as the specified abstract source until an explicit replacement is approved.

**Reason:** An unauthenticated preflight request returned HTTP 401. The dataset must not be silently changed.

**Status:** Superseded by ADR-010 after the user explicitly approved NCBI E-utilities as the primary source.

## ADR-007 — Configuration strategy

**Decision:** Use `pydantic-settings` with nested groups, `__` delimiter, and `SecretStr` for credentials.

**Reason:** Typed validation catches cross-field errors early, and `SecretStr` avoids accidental credential disclosure in representations and logs.

**Status:** Accepted in Phase 0.

## ADR-008 — No placeholder source modules

**Decision:** Do not create empty modules for phases 1–5. Use `README.md`/`.gitkeep` in reserved directories instead.

**Reason:** The user explicitly requested that later-phase functionality not be implemented or stubbed.

**Status:** Accepted in Phase 0.

## ADR-009 — Phase-gated delivery

**Decision:** Complete, test, commit, report, and stop after each phase. Start the next phase only after explicit approval.

**Reason:** Matches the user's required workflow and keeps the audit trail clear.

**Status:** Accepted in Phase 0.

## ADR-010 — NCBI E-utilities as the primary Phase 1 source

**Decision:** Use NCBI PubMed E-utilities as the primary abstract source, with `qiaojin/PubMedQA` `pqa_labeled` as the evaluation-only PubMedQA source.

**Context:** `alexaapo/scientific_papers` returned HTTP 401 without a token. The user explicitly approved NCBI E-utilities after a read-only feasibility check. A live test retrieved all 1,000 PubMedQA PMIDs with titles, abstracts, and publication dates.

**Constraints:**

- Preserve all 1,000 original `pubid` values.
- Retrieve the corresponding records by exact PMID.
- Select 4,000 additional PMIDs from a fixed documented query.
- Respect NCBI rate limits (3 req/s without key, 10 req/s with key).
- Send `tool` and contact `email` only as E-utilities parameters; never persist the email
  value or API key.
- Record query, retrieval date, full PMID pool, and selection metadata.

**Status:** Accepted and implemented in Phase 1.

## ADR-011 — Seeded random supplemental sampling

**Decision:** Select the 4,000 supplemental PMIDs using deterministic seeded random sampling from the complete ESearch pool after excluding every PubMedQA PMID.

Procedure:

```text
eligible = sorted(set(esearch_pmids) - set(pubmedqa_pmids))
supplemental = sorted(random.Random(seed).sample(eligible, 4000))
```

**Reason:** The user required seeded random sampling rather than evenly spaced index selection. The complete pool, Python sorting rule, seed, and final selected list are saved so the selection can be reproduced exactly.

**Status:** Accepted and implemented in Phase 1.

## ADR-012 — Evaluation-only PubMedQA fields

**Decision:** Keep PubMedQA questions, `long_answer`, `final_decision`, and context labels in a separate evaluation artifact. They are never chunked, embedded, or inserted into the retrieval corpus.

**Reason:** Prevent evaluation leakage while still allowing the 1,000 PubMedQA-linked article abstracts to serve as retrieval documents.

**Status:** Accepted and implemented in Phase 1.

## ADR-013 — Phase 2 graph schema and similarity construction

**Decision:** Use `Article`, `Chunk`, and `Entity` nodes with `HAS_CHUNK`, `MENTIONS`, and
`SEMANTIC_SIMILAR` relationships. Use Phase 1 semantic chunks by default, preserve the
configured scispaCy model's entity labels, and create a 384-dimensional cosine vector index.

**Similarity method:** Use Neo4j GDS kNN over the stored chunk vectors rather than a Python
all-pairs loop. GDS uses approximate top-K neighborhoods and normalizes cosine from
`[-1, 1]` to `[0, 1]`; the implementation converts scores back to raw cosine before
applying the strict `> 0.85` threshold. The default `topK=20` is a graph-density and recall
trade-off and is recorded in graph provenance.

**Reason:** Keep graph construction on the configured Neo4j/GDS stack and make similarity
generation scale better than a quadratic Python loop. Do not invent biomedical class
labels that `en_core_sci_sm` does not provide; document its broad, untyped mention spans.

**Execution note (2026-12-03):** Docker CLI and Compose are installed, but the Docker
Desktop Linux engine pipe was unavailable, so no live Neo4j build or database integration
test could be performed. Unit and mocked-store tests remain the available validation.

**Status:** Implemented; live database ingestion pending Docker/Neo4j availability.
