# Architecture decision records

All decisions below were made during Phase 0. Later phases may supersede a decision only with a new record and explicit approval.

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

**Decision:** Keep `alexaapo/scientific_papers` as the specified abstract source.

**Reason:** An unauthenticated preflight request returned HTTP 401. The issue must be documented and addressed in Phase 1 with `HF_TOKEN` or an explicit user-approved alternative; the dataset must not be silently changed.

**Status:** Accepted; blocker documented.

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
