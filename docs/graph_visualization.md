# Knowledge-graph visualisation (Phase 5.4)

This document records the Phase 5.4 redesign of the Streamlit knowledge-graph view. It
covers the diagnosed problems in the Phase 5.1–5.3 view, the new rendering and interaction
model, the question-focused and exploration products, the enforced bounds, and the
validation evidence. It is an application-layer change only: the Neo4j schema, Phase 1/2
artifacts, retrieval ranking, generation, and stored data are unchanged.

## Scope and data contract

The view is read-only and query-scoped. Every node and edge comes from a persisted Neo4j
record; the application never invents relationships and never downloads the full graph.

| Element | Persisted source |
| --- | --- |
| Article node | `Article(article_id, title, pub_date)` |
| Chunk node | `Chunk(chunk_id, text, article_id)` |
| Entity node | `Entity(name, type)` |
| `HAS_CHUNK` | `(Article)-[:HAS_CHUNK]->(Chunk)` |
| `MENTIONS` | `(Chunk)-[:MENTIONS]->(Entity)` |
| `SEMANTIC_SIMILAR` | `(Chunk)-[:SEMANTIC_SIMILAR {cosine_similarity}]->(Chunk)` |

All queries use `Neo4jConnection.read_session()`, parameterized Cypher, and `LIMIT`
clauses. No query creates, merges, deletes, or updates data.

## Root-cause analysis of the previous view

The Phase 5.1–5.3 view was functional but difficult to read and explore:

1. **Layout instability and central crowding.** `nx.spring_layout(seed=42,
   k=1.2/sqrt(n), iterations=80)` was recomputed on every rerun. Dense, generic Entities
   such as “objective” or “quality” became central hubs, while the Article → Chunk →
   Entity hierarchy was not visible.
2. **Label overload.** Every node used Plotly `markers+text`. Article titles were rendered
   at up to roughly 70 characters and Chunk labels exposed internal identifiers such as
   `1571683:semantic:0000`, producing overlapping text and prominent implementation
   details.
3. **No interaction model.** There was no click-to-inspect, neighborhood emphasis,
   on-demand expansion, node search, or clear selection. Users could only filter
   relationships and choose a chunk focus.
4. **No combined hard cap.** Individual queries were bounded, but repeated runs and
   unaffected UI state could still produce a crowded figure, and the bounded truncation
   was not surfaced.
5. **Unexplained isolated nodes.** Missing parent Articles or fully filtered relationships
   could leave disconnected nodes. They were legitimate but not explained, which made them
   look like rendering defects.
6. **No separation between evidence and browsing.** The only graph was tied to a completed
   retrieval, so users could not inspect a known Article, Chunk prefix, or Entity without
   first running a question.

## New rendering design

### Deterministic layered layout

Nodes are placed in three columns: **Article → Chunk → Entity**. Within each column, five
alternating barycentric sweeps reorder nodes using their cross-layer neighbors. The
result is deterministic for the same bounded subgraph and keeps connected groups close
without collapsing them into a dense spring-layout centre.

### Visual encoding

| Element | Encoding |
| --- | --- |
| Article | Blue (`#3B82F6`), largest node |
| Chunk | Green (`#22C55E`), medium node |
| Entity | Orange (`#F59E0B`), smallest node |
| `HAS_CHUNK` | Solid gray line |
| `MENTIONS` | Dotted blue line |
| `SEMANTIC_SIMILAR` | Dash-dot violet line |

Node size grows with bounded degree. Retrieved Chunks in the question view receive an
amber outline; the selected node receives a bright outline and a larger marker. When a
node is selected, its one-hop neighborhood remains fully opaque and the rest of the
subgraph fades.

### Label policy

- Labels are hidden by default to prevent overlap.
- Hovering a node shows its type, label, and detail (including PMID, date, Chunk text
  preview, or Entity type as applicable).
- The selected node and the selectbox-focused node keep a shortened label.
- Chunk labels prefer a text snippet over the internal Chunk ID. Full identifiers and
  passage text remain in the inspection panel.
- A **Show labels** toggle is available for users who want a labeled overview.

### Interaction features

- Click a node to select and inspect it.
- Search Articles by title, Chunks by ID prefix, or Entities by name in the explorer.
- Filter by node kind and relationship type.
- Expand one node's persisted immediate neighborhood on demand.
- Zoom in/out, reset/fit the view, scroll to zoom, and drag to pan.
- Clear the current selection without clearing the graph.
- Inspect node identifiers, full Article title, PMID, Chunk text, Entity name/type, and
  incident relationships in the inspection panel.
- Open bounded node and relationship tables for the visible subgraph.

### Isolated nodes

Nodes whose kind passes the current filter remain visible even when no relationship
survives the relationship filter. The UI states how many visible nodes are isolated and
explains that widening the filters reveals their links. They are never silently dropped
and never connected with fabricated edges.

## Bounds and performance

| Bound | Value |
| --- | --- |
| Chunks per question subgraph | 50 |
| Entities per question subgraph | 60 in the UI call (service hard cap 80) |
| Semantic edges per question subgraph | 100 |
| Search results | 25 |
| Neighbors per expansion | 40 |
| Combined nodes per rendered view | 180 |
| Combined edges per rendered view | 420 |

`fetch_subgraph` raises on more than 50 Chunk IDs. `search_nodes` requires a non-empty
query of at most 160 characters. `expand_node` loads only one selected node's persisted
one-hop neighborhood and never traverses recursively. `merge_subgraphs` deduplicates
nodes and edges and enforces the combined 180/420 caps. Truncation is reported in the UI
rather than hidden.

The 78,184-Entity, 33,683-Chunk graph is never loaded wholesale: the browser receives only
the bounded figure data for the current view.

## Two graph products

### Question-focused subgraph

Built from the Chunk IDs returned by the current retrieval (or the union of both strategies
when comparison is enabled). It is capped at 50 chunks. Retrieved Chunks are emphasized in
amber, and the metrics bar reports nodes, edges, Articles, Chunks, and Entities. The view
states explicitly that a displayed path is persisted graph structure connected to the
retrieved evidence, not proof of a scientific claim.

### General explorer

Independent of any question, available from the graph tab and from onboarding. It searches
a small result set and initially renders **only the selected node's immediate persisted
neighborhood**. Expanding another node merges the new bounded neighborhood into the same
view. Explorer state is namespaced separately from the question view, so changing modes or
running a new question does not destroy the explorer graph.

## Code map

| File | Responsibility |
| --- | --- |
| `app/services/graph_service.py` | Metadata-rich nodes/edges, bounded query-scoped loading, search, one-hop expansion, merge/filter/limit helpers, isolation detection |
| `app/visualization/graph_view.py` | Layered layout, Plotly traces, visual encoding, label and hover policy, zoom ranges, selection-event parsing |
| `app/components/graph_workspace.py` | Shared filters, chart, selection, inspection, expansion, zoom/reset controls, bounded data tables |
| `app/components/graph_panel.py` | Question-subgraph/explorer mode switch and question metrics |
| `app/components/graph_explorer.py` | Search, match selection, neighborhood loading, explorer reset |
| `app/utils/state.py` | Namespaced graph state, bounded remembered node metadata, expansion merge/reset helpers |

## Validation record (2026-12-08)

- `pytest -q tests` — **295 passed, 3 skipped** (the skips are opt-in live integration
  suites).
- `ruff check app tests/app` — all checks passed.
- All changed app/test files are Ruff-formatted. The repository-wide
  `ruff format --check .` still lists pre-existing formatting differences in unrelated
  `tests/unit` files that this phase did not modify.
- Streamlit health endpoint — HTTP 200.
- Streamlit `AppTest` smoke — onboarding, question subgraph/explorer mode switch, node
  selection, expansion, and live explorer search/neighborhood loading rendered without
  exceptions.
- Live read-only Neo4j check — 4,990 Articles, 33,683 Chunks, 78,184 Entities, 33,683
  `HAS_CHUNK`, 344,683 `MENTIONS`, and 9,589 `SEMANTIC_SIMILAR` relationships. Search and
  one-hop expansion returned persisted records only.
- Phase 1/2 artifact SHA-256 values were unchanged:
  - `articles_chunkable.jsonl` — `32d3dedd…`
  - `chunks_semantic.jsonl` — `87acf4eb…`
  - `embeddings_semantic.jsonl` — `ee23452a…`
  - `graph_manifest.json` — `60a80eb3…`
  - `retrieval_metadata.json` — `14f780a9…`
  - `pubmedqa_eval.jsonl` — `ab928e11…`

## Limitations

- The view shows persisted corpus relationships, not causal or clinical evidence. An edge
  or path does not prove a scientific claim.
- Entity extraction and semantic similarity are approximate and inherited from Phase 2.
- Only one-hop expansion is provided; deeper exploration requires repeated explicit
  expansions and remains bounded.
- Generic high-degree Entities can still dominate a neighborhood; the kind/relationship
  filters and label toggle mitigate but do not remove this property.
- The indexed corpus is the project's selected PubMed abstracts; absence of an edge does
  not mean absence of evidence in the literature.
