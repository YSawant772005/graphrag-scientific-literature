# Phase 5.4 — Evidence-grounded scientific application

The application provides a browser interface for asking scientific questions, inspecting
and navigating retrieved PubMed evidence, optionally generating a grounded answer, and
exploring the persisted knowledge-graph relationships connected to that evidence. Recent
searches can be restored within the current Streamlit session, and users may optionally
compare both existing retrieval strategies.

It is a thin application layer over the existing `sci_graphrag` package. It does not
reimplement the embedding model, vector query, graph expansion, ranking formula, answer
generation, or graph schema. Phase 5 does not rebuild Neo4j, regenerate embeddings, or
modify Phase 1/2 data.

Phase 5.3 adds configurable provider checks, bounded evidence-context construction,
structured answer generation with strict citation checks, and optional provider-backed
query decomposition. Subsequent handover completion updates add claim-level generation and
evidence verification (`SUPPORTED`, `CONTRADICTED`, `NOT_ESTABLISHED`), experimental Neo4j
GDS subgraph centrality (`gds.pageRank.stream` / `gds.betweenness.stream`) with generic
entity filtering, and scientific answer-quality evaluation. Phase 5.4 redesigns the
knowledge-graph interface for clarity and exploration: a deterministic Article → Chunk →
Entity layout, hidden-by-default labels, click-to-inspect, bounded search and one-hop
expansion, and separate question-focused and general-explorer products. No production
vector-only retrieval default or Phase 1/2 data was changed.

## Architecture

```text
Streamlit UI (app/components)
        |
        v
Application services (app/services)
   | retrieval         | answer generation       | graph view data
   v                   v                          v
GraphRAGRetriever   AnswerGenerator         Neo4jConnection.read_session
   |                   |                          |
   +-------------------+--------------------------+
                       |
              existing SciGraphRAG config
```

- `app/streamlit_app.py` loads the existing `Settings`, manages the Streamlit session,
  caches the long-lived retriever/Neo4j connection, and coordinates a search.
- `app/services/retrieval_service.py` validates input and invokes the production
  `GraphRAGRetriever`. It preserves provenance and deduplicates results for display.
- `app/services/generation_service.py` calls the production `AnswerGenerator` and reports
  provider failures without creating a fallback answer.
- `app/services/query_decomposition.py` asks the selected provider whether a complex
  question needs decomposition, validates the returned subquestions, and leaves the
  original-query workflow intact when decomposition is unavailable.
- `app/services/graph_service.py` uses `Neo4jConnection.read_session()` and parameterized,
  read-only queries to fetch only bounded Articles, Chunks, Entities, and `HAS_CHUNK`,
  `MENTIONS`, and `SEMANTIC_SIMILAR` edges. It also provides bounded node search and
  one-hop neighborhood expansion for the general explorer.
- `app/visualization/graph_view.py` builds a deterministic layered Article → Chunk →
  Entity Plotly figure with distinct relationship styles and a hidden-by-default label
  policy. No full-graph export is sent to the browser.
- `app/components/graph_workspace.py` provides the shared filters, chart, click selection,
  inspection panel, expansion, zoom/reset controls, and bounded data tables. The
  question-focused and explorer products reuse it with namespaced session state.
- `app/components/graph_panel.py` switches between the question-focused subgraph and the
  independent general explorer; `app/components/graph_explorer.py` implements bounded
  search and neighborhood loading. See `docs/graph_visualization.md` for the design and
  root-cause analysis.
- `app/utils/` contains UI configuration validation, citation resolution, safe display
  formatting, and session-state helpers.

## Installation and startup

Use the repository's Python 3.11 environment. Install the retrieval, graph, generation,
and Streamlit dependencies:

```powershell
python -m pip install -e ".[phase1,phase2,phase3,phase5]"
streamlit run app/streamlit_app.py
```

The application expects the existing Phase 1 semantic chunks/embeddings and a populated
Phase 2 Neo4j graph. It does not create missing artifacts or initialize the graph.

The app loads all settings through the project's existing `Settings` model. Copy
`.env.example` to the ignored local `.env`; do not put credentials in source files or
share them in logs. The default provider is Ollama. Provider selection is explicit; a
failed provider is never replaced with another provider.

```text
GRAPHRAG_GRAPH__URI=bolt://localhost:7687
GRAPHRAG_GRAPH__USER=neo4j
GRAPHRAG_GRAPH__PASSWORD=<local Neo4j password>
GRAPHRAG_LLM__PROVIDER=ollama
GRAPHRAG_LLM__OLLAMA_MODEL=llama3.1
GRAPHRAG_LLM__OLLAMA_BASE_URL=http://localhost:11434
GRAPHRAG_LLM__CONTEXT_WINDOW_TOKENS=8192
GRAPHRAG_LLM__MAX_TOKENS=1024
GRAPHRAG_LLM__TIMEOUT_SECONDS=60
GRAPHRAG_LLM__MAX_SUBQUESTIONS=4
```

Supported provider setup:

- **Ollama (local):** install and start Ollama separately, then use
  `GRAPHRAG_LLM__PROVIDER=ollama`, `GRAPHRAG_LLM__OLLAMA_BASE_URL`, and
  `GRAPHRAG_LLM__OLLAMA_MODEL`. Check installed models with `ollama list`; the application
  never downloads a model. Its status check calls `/api/tags` and verifies the configured
  model.
- **OpenAI:** set `GRAPHRAG_LLM__PROVIDER=openai`, `OPENAI_API_KEY`, and optionally
  `GRAPHRAG_LLM__OPENAI_MODEL` and `GRAPHRAG_LLM__OPENAI_BASE_URL`. The status check uses
  the non-generation `/models` endpoint; it does not submit a billable inference request.
  Generation is not attempted without an explicit key.
- **TGI:** set `GRAPHRAG_LLM__PROVIDER=tgi`, `GRAPHRAG_LLM__TGI_BASE_URL`,
  `GRAPHRAG_LLM__TGI_MODEL`, and `TGI_API_KEY` when the endpoint requires a key. The
  `/health` endpoint checks service reachability; model compatibility is confirmed by the
  generation response.

`GRAPHRAG_LLM__API_KEY` is also supported as an explicit generic secret override. The
standard `OPENAI_API_KEY` alias is loaded only for OpenAI, and `TGI_API_KEY` only for TGI.
Keys are stored as `SecretStr`, used only in authorization headers, and excluded from
status messages and logs. Status checks contact the configured provider's non-generation
health/model-list endpoint. The app displays only a sanitized endpoint. Timeouts, HTTP
errors, connection failures, invalid responses, and unknown models are reported without
switching providers or exposing provider response bodies.

## Retrieval and evidence

Vector-only retrieval is the default and uses the existing question encoder, Neo4j vector
index, and ranking implementation. The user can set top-k from 1 to 20. The optional
graph-expanded strategy is explicitly marked experimental: Phase 4.2 found lower ranking
quality than vector-only on its evaluation sample. It invokes the existing graph
expansion behavior and does not alter ranking weights.

The optional comparison checkbox runs vector-only and graph-expanded retrieval in two
independent passes, then shows the evidence in separate tabs. This adds retrieval work
and does not combine the result lists or imply graph expansion is better. The sidebar
selection determines which outcome is used for answer generation and the graph view.

Each retrieved chunk is shown with its actual Article ID, Chunk ID, evidence passage,
source method, rank, cosine and rerank scores, and any graph provenance. Articles group
their retrieved chunks and show the persisted article title when it is available to keep
the result list inspectable. Duplicate chunk IDs are removed for display. Empty retrieval
is reported explicitly. Verified citations provide a control to focus the exact matching
passage; citations that do not match retrieved evidence have no navigation action.

The recent-search panel stores at most ten successful searches in the Streamlit session.
Restoring an entry reuses the saved retrieval, generation, and graph results rather than
rerunning external services. This history is not written to a database, file, or browser
storage and is cleared when the session ends.

When requested, the production generator receives retrieved passages with their exact
Chunk ID, Article ID/PMID, available persisted title, and retrieval metadata. Duplicate
Chunk IDs are removed and passage text is bounded by the configured context window while
reserving output tokens. Context size uses a conservative UTF-8-byte estimate rather than
the provider's tokenizer, so it is an approximation. PubMedQA reference answers and
context labels are never supplied to generation.

The structured prompt requires evidence-only claims, uncertainty and conflict reporting,
no invented statistics/mechanisms/conclusions, and caution against interpreting
correlation as causation. The response may return claim-level JSON (`claims`,
`sufficient_evidence`, `uncertainty_note`) or legacy 3-field JSON (`answer`,
`sufficient_evidence`, `citation_chunk_ids`). Citation IDs must exactly match included
evidence; answer-text PMID, Chunk ID, and numbered references are checked against those
citations. Resolved references retain their Article ID, title, source passage, and Chunk
ID, and the UI checks the relationship against the displayed retrieved chunk again.

When `verify_evidence=True` (enabled by default in `GenerationService`), each atomic
claim is verified against its cited and retrieved passages (`SUPPORTED`, `CONTRADICTED`,
or `NOT_ESTABLISHED`) for polarity/directional conflicts, quantitative grounding,
causality overreach, and topic overlap. Contradicted and unestablished claims are
excluded from the synthesized verified answer and surfaced in dedicated UI badges with
buttons to inspect both supporting and contradicting passages. Invalid/malformed references
fail the response rather than being presented as valid citations. Insufficient evidence is
surfaced explicitly; an invalid, unavailable, or timed-out generation has no fallback
answer and the user can retry while preserving the retrieved evidence. An uncited response
is accepted only when it is a concise statement that the evidence is insufficient; uncited
factual claims are rejected.

The application displays provider/model and evidence-sufficiency status. Unknown or
mismatched citations are reported as invalid, not presented as sources. The interface
never invents titles, PMIDs, citations, passages, or answers.

If Ollama or another configured provider is unavailable, the answer area shows the
failure message while the retrieved evidence remains inspectable. Provider status is a
lightweight reachability/configuration hint; a reachable TCP endpoint does not guarantee
that the requested model is installed. Generation is attempted only when requested and
uses the configured provider.

## Query decomposition

Decomposition is opt-in in the search form and requires a successful call to the configured
provider. The provider receives the original question and must either decline decomposition
or return a bounded set of distinct, relevant subquestions. The app validates response
shape, count, duplicates, length, and meaningful term overlap before retrieval. It
retrieves the original question as well as validated subquestions, merges results in their
existing retrieval order, and removes repeated Chunk IDs without applying a new ranking.
The original question remains attached to the result and answer prompt. At most eight
subquestions can be configured (default four).

If the provider is unavailable or its decomposition response is invalid, the app clearly
reports that condition and searches the original question normally. Decomposition adds
provider and retrieval calls, can change which evidence is returned, and has not been
shown to improve retrieval quality.

## Graph exploration

The knowledge-graph tab has two clearly separated products.

**Question subgraph** loads only relationships connected to the Chunk IDs returned by the
current retrieval (or the union of both strategies when comparison is enabled). It is
bounded to 50 chunks, 60 entities in the UI call, and 100 semantic edges. Retrieved chunks
are outlined in amber, and a metrics bar reports nodes, edges, Articles, Chunks, and
Entities. The view states that a displayed path does not prove a scientific claim.

**Explore graph** is independent of any question and available from onboarding or the graph
tab. It searches Article titles, Chunk-ID prefixes, or Entity names and initially loads
only the selected node's persisted immediate neighborhood. Expansion is always one hop at
a time, capped at 40 neighbors.

Both products share the bounded interactive workspace:

- deterministic Article → Chunk → Entity layout instead of a spring layout;
- blue Articles, green Chunks, orange Entities; solid `HAS_CHUNK`, dotted `MENTIONS`, and
  dash-dot `SEMANTIC_SIMILAR` edges;
- labels hidden by default (hover shows detail; the selected node keeps a shortened label;
  full titles and passage text appear in the inspection panel);
- node-kind and relationship filters;
- click-to-inspect with neighborhood emphasis;
- on-demand expansion, zoom in/out, reset/fit, pan, scroll zoom, and clear selection;
- bounded node and relationship data tables.

The combined view is capped at 180 nodes and 420 edges, and truncation is reported rather
than hidden. Nodes with no surviving relationship under the active filters are retained
and explained; the application does not fabricate edges to connect them. The full
78,184-Entity graph is never loaded or sent to the browser. See
`docs/graph_visualization.md` for the root-cause analysis and full design.

The Neo4j connection's `read_session()` is used for these queries. The application does
not write to, rebuild, or change the graph.

## Unavailable services and troubleshooting

- **Neo4j unreachable:** start the existing Neo4j service and verify the configured Bolt
  endpoint and credentials. Retrieval requires Neo4j; a search failure is shown without
  stale results being retained.
- **Ollama unreachable:** start Ollama and verify the configured model with
  `ollama list`. The app does not download models. Evidence retrieval remains available
  when answer generation or decomposition fails.
- **OpenAI unavailable:** verify `OPENAI_API_KEY`, the configured model's account access,
  and the base URL. The availability check lists models; only an explicit generation or
  decomposition request submits an inference request.
- **TGI unavailable:** verify the base URL, health endpoint, optional `TGI_API_KEY`, and
  model name. The health endpoint does not confirm model compatibility.
- **Missing Python dependencies:** install the `phase5` optional dependency group in the
  active Python 3.11 environment.
- **Missing artifacts or graph content:** complete the approved Phase 1/2 setup separately.
  The application will not generate replacement data or rebuild the graph.

Service status probes are hints. Search and generation operations provide the definitive
connection/response result. Errors are logged without printing configured credentials.

## Tests and limitations

The unit and mocked-provider tests use injected fake retrievers, responses, generators,
and Neo4j sessions; they do not require a live model or database:

```powershell
pytest -q tests/unit tests/app
ruff check .
ruff format --check app tests
```

Live Neo4j retrieval remains covered by the existing opt-in integration test. A live
generation smoke check should only be run after configuring a provider and confirming its
availability. It uses retrieval evidence from the configured corpus, never PubMedQA
reference answers:

```powershell
python scripts/run_live_generation_smoke.py
```

The smoke check reports attempts, successes/failures, latency, retrieved-chunk citation
validity (verified references divided by returned citations), operational evidence
coverage (unique cited chunks divided by retrieved chunks), and claim-level verification
counts (`supported_claim_count`, `contradicted_claim_count`,
`not_established_claim_count`). For multi-category scientific answer-quality evaluation and
human annotation export, run `python scripts/run_answer_quality_evaluation.py`. Automated
checks improve traceability and catch polarity/numeric/causality mismatches, but cannot
replace human review or guarantee scientific correctness; always review answers and cited
passages.

### Verification record (2026-12-08, Phase 5.4)

- `pytest -q tests` — 295 passed, 3 skipped (opt-in live integration suites only).
- `ruff check app tests/app` — clean; all changed app/test files are Ruff-formatted. The
  repo-wide formatter still reports pre-existing differences in unrelated `tests/unit`
  files.
- Streamlit health endpoint returned HTTP 200; `AppTest` smoke covered onboarding, the
  question/explorer mode switch, node selection, expansion, and live explorer search.
- Live read-only Neo4j counts: 4,990 Articles, 33,683 Chunks, 78,184 Entities, 33,683
  `HAS_CHUNK`, 344,683 `MENTIONS`, 9,589 `SEMANTIC_SIMILAR`. Search and expansion returned
  persisted records only.
- Phase 1/2 artifact SHA-256 values were unchanged (`32d3dedd…`, `87acf4eb…`, `ee23452a…`,
  `60a80eb3…`, `14f780a9…`, `ab928e11…`).

### Verification record (2026-12-04)

- `python -m pip check` reports `No broken requirements found.`
- Streamlit health returned `ok` (HTTP 200) and its homepage returned HTTP 200.
- Live read-only Neo4j verification confirmed 4,990 Articles, 33,683 Chunks, and 78,184
  Entities, `GraphService` returned 7 nodes and 6 edges for chunk `1571683:semantic:0000`,
  `GdsSubgraphRanker` executed live `gds.pageRank.stream` and `gds.betweenness.stream`
  over a temporary Cypher projection, and `tests/integration/test_phase3_retrieval.py`
  passed live (`RUN_NEO4J_INTEGRATION_TESTS=1`).
- Earlier local Ollama diagnostic run (`qwen2.5:0.5b`, prior to claim-level filtering)
  attempted 3 questions from `phase4_eval_dataset.jsonl` (without reference answers): 1/3
  passed structural citation validation (mean latency 46.8s) and manual review found that
  the accepted answer overstated/contradicted its cited abstract. That finding motivated
  the new claim-level verification stage (`src/sci_graphrag/generation/verification.py`).
- During the latest validation pass, `ollama serve` could not initialize in the headless
  shell (`ollama_ready=false`) and no paid OpenAI/TGI key was configured (`has_api_key=False`),
  so live end-to-end generation with `llama3.1` or an external API remains unexecuted in
  this environment. Local `llama3.1` is also constrained by ~2.1 GB free physical RAM.

The indexed corpus is limited to the project's selected 5,000 PubMed abstracts. Retrieval
quality is not a clinical judgment, and absence of evidence in this corpus does not mean
absence of evidence in the literature. Graph-expanded ranking is experimental. Query
decomposition is provider-dependent and has no demonstrated retrieval-quality benefit.
Generation depends on a working configured provider and cannot guarantee scientific
correctness; verify every answer against its cited passage.
