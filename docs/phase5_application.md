# Phase 5.2 — Interactive evidence exploration

The application provides a browser interface for asking scientific questions, inspecting
and navigating retrieved PubMed evidence, optionally generating a grounded answer, and
exploring the persisted knowledge-graph relationships connected to that evidence. Recent
searches can be restored within the current Streamlit session, and users may optionally
compare both existing retrieval strategies.

It is a thin application layer over the existing `sci_graphrag` package. It does not
reimplement the embedding model, vector query, graph expansion, ranking formula, answer
generation, or graph schema. Phase 5 does not rebuild Neo4j, regenerate embeddings, or
modify Phase 1/2 data.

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
- `app/services/graph_service.py` uses `Neo4jConnection.read_session()` and parameterized,
  read-only queries to fetch only the current result's Articles, Chunks, Entities, and
  `HAS_CHUNK`, `MENTIONS`, and `SEMANTIC_SIMILAR` edges.
- `app/visualization/graph_view.py` builds an interactive Plotly graph from that bounded
  subgraph. No full-graph export is sent to the browser.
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

The app loads all settings through the project's existing `Settings` model. Set
configuration in the ignored local `.env` or environment variables; do not put credentials
in source files. Common settings include:

```text
GRAPHRAG_GRAPH__URI=bolt://localhost:7687
GRAPHRAG_GRAPH__USER=neo4j
GRAPHRAG_GRAPH__PASSWORD=<local Neo4j password>
GRAPHRAG_LLM__PROVIDER=ollama
GRAPHRAG_LLM__OLLAMA_MODEL=llama3.1
GRAPHRAG_LLM__OLLAMA_BASE_URL=http://localhost:11434
```

These are already the project's configured defaults for provider, model, and endpoint.
The UI does not switch providers. It displays the Neo4j and provider endpoints without
URL credentials, paths, or query values.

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

When generation returns an answer, the application displays the provider/model and
evidence-sufficiency status. The production generator validates citations against supplied
chunks; the UI also checks each citation's Article ID against the retrieved chunk before
display. Unknown or mismatched citations are reported as invalid, not presented as
sources. The interface never invents titles, PMIDs, citations, passages, or answers.

If Ollama or another configured provider is unavailable, the answer area shows the
failure message while the retrieved evidence remains inspectable. Provider status is a
lightweight reachability/configuration hint; a reachable TCP endpoint does not guarantee
that the requested model is installed. Generation is attempted only when requested and
uses the configured provider.

## Query decomposition

The “Optional query decomposition” section remains an integration placeholder only. It
reports that decomposition is unavailable and does not transform or submit user
questions. A future implementation would require an explicit provider-backed design and
validation; no decomposition algorithm has been implemented.

## Graph exploration

After retrieval, the graph service queries only relationships connected to the returned
chunk IDs. Results are bounded to at most 50 chunks, 60 entities in the UI call, and 100
semantic edges by default. When comparing strategies, the graph view uses the union of
their retrieved chunk IDs (at most 40 with the current top-k cap). The user may filter
visible relationship types, focus a chunk and its directly connected nodes, inspect an
individual node, and inspect the node/edge table. Nodes and edges are constructed only
from records returned by Neo4j; absent or empty subgraphs are called out instead of
fabricated.

The Neo4j connection's `read_session()` is used for these queries. The application does
not write to, rebuild, or change the graph.

## Unavailable services and troubleshooting

- **Neo4j unreachable:** start the existing Neo4j service and verify the configured Bolt
  endpoint and credentials. Retrieval requires Neo4j; a search failure is shown without
  stale results being retained.
- **Ollama unreachable:** start Ollama and verify the configured model with
  `ollama list`. Evidence retrieval remains available when answer generation fails.
- **Missing Python dependencies:** install the `phase5` optional dependency group in the
  active Python 3.11 environment.
- **Missing artifacts or graph content:** complete the approved Phase 1/2 setup separately.
  The application will not generate replacement data or rebuild the graph.

Service status probes are hints. Search and generation operations provide the definitive
connection/response result. Errors are logged without printing configured credentials.

## Tests and limitations

The app unit tests use injected fake retrievers, generators, and Neo4j sessions; they do
not require a live model or database:

```powershell
pytest -q tests/app
ruff check app tests/app
ruff format --check app tests/app
```

Live Neo4j retrieval remains covered by the existing opt-in integration test. Live
generation was not validated as part of this phase because Ollama availability is
environment-dependent.

The indexed corpus is limited to the project's selected 5,000 PubMed abstracts. Retrieval
quality is not a clinical judgment, and absence of evidence in this corpus does not mean
absence of evidence in the literature. Graph-expanded ranking is experimental. Query
decomposition is not implemented. Generation depends on a working configured provider
and cannot guarantee scientific correctness; verify every answer against its cited
passage.
