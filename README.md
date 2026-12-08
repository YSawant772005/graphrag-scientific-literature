<h1 align="center">GraphRAG for Scientific Literature (PubMed + Neo4j)</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Neo4j-Knowledge_Graph-008CC1?style=for-the-badge&logo=neo4j&logoColor=white" alt="Neo4j" />
  <img src="https://img.shields.io/badge/Streamlit-Evidence_Explorer-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Evaluation-Anti--Leakage_Verified-0F766E?style=for-the-badge" alt="Evaluation" />
</p>

## Product &amp; Evaluation Highlights (PM Lens)

- **Problem Solved:** Biomedical researchers need verifiable, passage-grounded answers—while AI teams need controlled evidence before adopting complex Knowledge Graph RAG over simpler vector retrieval.
- **Product &amp; Evaluation Discipline:**
  - **Strict Anti-Leakage:** PubMedQA questions, answers, and decision labels are never embedded in the retrieval graph.
  - **Corpus Hygiene:** Retracted articles (10 flagged records out of 5,000 PMIDs) are excluded before chunking.
  - **Honest Negative Result:** On the 200-question benchmark, generic shared-entity graph expansion reduced retrieval accuracy relative to vector-only search—so **vector-only remains the production default** while graph expansion is isolated for experimentation.
  - **Claim Verification UX:** Streamlit UI surfaces SUPPORTED, CONTRADICTED, and NOT_ESTABLISHED states with clickable evidence provenance.


### My Role & Product Decisions (@YSawant772005)
- **What I Owned:** Product goals, test fairness rules, evaluation design, and Streamlit UI.
- **Fair Testing First:** Kept test questions and answers completely out of the search database, and removed 10 retracted papers so results stayed clean.
- **Choosing Accuracy Over Hype:** When testing on 200 questions showed that graph expansion actually hurt accuracy compared to normal vector search, I reported the result honestly and kept **vector-only search as the default** instead of forcing extra complexity.
---
# GraphRAG for Scientific Literature

A production-minded GraphRAG system for scientific literature. This repository is intentionally separate from any other project, including DevAssist TurboVec.

## Current status

Phase 0, Phase 1, and Phase 2 are complete. The full Phase 1 run (2026-12-03) retrieved and
validated exactly 5,000 unique PMIDs: 1,000 PubMedQA-linked and 4,000 seeded supplemental
records. The complete 316,103-PMID ESearch pool was verified, with zero PubMedQA overlap.
All selected records were fetched; 10 retraction-related records were flagged and excluded
from chunking, and no abstracts were missing.

The run produced 15,567 fixed-size, 16,891 sentence-based, and 33,683 semantic chunks,
each with a 384-dimensional `all-MiniLM-L6-v2` embedding. PubMedQA questions, answers,
decisions, and context labels remain in a separate evaluation artifact and are not used
to create retrieval chunks or embeddings.

Phase 2 has been built and independently validated against a live Neo4j database. The graph
contains 4,990 Article nodes, 33,683 Chunk nodes, 78,184 Entity nodes, and 387,955
relationships (33,683 `HAS_CHUNK`, 344,683 `MENTIONS`, and 9,589 `SEMANTIC_SIMILAR`).
All Chunk embeddings are 384-dimensional, and the cosine vector index is `ONLINE`. The
Neo4j container was healthy during verification. The graph's similarity links are
approximate, and entity extraction currently stores only the generic `ENTITY` type; see
[`docs/phase2_knowledge_graph.md`](docs/phase2_knowledge_graph.md) for measured limitations.

Generated JSONL data, manifests, embeddings, and figures are local and ignored by Git.
Phase 3 retrieval and evidence-grounded answer generation are implemented. The live
retrieval path is covered by an opt-in, read-only Neo4j integration test. Running actual
generation still requires an available provider configured in `.env`; provider credentials
and evaluation answers are never embedded in the graph or sent as retrieval context.

Phase 4 adds a reproducible evaluation framework. The 200-question offline chunking
comparison and the live Neo4j vector-only vs graph-expanded comparison have both been
executed on the local artifacts. Graph expansion reduced the target-Article proxy
materially on this sample, so it is reported as a negative result rather than a tuning
claim. Generation metrics have not been run because Ollama is not installed and no
genuine generated answers exist. Phase 5.1 added a Streamlit application foundation.
Phase 5.2 adds evidence navigation, bounded graph inspection, session-only search history,
and optional strategy comparison. Phase 5.3 adds configurable provider checks,
evidence-grounded generation with strict citation validation, and opt-in provider-backed
query decomposition. Phase 5.4 redesigns the knowledge-graph interface with a layered
layout, hidden-by-default labels, click-to-inspect, bounded search/expansion, and separate
question-focused and general-explorer views. These phases do not change production
retrieval, graph data, or model artifacts.

## Scope and roadmap

1. **Phase 0 â€” Setup and architecture** *(complete)*
   - Isolated Python 3.11 environment via `pyproject.toml`
   - `sci_graphrag` package structure
   - Typed configuration and structured logging
   - Docker Compose for Neo4j + APOC + GDS
   - Unit tests and documentation

2. **Phase 1 â€” Ingestion and chunking** *(complete)*
   - PubMedQA `pqa_labeled` evaluation-only mapping (1,000 PMIDs)
   - NCBI E-utilities retrieval by exact PMID (1,000 + 4,000)
   - Deterministic seeded supplemental selection
   - Fixed-size, sentence-based, and semantic clustering chunking
   - `all-MiniLM-L6-v2` embeddings (384 dimensions)

3. **Phase 2 â€” Knowledge graph** *(complete; live graph independently validated)*
   - Ingest articles, semantic chunks, extracted entities, and approximate similarity edges
   - Create and validate the 384-dimensional cosine vector index

4. **Phase 3 â€” Retrieval and generation** *(implemented)*
   - Vector retrieval with bounded shared-Entity graph expansion and transparent reranking
   - Configurable OpenAI/Ollama/TGI-compatible answer generation
   - Seeded PubMedQA retrieval comparison; generation requires a running configured provider

5. **Phase 4 â€” Evaluation** *(implemented; offline and live Neo4j retrieval executed)*
   - Deterministic 200-question PubMedQA sample with recorded exclusions and leakage guards
   - Recall@5, Recall@10, and MRR for vector-only and graph-expanded retrieval
   - Fixed-token, sentence-boundary, and semantic chunking comparison where artifacts exist
   - Optional ROUGE-L and BERTScore generation evaluation when real answers are supplied

6. **Phase 5.1 â€” Interactive application foundation** *(implemented)*
   - Streamlit question interface over the existing vector-only retrieval default
   - Experimental graph-expanded retrieval, evidence inspection, citation validation,
     and query-scoped knowledge graph visualisation
   - Optional provider-backed generation with explicit unavailable states
7. **Phase 5.2 â€” Interactive evidence exploration** *(implemented)*
   - Verified citations navigate to the corresponding retrieved passage
   - Bounded graph focus and node inspection, plus session-only search history
   - Optional strategy comparison using separate existing retrieval passes; no ranking or
     data changes
8. **Phase 5.3 & Completion â€” Claim verification, GDS centrality experiments, and scientific evaluation** *(implemented)*
   - Explicit OpenAI, Ollama, or TGI provider configuration; no silent provider fallback
   - Bounded retrieved-evidence context, claim-level scientific generation, and
     evidence verification (`SUPPORTED`, `CONTRADICTED`, `NOT_ESTABLISHED`)
   - Experimental Neo4j GDS subgraph centrality (`PageRank` / `Betweenness`) and generic
     entity filtering, isolated from the vector-only production default
   - Optional provider-backed decomposition with bounded/relevant subquestions and
     deduplicated retrieval; multi-category answer-quality evaluation and human-review export
     (`scripts/run_answer_quality_evaluation.py`)
9. **Phase 5.4 â€” Knowledge-graph visualisation redesign** *(implemented)*
   - Deterministic Article → Chunk → Entity layout with blue/green/orange encoding and
     distinct solid/dotted/dash-dot relationships
   - Hidden-by-default labels, hover detail, click-to-inspect, neighborhood emphasis,
     node-kind/relationship filters, zoom/pan/reset, and clear selection
   - Bounded node search and one-hop expansion, plus separate question-focused and
     independent general-explorer products with enforced 180-node/420-edge caps

Each phase requires explicit approval before implementation begins.

## Repository layout

```text
graphrag-scientific-literature/
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/          # downloaded source data, ignored by Git
â”‚   â”œâ”€â”€ processed/    # normalized records, ignored by Git
â”‚   â”œâ”€â”€ chunks/       # chunk outputs, ignored by Git
â”‚   â”œâ”€â”€ embeddings/   # 384-dim chunk embeddings, ignored by Git
â”‚   â”œâ”€â”€ manifests/    # selection and corpus provenance, ignored by Git
â”‚   â””â”€â”€ evaluation/   # evaluation-only PubMedQA artifacts, ignored by Git
â”œâ”€â”€ docs/
â”‚   â”œâ”€â”€ architecture.md
â”‚   â”œâ”€â”€ data_sources.md
â”‚   â”œâ”€â”€ decisions.md
â”‚   â””â”€â”€ phase5_application.md
â”œâ”€â”€ app/              # modular Streamlit application
â”œâ”€â”€ notebooks/        # reserved for analysis notebooks
â”œâ”€â”€ reports/
â”‚   â”œâ”€â”€ figures/
â”‚   â””â”€â”€ tables/
â”œâ”€â”€ scripts/          # Phase 1â€“4 runners and the Phase 5 live-generation smoke check
â”œâ”€â”€ src/sci_graphrag/
â”‚   â”œâ”€â”€ config/
â”‚   â”‚   â”œâ”€â”€ __init__.py
â”‚   â”‚   â””â”€â”€ settings.py
â”‚   â”œâ”€â”€ graph/        # Neo4j schema, entity extraction, and Phase 2 ingestion
â”‚   â”œâ”€â”€ retrieval/    # vector search, shared-Entity expansion, ranking, comparison
â”‚   â”œâ”€â”€ generation/   # evidence-bounded OpenAI/Ollama/TGI-compatible generation
â”‚   â”œâ”€â”€ evaluation/   # Phase 4 dataset, metrics, reports, and charts
â”‚   â”œâ”€â”€ ingestion/
â”‚   â”œâ”€â”€ chunking/
â”‚   â”œâ”€â”€ embeddings/
â”‚   â”œâ”€â”€ visualization/
â”‚   â”œâ”€â”€ __init__.py
â”‚   â”œâ”€â”€ io.py
â”‚   â”œâ”€â”€ logging.py
â”‚   â””â”€â”€ pipeline.py
â”œâ”€â”€ tests/
â”‚   â”œâ”€â”€ integration/
â”‚   â”œâ”€â”€ evaluation/
â”‚   â””â”€â”€ unit/
â”œâ”€â”€ .env.example
â”œâ”€â”€ .gitignore
â”œâ”€â”€ docker-compose.yml
â””â”€â”€ pyproject.toml
```

The Phase 4 evaluation runner compares vector-only and graph-expanded retrieval on a
seeded PubMedQA sample, compares the three chunking strategies with exact vector search,
and optionally scores ROUGE-L and BERTScore when generated answers are supplied. The
interactive Phase 5.3 application reuses the existing pipeline and is documented in
[`docs/phase5_application.md`](docs/phase5_application.md).

## Local setup

Python 3.11 is required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[phase1,dev]"
```

Run Phase 1:

```powershell
$env:NCBI_EMAIL = "you@example.org"
python scripts/run_phase1.py
```

Run Phase 2 after configuring and starting Neo4j, and installing the configured
scispaCy model:

```powershell
python -m pip install -e ".[phase2]"
# Install the compatible en_core_sci_sm artifact; see docs/phase2_knowledge_graph.md.
docker compose up -d neo4j
python scripts/run_phase2.py
```

Run the Phase 3 retrieval comparison after Phase 1, Phase 2, and the query embedding model
are available:

```powershell
python scripts/run_phase3_evaluation.py --sample-size 10 --seed 42 --top-k 5
```

Add `--generate` to compare generated answers using the configured provider. The default
provider is Ollama; OpenAI and TGI-compatible endpoints are also supported. Configure the
provider, model, base URL, and any local API key through `.env`; the runner never changes
providers automatically. Use `--output <path>` to save a JSON copy of the comparison.
See [`docs/phase3_retrieval.md`](docs/phase3_retrieval.md) for the ranking method, provider
configuration, and interpretation limits.

Run the Phase 4 evaluation after installing the metric dependencies:

```powershell
python -m pip install -e ".[phase4]"
python scripts/run_phase4_evaluation.py `
  --sample-size 200 --seed 42 --top-k 10 --mode offline
```

`--mode offline` uses exact in-memory vector search and needs neither Neo4j nor an LLM.
`--mode all` also attempts semantic vector and graph-expanded retrieval against Neo4j and
records unavailability without discarding the offline results. `--mode neo4j` makes Neo4j
mandatory. Add `--generate` to score live answers, or `--predictions <path>` to score
precomputed answers. Generation metrics are only produced when actual answers exist; no
answers are fabricated. See [`docs/phase4_evaluation.md`](docs/phase4_evaluation.md) for
the dataset rules, metric formulas, current results, and limitations.

Run the Streamlit application after the Phase 1 artifacts and Phase 2 Neo4j graph are
available:

```powershell
python -m pip install -e ".[phase1,phase2,phase3,phase5]"
streamlit run app/streamlit_app.py
```

Vector-only retrieval is selected by default. Graph-expanded retrieval is marked
experimental; optional comparison runs both retrieval strategies independently and
generates the answer from only the selected strategy. Search history remains in the
current Streamlit session. Answer generation uses only the configured provider and never
falls back to a mock answer. Optional query decomposition is provider-backed and does not
claim retrieval improvement. To run the reproducible live-generation smoke check after
configuring a provider and Neo4j, use `python scripts/run_live_generation_smoke.py`. See
[`docs/phase5_application.md`](docs/phase5_application.md) for provider setup, startup,
data flow, and troubleshooting.

Run checks:

```powershell
ruff check .
pytest -m "not integration"
```

Live source checks are opt-in:

```powershell
$env:RUN_INTEGRATION_TESTS = "1"
$env:NCBI_EMAIL = "you@example.org"
pytest -m integration
```

## Configuration

Copy `.env.example` to `.env` and fill in real credentials only in your local environment:

```powershell
Copy-Item .env.example .env
```

`.env` is ignored by Git. Never commit credentials, downloaded datasets, generated embeddings, or evaluation artifacts.

Configuration is loaded from environment variables with the `GRAPHRAG_` prefix and `__` as the nested delimiter, for example:

```text
GRAPHRAG_DATASET__TOTAL_CORPUS_SIZE=5000
GRAPHRAG_DATASET__SEED=42
GRAPHRAG_EMBEDDING__DIMENSION=384
```

Unprefixed compatibility aliases are supported for `HF_TOKEN`, `NCBI_API_KEY`,
`NCBI_EMAIL`, `OPENAI_API_KEY` (OpenAI only), `TGI_API_KEY` (TGI only), and
`NEO4J_PASSWORD`. See `.env.example` for provider-specific models, endpoints, and bounded
context/decomposition settings.

## Neo4j, APOC, and GDS

`docker-compose.yml` configures Neo4j with APOC and GDS. Docker is not required for Phase 0;
the Phase 2 graph build and live integration check have since been completed and
independently validated against a healthy Neo4j container.

```powershell
docker compose config
docker compose up -d
```

The default image is `neo4j:2026.10.2`, with APOC `2026.10.2` and GDS `2026.10`. These values are configurable in `.env` and were verified before being recorded; see `docs/decisions.md`.

## Documentation

- `docs/knowledge_bytes.md` — architecture workflow overview and concise engineering knowledge bytes
- `docs/architecture.md` — system architecture and data flow
- `docs/data_sources.md` — approved PubMedQA/NCBI sources, exact query, and selection procedure
- `docs/phase2_knowledge_graph.md` — graph schema, setup, ingestion, entities, vector index, and inspection queries
- `docs/phase3_retrieval.md` — retrieval, graph expansion, ranking, generation, and comparison runner
- `docs/phase4_evaluation.md` — evaluation dataset, metrics, results, reproducibility, and limitations
- `docs/phase5_application.md` — Streamlit architecture, setup, operation, and limitations
- `docs/graph_visualization.md` — Phase 5.4 graph redesign, root-cause analysis, interaction model, bounds, and validation
- `docs/decisions.md` — architecture decision records and version verification notes

## Git discipline

- One phase per commit and one phase approval gate at a time.
- No credentials, datasets, embeddings, or generated reports are committed.
- Phase completion reports include actual commands and results.


