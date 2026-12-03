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
Phases 4 and 5 are not implemented.

## Scope and roadmap

1. **Phase 0 — Setup and architecture** *(complete)*
   - Isolated Python 3.11 environment via `pyproject.toml`
   - `sci_graphrag` package structure
   - Typed configuration and structured logging
   - Docker Compose for Neo4j + APOC + GDS
   - Unit tests and documentation

2. **Phase 1 — Ingestion and chunking** *(complete)*
   - PubMedQA `pqa_labeled` evaluation-only mapping (1,000 PMIDs)
   - NCBI E-utilities retrieval by exact PMID (1,000 + 4,000)
   - Deterministic seeded supplemental selection
   - Fixed-size, sentence-based, and semantic clustering chunking
   - `all-MiniLM-L6-v2` embeddings (384 dimensions)

3. **Phase 2 — Knowledge graph** *(complete; live graph independently validated)*
   - Ingest articles, semantic chunks, extracted entities, and approximate similarity edges
   - Create and validate the 384-dimensional cosine vector index

4. **Phase 3 — Retrieval and generation** *(implemented)*
   - Vector retrieval with bounded shared-Entity graph expansion and transparent reranking
   - Configurable OpenAI/Ollama/TGI-compatible answer generation
   - Seeded PubMedQA retrieval comparison; generation requires a running configured provider

5. **Phase 4 — Evaluation**
   - Recall@5, Recall@10, MRR, ROUGE-L, BERTScore

6. **Phase 5 — Optimization and demo**
   - Prompt/graph tuning and a Streamlit demo

Each phase requires explicit approval before implementation begins.

## Repository layout

```text
graphrag-scientific-literature/
├── data/
│   ├── raw/          # downloaded source data, ignored by Git
│   ├── processed/    # normalized records, ignored by Git
│   ├── chunks/       # chunk outputs, ignored by Git
│   ├── embeddings/   # 384-dim chunk embeddings, ignored by Git
│   ├── manifests/    # selection and corpus provenance, ignored by Git
│   └── evaluation/   # evaluation-only PubMedQA artifacts, ignored by Git
├── docs/
│   ├── architecture.md
│   ├── data_sources.md
│   └── decisions.md
├── frontend/         # reserved for Phase 5 UI
├── notebooks/        # reserved for analysis notebooks
├── reports/
│   ├── figures/
│   └── tables/
├── scripts/          # Phase 1, Phase 2, and Phase 3 runners
├── src/sci_graphrag/
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py
│   ├── graph/        # Neo4j schema, entity extraction, and Phase 2 ingestion
│   ├── retrieval/    # vector search, shared-Entity expansion, ranking, comparison
│   ├── generation/   # evidence-bounded OpenAI/Ollama/TGI-compatible generation
│   ├── ingestion/
│   ├── chunking/
│   ├── embeddings/
│   ├── visualization/
│   ├── __init__.py
│   ├── io.py
│   ├── logging.py
│   └── pipeline.py
├── tests/
│   ├── integration/
│   ├── evaluation/
│   └── unit/
├── .env.example
├── .gitignore
├── docker-compose.yml
└── pyproject.toml
```

The evaluation runner compares vector-only and graph-expanded retrieval on a seeded
PubMedQA sample. Phase 4 metric evaluation and the Phase 5 UI remain out of scope.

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

Unprefixed compatibility aliases are supported for `HF_TOKEN`, `NCBI_API_KEY`, `NCBI_EMAIL`, `OPENAI_API_KEY`, and `NEO4J_PASSWORD`.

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

- `docs/architecture.md` — system architecture and data flow
- `docs/data_sources.md` — approved PubMedQA/NCBI sources, exact query, and selection procedure
- `docs/phase2_knowledge_graph.md` — graph schema, setup, ingestion, entities, vector index, and inspection queries
- `docs/phase3_retrieval.md` — retrieval, graph expansion, ranking, generation, and comparison runner
- `docs/decisions.md` — architecture decision records and version verification notes

## Git discipline

- One phase per commit and one phase approval gate at a time.
- No credentials, datasets, embeddings, or generated reports are committed.
- Phase completion reports include actual commands and results.
