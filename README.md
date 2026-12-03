# GraphRAG for Scientific Literature

Phase 0 of a production-minded GraphRAG system for scientific literature. This repository is intentionally separate from any other project, including DevAssist TurboVec.

## Current status

Phase 0 is complete: project skeleton, configuration, logging, environment template, Docker Compose definition, documentation, and unit tests are present.

No dataset has been downloaded, no Neo4j instance has been started, and no Phase 1–5 functionality is implemented.

## Scope and roadmap

1. **Phase 0 — Setup and architecture** *(current)*
   - Isolated Python 3.11 environment via `pyproject.toml`
   - `sci_graphrag` package structure
   - Typed configuration and structured logging
   - Docker Compose for Neo4j + APOC + GDS
   - Unit tests and documentation

2. **Phase 1 — Ingestion and chunking**
   - Load `alexaapo/scientific_papers` PubMed subset (5,000 abstracts)
   - Filter PubMedQA `pqa_labeled` by PubMed ID
   - Generate `all-MiniLM-L6-v2` embeddings (384 dimensions)
   - Implement fixed-size, sentence-based, and semantic clustering chunking

3. **Phase 2 — Knowledge graph**
   - Ingest papers, abstracts, chunks, entities, and semantic edges into Neo4j
   - Create vector indices and graph traversal queries

4. **Phase 3 — Retrieval and generation**
   - Hybrid vector + graph retrieval
   - Configurable OpenAI/Ollama/TGI-style generation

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
│   └── evaluation/   # evaluation artifacts, ignored by Git
├── docs/
│   ├── architecture.md
│   └── decisions.md
├── frontend/         # reserved for Phase 5 UI
├── notebooks/        # reserved for analysis notebooks
├── reports/
│   ├── figures/
│   └── tables/
├── scripts/          # reserved for runnable phase scripts
├── src/sci_graphrag/
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py
│   ├── __init__.py
│   └── logging.py
├── tests/
│   ├── integration/
│   ├── evaluation/
│   └── unit/
├── .env.example
├── .gitignore
├── docker-compose.yml
└── pyproject.toml
```

Directories reserved for later phases contain a `README.md` or `.gitkeep` to make their purpose explicit; no placeholder source modules were created.

## Local setup

Python 3.11 is required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run Phase 0 checks:

```powershell
ruff check .
pytest -m "not integration"
```

## Configuration

Copy `.env.example` to `.env` and fill in real credentials only in your local environment:

```powershell
Copy-Item .env.example .env
```

`.env` is ignored by Git. Never commit credentials, downloaded datasets, generated embeddings, or evaluation artifacts.

Configuration is loaded from environment variables with the `GRAPHRAG_` prefix and `__` as the nested delimiter, for example:

```text
GRAPHRAG_DATASET__ABSTRACT_SIZE=5000
GRAPHRAG_EMBEDDING__DIMENSION=384
```

Unprefixed compatibility aliases are supported for `HF_TOKEN`, `OPENAI_API_KEY`, and `NEO4J_PASSWORD`.

## Neo4j, APOC, and GDS

`docker-compose.yml` is provided but Docker does not need to be running for Phase 0. Database startup and integration tests are deferred.

```powershell
docker compose config
docker compose up -d
```

The default image is `neo4j:2026.10.2`, with APOC `2026.10.2` and GDS `2026.10`. These values are configurable in `.env` and were verified before being recorded; see `docs/decisions.md`.

## Known Phase 1 blocker

An unauthenticated preflight request to `alexaapo/scientific_papers` returned HTTP 401. The dataset is **not** being replaced. Phase 1 will document authentication requirements and handle failure explicitly.

## Documentation

- `docs/architecture.md` — proposed system architecture and data flow
- `docs/decisions.md` — architecture decision records and version verification notes

## Git discipline

- One phase per commit and one phase approval gate at a time.
- No credentials, datasets, embeddings, or generated reports are committed.
- Phase completion reports include actual commands and results.
