# Architecture

This document describes the proposed architecture for the GraphRAG scientific-literature system. Phase 0 implements only the foundation: configuration, logging, environment templates, Docker Compose, documentation, and tests.

## System goal

Answer research questions using a graph-augmented retrieval pipeline built from PubMed abstracts and PubMedQA question/answer pairs. The system should be reproducible, configurable, and auditable at every phase.

## High-level flow

```mermaid
flowchart LR
    A[alexaapo/scientific_papers\nPubMed abstracts] --> B[Phase 1: ingestion + normalization]
    C[qiaojin/PubMedQA\npqa_labeled] --> D[Phase 1: QA filtering by PubMed ID]
    B --> E[3 chunking strategies]
    E --> F[all-MiniLM-L6-v2 embeddings\n384 dimensions]
    F --> G[Phase 2: Neo4j KG\nAPOC + GDS]
    G --> H[Phase 3: vector + graph retrieval]
    D --> I[Phase 4: evaluation]
    H --> I
    H --> J[Phase 3: LLM generation]
    J --> K[Phase 5: Streamlit demo]
```

## Phase boundaries

| Phase | Inputs | Outputs | External dependency |
| --- | --- | --- | --- |
| 0 | Empty repository | Project skeleton and checks | Python 3.11 only |
| 1 | HF datasets | Normalized records, chunks, embeddings | HF access / token |
| 2 | Phase 1 artifacts | Neo4j graph and vector indices | Docker + Neo4j |
| 3 | Graph + retriever | Retrieved contexts and answers | OpenAI or Ollama |
| 4 | Answers + PubMedQA references | Recall@5/10, MRR, ROUGE-L, BERTScore | Local metric models |
| 5 | Evaluation results | Tuned prompts and demo UI | Streamlit browser |

## Package design

The import package is `sci_graphrag`, avoiding a name collision with Microsoft's `graphrag` package.

```text
src/sci_graphrag/
├── config/
│   ├── __init__.py       # public configuration API
│   └── settings.py       # typed settings and validation
├── __init__.py
└── logging.py            # idempotent package logger setup
```

Later phases will add modules under the same package, for example `ingestion/`, `chunking/`, `embeddings/`, `graph/`, `retrieval/`, `generation/`, `evaluation/`, and `ui/`. These modules are intentionally not created in Phase 0.

## Configuration model

`Settings` is a `pydantic-settings` model with nested groups:

- `paths` — project root and generated artifact directories
- `dataset` — dataset IDs, subset names, sizes, seed, optional HF token
- `embedding` — model name, 384 dimensions, batch size, device
- `chunking` — parameters for all three strategies and clustering choice
- `graph` — Neo4j URI/auth, image/plugin versions, vector-index settings, traversal limits
- `llm` — provider selection and provider-specific model/base URL/key
- `evaluation` — metric configuration
- `app` — environment, log level, and log format

Environment variables use `GRAPHRAG_<GROUP>__<FIELD>`. Secrets use `pydantic.SecretStr` and must never appear in logs or commits.

## Proposed graph schema

| Node/relationship | Key properties | Purpose |
| --- | --- | --- |
| `(:Paper)` | `pubmed_id`, `title`, `abstract`, `source` | Canonical paper record |
| `(:Chunk)` | `chunk_id`, `text`, `strategy`, `token_count` | Retrievable abstract segment |
| `(:Entity)` | `name`, `label`, `source` | SciSpacy-recognized scientific entity |
| `(:Question)` | `question_id`, `question` | PubMedQA evaluation question |
| `(:Paper)-[:HAS_CHUNK]->(:Chunk)` | `position` | Chunk provenance |
| `(:Chunk)-[:MENTIONS]->(:Entity)` | `confidence` | Entity linking |
| `(:Chunk)-[:SIMILAR_TO]->(:Chunk)` | `score` | GDS/embedding nearest neighbors |
| `(:Question)-[:ANSWERED_BY]->(:Paper)` | `pubmed_id` | QA ground truth |

Vector search will use a Neo4j vector index over `Chunk.embedding` (`LIST<FLOAT>`, 384 dimensions, cosine similarity). Community Edition supports list-backed vector indices; DA/HNSW on dedicated vector nodes is an Enterprise alternative and is not assumed.

## Chunking strategy plan

1. **Fixed-size** — token windows with configurable overlap.
2. **Sentence-based** — sentence boundaries with a token cap.
3. **Semantic clustering** — sentence embeddings clustered with agglomerative clustering by default; HDBSCAN is an optional alternative. t-SNE is for visualization/diagnostic reduction, not a similarity index.

All strategies will preserve paper and position provenance.

## Retrieval and generation plan

- Embed user questions with the same `all-MiniLM-L6-v2` model.
- Retrieve top chunks by cosine similarity, then expand through `SIMILAR_TO` and entity relationships with bounded depth.
- Deduplicate and rank contexts before prompting.
- Use a configurable provider abstraction for OpenAI/Ollama/TGI-compatible endpoints.
- Return answer plus cited PubMed IDs and retrieved chunk IDs for auditability.

## Evaluation plan

- Retrieval: Recall@5, Recall@10, MRR.
- Generation: ROUGE-L and BERTScore against PubMedQA `long_answer`.
- Filter PubMedQA rows by PubMed ID against the ingested paper set.
- Report failed lookups, excluded rows, and metric caveats rather than silently dropping them.

## Failure handling principles

- Missing credentials or unavailable datasets fail with explicit messages and are documented.
- External services are integration-tested separately from unit tests.
- Generated data never enters Git.
- No later-phase behavior is stubbed or faked to make Phase 0 pass.

## Verification sources

Version and compatibility verification notes are in `docs/decisions.md`.
