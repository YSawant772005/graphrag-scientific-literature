# Architecture

This document describes the GraphRAG scientific-literature system. Phases 0 and 1 are
implemented; later phases remain proposed and gated on explicit approval.

## System goal

Answer research questions using a graph-augmented retrieval pipeline built from PubMed abstracts and PubMedQA question/answer pairs. The system should be reproducible, configurable, and auditable at every phase.

## High-level flow

```mermaid
flowchart LR
    A[NCBI PubMed E-utilities\n1,000 PubMedQA-linked + 4,000 query-selected abstracts] --> B[Phase 1: ingestion + validation]
    C[qiaojin/PubMedQA\npqa_labeled] --> D[Phase 1: PMID-only mapping; QA fields isolated]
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
| 1 | PubMedQA + NCBI E-utilities | Normalized records, chunks, embeddings | HF access / NCBI network |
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
├── ingestion/            # PubMedQA + NCBI PubMed E-utilities
├── chunking/             # fixed, sentence, semantic strategies
├── embeddings/           # all-MiniLM-L6-v2 wrapper
├── visualization/        # chunk and cluster diagnostics
├── graph/                # Neo4j schema, entity extraction, Phase 2 ingestion
├── pipeline.py           # Phase 1 orchestration
├── io.py                 # JSONL/JSON/hash helpers
├── __init__.py
└── logging.py            # idempotent package logger setup
```

Later phases may add `retrieval/`, `generation/`, `evaluation/`, and `ui/` modules under the same package.

## Configuration model

`Settings` is a `pydantic-settings` model with nested groups:

- `paths` — project root and generated artifact directories
- `dataset` — PubMedQA split, NCBI query/tool/email/API key, corpus sizes, seed
- `embedding` — model name, 384 dimensions, batch size, device
- `chunking` — parameters for all three strategies and clustering choice
- `graph` — Neo4j URI/auth, image/plugin versions, vector-index settings, traversal limits
- `llm` — provider selection and provider-specific model/base URL/key
- `evaluation` — metric configuration
- `app` — environment, log level, and log format

Environment variables use `GRAPHRAG_<GROUP>__<FIELD>`. Secrets use `pydantic.SecretStr` and must never appear in logs or commits.

## Knowledge graph schema

| Node/relationship | Key properties | Purpose |
| --- | --- | --- |
| `(:Article)` | `article_id`, `title`, `pub_date` | PMID-keyed article metadata |
| `(:Chunk)` | `chunk_id`, `text`, `embedding` (384 floats) | Semantic abstract segment and vector |
| `(:Entity)` | `name`, `type` | Normalized scispaCy mention |
| `(:Article)-[:HAS_CHUNK]->(:Chunk)` | — | Article/chunk provenance |
| `(:Chunk)-[:MENTIONS]->(:Entity)` | — | Traceable biomedical entity mention |
| `(:Chunk)-[:SEMANTIC_SIMILAR]->(:Chunk)` | `cosine_similarity` | Bounded GDS kNN edges above 0.85 |

Phase 2 uses a Neo4j vector index over `Chunk.embedding` (`LIST<FLOAT>`, 384 dimensions,
cosine similarity). The current SciSpacy model's mention labels are broad rather than
ontology categories; see `docs/phase2_knowledge_graph.md` for limits and details.

## Data selection plan

The approved Phase 1 corpus is exactly 5,000 unique PMIDs:

1. **1,000 PubMedQA-linked PMIDs** from `qiaojin/PubMedQA`, config `pqa_labeled`, split `train`.
2. **4,000 supplemental PMIDs** selected from the complete NCBI ESearch result pool for the approved clinical human-research query.
3. PubMedQA PMIDs are excluded from the supplemental pool.
4. Supplemental selection uses `random.Random(seed).sample(sorted(eligible_pmids), 4000)`, with the seed, complete PMID pool, sorting rule, and selected list saved.
5. PubMedQA questions, long answers, decisions, and context labels are evaluation-only and are never chunked, embedded, or inserted into the retrieval corpus.

See `docs/data_sources.md` for the exact query, provenance, and limitations.

## Chunking strategy plan

1. **Fixed-size** — token windows with configurable overlap.
2. **Sentence-based** — sentence boundaries with a token cap.
3. **Semantic clustering** — sentence embeddings clustered with agglomerative clustering by default; HDBSCAN is an optional alternative. HDBSCAN noise sentences are preserved as singleton segments. t-SNE is for visualization/diagnostic reduction, not a similarity index.

All strategies preserve paper, chunk, token-position, and sentence-position provenance.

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
- Phase 1 persists questions and ground-truth fields only in the isolated evaluation
  artifact; those fields are consumed for evaluation only and are not added to retrieval
  chunks, embeddings, or the knowledge graph.
- Report failed lookups, excluded rows, and metric caveats rather than silently dropping them.

## Failure handling principles

- Missing credentials or unavailable datasets fail with explicit messages and are documented.
- External services are integration-tested separately from unit tests.
- Generated data never enters Git.
- No later-phase behavior is stubbed or faked to make Phase 0 pass.

## Verification sources

Version and compatibility verification notes are in `docs/decisions.md`.
