# Architecture

This document describes the GraphRAG scientific-literature system. Phases 0–4 and the
Phase 5.4 interactive evidence-grounded application are implemented.

## System goal

Answer research questions using graph-augmented retrieval over PubMed abstracts.
PubMedQA question/answer pairs are isolated evaluation data; only questions may be used
by the Phase 3 retrieval comparison, and reference answers/context labels are never
retrieval or generation context.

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
    J --> K[Phase 5: Streamlit application]
```

## Phase boundaries

| Phase | Inputs | Outputs | External dependency |
| --- | --- | --- | --- |
| 0 | Empty repository | Project skeleton and checks | Python 3.11 only |
| 1 | PubMedQA + NCBI E-utilities | Normalized records, chunks, embeddings | HF access / NCBI network |
| 2 | Phase 1 artifacts | Neo4j graph and vector indices | Docker + Neo4j |
| 3 | Graph + question | Retrieved contexts and evidence-grounded answers | Neo4j + configured LLM provider |
| 4 | Phase 1 artifacts + Phase 3 retrieval + PubMedQA references | Recall@5/10, MRR, ROUGE-L, BERTScore, reports, charts | Local metric models; optional Neo4j and LLM |
| 5.1 | Existing Phase 1–3 components | Interactive question, evidence, answer, and graph interface | Streamlit browser; Neo4j; optional configured LLM |
| 5.2 | Phase 5.1 result state and bounded subgraphs | Citation navigation, graph focus/inspection, session history, optional strategy comparison | Streamlit session; Neo4j; optional configured LLM |
| 5.3 | Retrieved evidence and explicit provider configuration | Bounded evidence-grounded generation, strict citation validation, optional provider-backed query decomposition | Neo4j; selected OpenAI, Ollama, or TGI provider |
| 5.4 | Existing bounded subgraphs and read-only Neo4j services | Layered, interactive question-focused graph and independent bounded explorer with search, filters, inspection, and one-hop expansion | Streamlit session; Neo4j (read-only) |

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
├── retrieval/            # vector search, Entity expansion, reranking, comparison
├── generation/           # provider-configured evidence-bounded answers
├── evaluation/           # Phase 4 dataset, metrics, reports, and charts
├── pipeline.py           # Phase 1 orchestration
├── io.py                 # JSONL/JSON/hash helpers
├── __init__.py
└── logging.py            # idempotent package logger setup
```

The Streamlit application is a separate `app/` package. Its service layer adapts the
existing `sci_graphrag` components and does not duplicate retrieval or generation logic.

## Phase 5 application

- `app/streamlit_app.py` composes the page and manages cached runtime/status checks.
- `app/services/` adapts `GraphRAGRetriever`, `AnswerGenerator`, and read-only Neo4j
  access. Vector-only retrieval is the UI default; graph-expanded ranking remains
  experimental and does not change production ranking weights. Optional comparison
  executes the vector-only and graph-expanded pipelines independently and generates an
  answer only from the selected strategy.
- `app/components/` renders the question form, service status, answer/citations, retrieved
  evidence, graph, session-only search history, and scope/limitations. Verified citation
  controls focus the corresponding retrieved passage. Phase 5.4 adds a shared graph
  workspace, a question-focused subgraph, and an independent searchable explorer.
- `app/visualization/` converts only the current bounded Neo4j subgraph into an
  interactive Plotly view using a deterministic Article → Chunk → Entity layout, distinct
  relationship styles, click selection, and hidden-by-default labels. It never requests
  or embeds the full graph.
- `app/utils/` contains display-safe formatting, config validation, and session-state
  helpers. Citation IDs are resolved again against the retrieved chunks before display.
  Search history is capped at ten entries and is not persisted outside Streamlit session
  state.
- `AnswerGenerator` constructs a bounded context from deduplicated retrieved chunks,
  article metadata, and source passages. It sends a structured scientific prompt to only
  the explicitly selected provider and rejects malformed or unsupported citations.
- `src/sci_graphrag/generation/verification.py` provides claim-level evidence
  verification (`SUPPORTED`, `CONTRADICTED`, `NOT_ESTABLISHED`), flagging polarity/directional
  conflicts, ungrounded numbers, and causal overreach, and synthesizing a verified answer
  that excludes contradicted or unestablished claims.
- `src/sci_graphrag/retrieval/graph_reranking.py` provides experimental generic-entity
  filtering and Neo4j GDS / local NetworkX subgraph centrality (`PageRank` and
  `Betweenness`) isolated from the vector-only production retrieval default.
- `src/sci_graphrag/evaluation/answer_quality.py` evaluates claim support, contradiction
  rate, unsupported-claim rate, abstention accuracy, citation provenance, decomposition
  deltas, and human-annotation CSV export across six scientific question categories.
- `ProviderBackedQueryDecomposer` makes an opt-in provider call, validates its bounded
  subquestions, searches the original question plus those subquestions, then merges
  evidence in retrieval order and deduplicates Chunk IDs without reranking.
- Provider status checks use non-generation health/model-list endpoints. Credentials are
  held as `SecretStr`, are not displayed, and are not logged. Provider failure does not
  trigger fallback to another provider or fabricated output.

See [`phase5_application.md`](phase5_application.md) for installation, environment
configuration, commands, and operational limits.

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

- Embed each question once using the existing `all-MiniLM-L6-v2` model; stored corpus
  embeddings are reused.
- Retrieve vector candidates from the existing 384-dimensional cosine index, then expand
  through Chunk–Entity–Chunk `MENTIONS` paths (two relationships, maximum depth 2).
- Keep vector seeds and graph additions separate, remove duplicate Chunk IDs, and rank
  candidates with the documented equal-weight baseline in
  [`docs/phase3_retrieval.md`](phase3_retrieval.md).
- Generate structured answers through the configured OpenAI, Ollama, or TGI-compatible
  provider. Bound context by configured context/output limits, preserve each chunk's
  identifiers/title/text, and validate citations against supplied evidence. Return an
  explicit insufficiency state rather than a fallback answer. PubMedQA references remain
  isolated from generation.
- Optional decomposition asks the selected provider whether it is useful, validates a
  bounded set of relevant subquestions, retrieves both the original and subquestions,
  and merges/deduplicates evidence in retrieval order. It is not claimed to improve
  retrieval.
- Retrieval and generation are separate components. Neither writes to Neo4j.
- The diagnostic PubMedQA comparison selects 10 PMID-matched questions deterministically
  (seed 42 by default). It uses the matched Article only as a retrieval-hit proxy; it does
  not use `long_answer`, `final_decision`, or `context` as input.

## Evaluation framework

- The Phase 4 dataset builder matches PubMedQA `pqa_labeled` rows to the 5,000-article
  corpus by PMID, records every exclusion with a reason, and samples deterministically
  with `random.Random(seed)`.
- Only `pubid`, `question`, and `long_answer` are read during dataset preparation.
  Retrieval and generation receive only the question and retrieved evidence; reference
  answers are held separately and used only by metric code after generation.
- Retrieval metrics are Recall@5, Recall@10, and MRR. The target Article is a retrieval
  proxy; duplicate Article IDs are collapsed at first occurrence.
- The offline evaluator performs exact cosine search over the stored fixed, sentence, and
  semantic embeddings. This allows chunking-strategy comparison without Neo4j.
- The Neo4j evaluator reuses the Phase 3 retriever for semantic vector-only and
  graph-expanded results. Graph expansion is only available for semantic chunks because
  that is what the Phase 2 graph contains.
- On the 2026-12-04 live 200-question run, Neo4j vector-only reached Recall@10 0.990 and
  MRR 0.964, while graph-expanded reached Recall@10 0.915 and MRR 0.459. Graph expansion
  added a mean 7.75 chunks to each top-10 and degraded the target rank for 144 questions.
  The result is reported as-is; ranking weights and algorithms were not changed.
- Generation metrics are ROUGE-L and BERTScore against PubMedQA `long_answer`. They are
  optional, score only real generated answers, and record missing answers instead of
  fabricating them.
- Reports contain aggregate and per-question retrieval results. Reference answers are
  absent from retrieval and per-question sections; a runtime leakage guard checks the
  serialized report.
- Report failed lookups, excluded rows, unavailable backends, and metric caveats rather
  than silently dropping them.
- See `docs/phase4_evaluation.md` for commands, formulas, current results, and limits.

## Failure handling principles

- Missing credentials or unavailable datasets fail with explicit messages and are documented.
- External services are integration-tested separately from unit tests.
- Generated data never enters Git.
- No later-phase behavior is stubbed or faked to make Phase 0 pass.

## Verification sources

Version and compatibility verification notes are in `docs/decisions.md`.
