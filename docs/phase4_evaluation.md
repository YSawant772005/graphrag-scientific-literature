# Phase 4 — Evaluation framework

Phase 4 adds a reproducible evaluation framework for retrieval and, when generated
answers exist, generation. Retrieval evaluation runs independently of any live LLM
provider. The framework reuses the Phase 1 chunk and embedding artifacts, the Phase 2
Neo4j graph, and the Phase 3 retriever and answer generator; it does not modify graph
data, chunking, embeddings, retrieval ranking, or Phase 1 datasets.

## Components

| Component | Location | Purpose |
| --- | --- | --- |
| Dataset preparation | `src/sci_graphrag/evaluation/dataset.py` | Match PubMedQA questions to corpus PMIDs, record exclusions, sample deterministically |
| Retrieval metrics | `src/sci_graphrag/evaluation/metrics.py` | Recall@k, MRR, per-question and aggregate results |
| Offline retrieval | `src/sci_graphrag/evaluation/offline.py` | Exact in-memory cosine search over fixed, sentence, and semantic embeddings |
| Generation metrics | `src/sci_graphrag/evaluation/generation.py` | ROUGE-L and BERTScore, missing-answer handling, optional scoring |
| Reporting | `src/sci_graphrag/evaluation/report.py` | Aggregate report, per-question JSONL, leakage guard |
| Visualisation | `src/sci_graphrag/evaluation/visualization.py` | Retrieval, chunking, and generation charts |
| Runner | `scripts/run_phase4_evaluation.py` | End-to-end CLI |
| Tests | `tests/evaluation/` | Metric, dataset, offline retrieval, report, chart, and runner tests |

## Evaluation dataset

The evaluation questions come from the existing evaluation-only artifact
`data/evaluation/pubmedqa_eval.jsonl`, which contains the `qiaojin/PubMedQA`
`pqa_labeled` rows used in Phase 1. Questions are matched to the 5,000-article corpus by
`pubid` / `pmid`.

Preparation rules:

1. Read only `pubid`, `question`, and `long_answer` from each PubMedQA row. `context` and
   `final_decision` are never read by the dataset builder.
2. Require the PMID to exist in the Phase 1 article set and to have retrievable chunks.
3. Record every excluded row with a stable reason code.
4. Sort eligible questions by `article_id`, then sample with
   `random.Random(seed).sample(eligible, sample_size)`.
5. Keep reference answers in a separate mapping. Retrieval and generation receive only
   the question and the retrieved evidence.
6. Save a manifest with the seed, sampling method, exclusion counts, excluded PMIDs and
   reasons, and a SHA-256 digest of the sampled question/reference payload.

Current artifact counts:

| Quantity | Count |
| --- | ---: |
| PubMedQA evaluation rows | 1,000 |
| PMIDs present in the 5,000-article corpus | 1,000 |
| Eligible after chunkability checks | 999 |
| Excluded: retraction-related article | 1 |
| Sampled for evaluation (seed 42) | 200 |

The excluded PMID is `19757704`; it was retraction-flagged during Phase 1 and therefore
has no retrievable chunks. No question was excluded for a missing question or reference
answer, and no duplicate PMID was present.

The sampled dataset is written to
`data/evaluation/phase4_eval_dataset.jsonl` and the manifest to
`data/manifests/phase4_evaluation_manifest.json`. Both are local, Git-ignored artifacts.
The dataset file contains reference answers for metric scoring and is marked
`evaluation_only: true`. It must not be used as retrieval context.

## Relevance definition

A PubMedQA-linked target Article is the single relevant Article for its question.
Retrieved chunks are ranked in returned order. Duplicate Article identifiers are removed
at their first occurrence so that multiple chunks from one Article do not occupy several
ranks.

- **Recall@k** = `|relevant Articles ∩ first k distinct Articles| / |relevant Articles|`.
  With one target Article this is 1 when the target appears in the first `k` distinct
  Articles and 0 otherwise.
- **MRR** = mean over questions of `1 / rank`, where `rank` is the 1-based rank of the
  first target Article. A question whose target is absent contributes 0.

This is a **retrieval proxy**, not a human relevance judgment and not proof that the
retrieved evidence correctly answers the clinical question. The target Article is used
only after retrieval to compute metrics; it is never passed to the retriever or the
generator.

## Retrieval configurations

### Offline chunking comparison

Phase 2 stores only semantic chunks in Neo4j. To compare all three Phase 1 chunking
strategies with identical questions and settings, the offline evaluator performs exact
cosine search directly over the stored embeddings:

- `data/embeddings/embeddings_fixed.jsonl`
- `data/embeddings/embeddings_sentence.jsonl`
- `data/embeddings/embeddings_semantic.jsonl`

Each question is encoded once with the configured `all-MiniLM-L6-v2` model. The stored
384-dimensional embeddings are normalized and searched exactly. This path does not use
Neo4j and does not change ranking weights.

### Neo4j semantic retrieval

When Neo4j is available, `--mode neo4j` or `--mode all` uses the existing Phase 3
`GraphRAGRetriever`:

- **Vector-only:** the original vector-index results, truncated to `top_k`.
- **Graph-expanded:** the final reranked results after shared-Entity expansion, truncated
  to `top_k`.

The Neo4j vector index is approximate, so its vector-only results are not identical to
the exact offline semantic search. The report labels the two backends separately.

Graph expansion is only meaningful for semantic chunks because the Phase 2 graph was
built from the semantic artifacts. Fixed-token and sentence-boundary strategies are
therefore reported for vector-only retrieval only.

## Retrieval metric formulas

For one question with target set `R` and ranked distinct Articles `A`:

```text
Recall@k = |R ∩ {A[0], ..., A[k-1]}| / |R|
MRR      = 1 / min{ i : A[i-1] ∈ R }, or 0 when no relevant Article is retrieved
```

Aggregates are arithmetic means over the sampled questions. The report also records the
number of questions whose target was found at each cut-off.

## Generation metrics

Generation evaluation is optional and only runs when generated answers exist. The
framework never fabricates answers and never uses reference answers as retrieval or
generation context.

### ROUGE-L

ROUGE-L is computed with the `rouge-score` package using the longest common subsequence
F-measure. Stemming is enabled by default. The prediction is compared against the
PubMedQA `long_answer` reference.

### BERTScore

BERTScore F1 is computed with the `bert-score` package and the configured
`GRAPHRAG_EVALUATION__BERT_SCORE_MODEL` (default `roberta-large-mnli`). The first run may
download the model. Use `--skip-bertscore` when the model is unavailable.

### Missing answers

A missing, blank, or unavailable generated answer is retained as `null` with a
`missing_reason`; it is excluded from the metric mean and counted in `missing`. Reference
answers are looked up only during metric computation. The generation section records the
BERTScore model, whether BERTScore was included, and the provider/model metadata present
in the scored predictions.

### Sources of generated answers

1. `--generate` requests vector-only and graph-expanded answers from the configured
   provider. This requires Neo4j and a running provider.
2. `--predictions <path>` scores externally produced answers from JSONL. This allows
   generation evaluation to run later without regenerating answers.

Prediction JSONL fields:

```json
{"article_id": "pmid:123", "question": "...", "mode": "vector_only", "answer": "...", "provider": "ollama", "model": "llama3.1"}
```

`answer` may be `null` or blank to represent a missing generation. `provider` and `model`
are optional metadata. Duplicate `(article_id, mode)` pairs are rejected.

## Commands

Install the Phase 4 metric dependencies:

```powershell
python -m pip install -e ".[phase4]"
```

Run the offline chunking comparison (no Neo4j or LLM required):

```powershell
python scripts/run_phase4_evaluation.py `
  --sample-size 200 --seed 42 --top-k 10 --mode offline
```

Run the offline comparison and attempt Neo4j semantic/graph retrieval:

```powershell
python scripts/run_phase4_evaluation.py `
  --sample-size 200 --seed 42 --top-k 10 --mode all
```

If Neo4j is unavailable, `--mode all` records `neo4j.available: false` and the connection
error, then completes the offline comparison. Use `--mode neo4j` when graph metrics are
required and Neo4j must be treated as mandatory.

Run with Neo4j and live generation:

```powershell
docker compose up -d neo4j
python scripts/run_phase4_evaluation.py `
  --sample-size 200 --seed 42 --top-k 10 --mode neo4j --generate
```

Score precomputed answers:

```powershell
python scripts/run_phase4_evaluation.py `
  --sample-size 200 --seed 42 --top-k 10 --mode offline `
  --predictions path\to\predictions.jsonl
```

Useful options:

- `--skip-bertscore` — compute ROUGE-L only.
- `--bert-model <name>` — override the configured BERTScore model.
- `--output <path>` — report JSON path.
- `--per-question-output <path>` — per-question JSONL path.
- `--figures-dir <path>` — chart directory.
- `--dataset-output` and `--manifest-output` — evaluation artifact paths.

The default report path is `reports/tables/phase4_retrieval_evaluation.json`, the default
per-question path is `reports/tables/phase4_per_question.jsonl`, and charts are written
under `reports/figures/`. All are Git-ignored.

## Current experimental results

All values below are **actual local results**, not fixture values. Both runs use the same
200 deterministically sampled questions (seed 42), the same relevance definition, and
`top_k = 10`.

Two runs are preserved:

| Run | Date | Neo4j | Default report |
| --- | --- | --- | --- |
| A — offline chunking only | 2026-12-04 | unavailable | `reports/tables/phase4_retrieval_evaluation_offline_2026-12-04.json` |
| B — offline + live Neo4j | 2026-12-04 | available | `reports/tables/phase4_retrieval_evaluation.json` |

Run A is also preserved in
`reports/tables/phase4_per_question_offline_2026-12-04.jsonl` and
`data/manifests/phase4_evaluation_manifest_offline_2026-12-04.json`. The default report was
not overwritten without keeping these copies.

### Offline chunking comparison (Run A, preserved)

Exact in-memory cosine search over the stored Phase 1 embeddings:

| Chunking strategy | Recall@5 | Recall@10 | MRR |
| --- | ---: | ---: | ---: |
| Fixed-token | 0.995 | 0.995 | 0.980 |
| Sentence-boundary | 0.995 | 1.000 | 0.988 |
| Semantic | 0.995 | 0.995 | 0.967 |

Interpretation limits:

- All three strategies retrieve the target Article for at least 199 of 200 questions at
  Recall@5. The sample is therefore close to saturated for this target-Article proxy.
- Sentence-boundary chunking has the highest MRR on this sample; semantic chunking has
  the lowest. The differences are small and are not evidence that one strategy is
  generally better.
- The semantic row uses exact in-memory search, not the Neo4j approximate vector index.
- These numbers do not measure answer correctness, clinical validity, or graph-expansion
  benefit.

### Live Neo4j retrieval (Run B)

The existing `neo4j:2026.10.2` compose service was started from its existing data volume.
The graph was not rebuilt or reset. Verified counts matched the Phase 2 manifest:
4,990 Articles, 33,683 Chunks, 78,184 Entities, 33,683 `HAS_CHUNK`, 344,683 `MENTIONS`,
9,589 `SEMANTIC_SIMILAR`, and vector index `chunk_embedding` state `ONLINE`
(384 dimensions, cosine).

| Configuration | Recall@5 | Recall@10 | MRR | Hits@5 | Hits@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neo4j vector-only (semantic) | 0.990 | 0.990 | 0.964 | 198 | 198 |
| Neo4j graph-expanded (semantic) | 0.740 | 0.915 | 0.459 | 148 | 183 |

The Neo4j vector-only result is slightly below the exact in-memory semantic result
(0.990 vs 0.995 Recall@5/10), consistent with the vector index being approximate. The
graph-expanded result is materially worse on every cut-off and on MRR.

### Graph-expansion analysis (Run B)

Per-question comparison of the two Neo4j modes:

| Outcome | Questions |
| --- | ---: |
| Target rank improved | 2 |
| Target rank degraded | 144 |
| Target rank unchanged | 52 |
| Target missing from both modes | 2 |
| Target dropped out of the top 10 after expansion | 15 |

- Graph expansion added a mean of **7.75** non-seed Chunks to each top-10 list; every one
  of the 200 questions received at least one graph addition.
- The target Article was rank 1 for 189/200 vector-only queries but for only 53/200
  graph-expanded queries.
- The equal-weight reranker gives graph additions a distance bonus and a shared-Entity
  bonus. Because Entity types are generic (`ENTITY`) and many Entities are common
  scientific terms, shared-Entity additions frequently displace the correct vector seed.
- This corroborates the earlier concern that generic shared entities can harm reranking.
  No retrieval weights, thresholds, or algorithms were changed during this experiment.
- These numbers are a target-Article proxy; they do not by themselves prove that
  graph-expanded evidence is less useful for answering. They do show that the current
  reranker is not competitive with vector-only retrieval on this sample.

### Not measured

- **ROUGE-L and BERTScore:** no genuine generated answers exist because Ollama is not
  installed on this machine. The generation section records `evaluated: false` and no
  generation chart is produced. No answers were fabricated.
- **Live Ollama smoke test:** blocked by the missing Ollama installation. The
  empty-evidence abstention path and the provider connection-error path were validated
  without a live model.

Fixture-based unit tests exercise the ROUGE-L and BERTScore pipeline with controlled
answers and an injected BERTScore scorer. Those values are tests, not experimental
results, and are not reported as model quality.

## Visualisations

The runner writes:

- `reports/figures/phase4_retrieval_metrics.png` — Recall@5, Recall@10, and MRR for every
  available retrieval configuration. In Run B this contains the three exact offline
  strategies plus Neo4j vector-only and graph-expanded semantic retrieval.
- `reports/figures/phase4_chunking_comparison.png` — the three offline chunking
  strategies only, so the chunking comparison is not mixed with the Neo4j backends.
- `reports/figures/phase4_generation_metrics.png` — only when actual generated answers
  were scored. The chart is suppressed when generation data is unavailable.

Charts are suppressed rather than filled with placeholders when the underlying data does
not exist.

## Report structure

The JSON report contains:

- `dataset` — seed, sample counts, exclusion reasons, sampling method, and digest.
- `retrieval.strategies` — per-strategy vector-only aggregates and backend labels.
- `retrieval.neo4j` — attempted/available state, vector-only and graph-expanded
  aggregates when available, or the connection error.
- `generation` — evaluated state, ROUGE-L and BERTScore aggregates, and per-prediction
  scores.
- `per_question` — one row per question, strategy, and mode with retrieved Chunk/Article
  IDs, target rank, Recall@k, and reciprocal rank.

Reference answers are deliberately absent from the retrieval and per-question sections.
The runner also scans the serialized report for full reference-answer strings and raises
an error if leakage is detected.

## Reproducibility and limitations

- The sample is deterministic for a fixed seed and artifact set.
- The manifest records the sampling method, exclusions, and a question/reference digest.
- The runner records the configured `top_k`, cut-offs, seed, and backend labels.
- Phase 1 data, Phase 2 graph data, embeddings, and retrieval ranking are not modified.
- The target-Article proxy can overstate retrieval quality because the corpus contains
  only one PubMedQA-linked Article per question and many questions are lexically close to
  their source abstract.
- ROUGE-L and BERTScore measure similarity to the PubMedQA reference, not clinical
  correctness. Reference answers may themselves be extractive or incomplete.
- BERTScore model choice and version affect scores; record the configured model.
- Graph-expanded results depend on the approximate Phase 2 graph and generic Entity
  extraction. They must be reviewed separately from vector-only results.
