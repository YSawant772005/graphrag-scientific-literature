# Phase 4.2 — Controlled graph-retrieval ablation

Phase 4.2 asks a narrow, falsifiable question: **does the existing knowledge graph add
retrieval value over vector-only retrieval?** The experiment keeps the Phase 1 data, the
Phase 2 Neo4j graph, the embedding model, the 200-question sample (seed 42), and the
top-k settings fixed. Only experimental candidate selection and reranking change, and
they are isolated from the production retriever.

**Verdict: no graph strategy beat vector-only on the untouched holdout.** The current
production reranker is substantially harmful (holdout MRR 0.472 vs vector-only 0.965).
Entity-IDF weighting removes most of that harm (MRR 0.744) but does not close the gap.
The development-tuned relevance gate selects the reject-all control, so its holdout
result is exactly vector-only. A non-degenerate gate at the best development threshold
that admits candidates reaches MRR 0.776–0.800, still below 0.965.

No production ranking, default, graph data, embedding, chunk, or Phase 1 artifact was
changed. Nothing was committed.

## 1. Fixed experimental contract

| Item | Value |
| --- | --- |
| Evaluation questions | 200 PubMedQA questions, seed 42 |
| Corpus | 4,990 Articles, 33,683 Chunks, 78,184 Entities |
| Query encoder | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| Vector seeds per question | top 10 by Neo4j vector index |
| Graph candidate universe | up to 200 non-seed Chunks two relationships away through shared Entities |
| Maximum graph candidates selected | 20 (production setting) |
| Final ranking size | top 10 |
| Relevance proxy | one target Article per question (`pmid:<PMID>`) |
| Metrics | Recall@5, Recall@10, MRR, target rank change, displacement |
| Retrieval writes to Neo4j | none |

The 200 graph candidates are fetched once per question and the same universe is supplied
to every strategy. The production strategy re-selects its 20 candidates from that
universe using the production order, so differences between strategies come only from
selection, support weighting, and gating—not from different Neo4j queries.

### Development / holdout split

Questions are sorted by `article_id`, then shuffled with
`random.Random(1042).shuffle`. The first 100 form the development split and the remaining
100 form the holdout.

| Split | Count | Use |
| --- | ---: | --- |
| Full sample | 200 | Context and reproduction of Phase 4 |
| Development | 100 | Only split used for threshold selection |
| Holdout | 100 | Evaluated once with the selected configuration |

The holdout was not used to choose any threshold, weight, or strategy. The full-sample
numbers are reported for continuity with Phase 4 and are not used for tuning.

## 2. Strategies

The strategy code lives in `src/sci_graphrag/evaluation/graph_optimization.py` and is
not imported by the production retriever.

| ID | Name | Graph candidates | Entity support | Selection | Gate |
| --- | --- | --- | --- | --- | --- |
| A | `vector_only` | none | none | vector index order | none |
| B | `graph_production` | yes | count `n/(n+1)` | shared-count order | none |
| C | `graph_idf_rerank` | yes | IDF support | production shared-count order | none |
| D | `graph_gate` | yes | count `n/(n+1)` | shared-count order | query relevance |
| E | `graph_idf_gate` | yes | IDF support | IDF order | query relevance |
| — | `graph_idf` | yes | IDF support | IDF order | none |

`graph_idf` is an added decomposition: it separates the effect of IDF **selection** from
IDF **reranking** and is not part of the A–E requirement.

## 3. Exact formulas

Let `q` be the query embedding and `c` a Chunk embedding. Cosine similarity is computed
directly from the stored embeddings and clipped to `[-1, 1]`:

```text
cos(q, c) = (q · c) / (||q|| ||c||)
```

### Vector relevance

```text
V = (cos(q, c) + 1) / 2
```

### Graph proximity

```text
G = 1 / (1 + d)
```

All expansion candidates are returned by the existing Cypher query with `d = 2`, so
`G = 1/3` for every graph candidate. Vector seeds have `d = 0`, so `G = 1`.

### Entity support

For a candidate with a set `E` of distinct shared Entity names, let `n = |E|`.

Production count support:

```text
S_count = n / (n + 1)
```

IDF support:

```text
idf(e)   = ln((N + 1) / (df(e) + 1)) + 1
S_idf(E) = sum_{e in E} idf(e)
E_idf    = S_idf(E) / (S_idf(E) + max_idf)
max_idf  = ln((N + 1) / (1 + 1)) + 1
```

where `N = 33,683` Chunks and `df(e)` is the number of distinct Chunks mentioning Entity
`e`. An Entity missing from the frequency map is treated as maximally generic
(`df = N`). `E_idf` is bounded in `[0, 1)`. For a singleton Entity with `df = 1`,
`E_idf = 1/2`, which is exactly the production count support for `n = 1`; generic
Entities reduce support below that value.

### Final score

All strategies use the same equal-weight combination as production:

```text
score = (V + G + E) / 3
```

Ties break by higher cosine similarity, then by lexicographically smaller Chunk ID.
Vector-only is the same formula with `E = 0` and `G = 1`.

### Selection

Production selection orders graph candidates by:

```text
(-shared_entity_count, chunk_id)
```

IDF selection orders them by:

```text
(-E_idf, -shared_entity_count, chunk_id)
```

The top 20 are retained before gating.

### Relevance gate

A graph candidate is admitted only when:

```text
cos(q, c) >= threshold
```

Vector seeds are always retained. The gate never removes a seed and never changes the
vector candidate set.

### Gate threshold selection

The development threshold grid is built from the development graph-candidate cosine
distribution:

```text
quantiles = [0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
thresholds = round(clip(quantile, 0, 1), 4) union {0.0, 1.0}
```

This produced:

```text
[0.0, 0.0192, 0.0776, 0.1501, 0.2380, 0.3258, 0.3807, 0.4820, 0.6091, 1.0]
```

Each gated strategy (`graph_gate` and `graph_idf_gate`) is tuned independently on the
development split. Selection order is: highest development MRR, then highest development
Recall@10, then fewest mean graph additions, then the higher (more conservative)
threshold. `0.0` and `1.0` are explicit control bounds; `1.0` is the reject-all control.
Both strategies independently select `1.0`.

## 4. Results

### 4.1 Full 200 questions

| Strategy | R@5 | R@10 | MRR | Mean additions | Mean admitted graph cos | Improved | Degraded | Unchanged | Missing both | Displaced | Mean rank Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A `vector_only` | 0.990 | 0.990 | **0.9642** | 0.00 | — | 0 | 0 | 198 | 2 | 0 | 0.000 |
| B `graph_production` | 0.740 | 0.915 | 0.4594 | 7.75 | 0.2086 | 2 | 144 | 52 | 2 | 15 | −2.311 |
| C `graph_idf_rerank` | 0.955 | 0.985 | 0.7358 | 4.15 | 0.2086 | 2 | 81 | 115 | 2 | 1 | −0.756 |
| — `graph_idf` | 0.940 | 0.970 | 0.7029 | 5.51 | 0.2592 | 2 | 89 | 107 | 2 | 4 | −0.861 |
| D `graph_gate` | 0.990 | 0.990 | 0.9642 | 0.00 | — | 0 | 0 | 198 | 2 | 0 | 0.000 |
| E `graph_idf_gate` | 0.990 | 0.990 | 0.9642 | 0.00 | — | 0 | 0 | 198 | 2 | 0 | 0.000 |

`Improved`/`Degraded` compare each strategy's target rank against vector-only on the same
question. `Displaced` means the target was in the vector-only top 10 but absent from the
strategy's top 10. `Mean rank Δ` is `vector_rank − strategy_rank` over questions where
both ranks exist; positive is better.

### 4.2 Development 100 (tuning split)

| Strategy | R@5 | R@10 | MRR | Mean additions | Displaced |
| --- | ---: | ---: | ---: | ---: | ---: |
| A `vector_only` | 0.980 | 0.980 | **0.9633** | 0.00 | 0 |
| B `graph_production` | 0.720 | 0.910 | 0.4463 | 7.87 | 7 |
| C `graph_idf_rerank` | 0.930 | 0.970 | 0.7275 | 4.36 | 1 |
| — `graph_idf` | 0.910 | 0.950 | 0.6860 | 5.74 | 3 |
| D `graph_gate` | 0.980 | 0.980 | 0.9633 | 0.00 | 0 |
| E `graph_idf_gate` | 0.980 | 0.980 | 0.9633 | 0.00 | 0 |

### 4.3 Holdout 100 (untouched evaluation)

| Strategy | R@5 | R@10 | MRR | Mean additions | Displaced |
| --- | ---: | ---: | ---: | ---: | ---: |
| A `vector_only` | 1.000 | 1.000 | **0.9650** | 0.00 | 0 |
| B `graph_production` | 0.760 | 0.920 | 0.4724 | 7.63 | 8 |
| C `graph_idf_rerank` | 0.980 | 1.000 | 0.7441 | 3.94 | 0 |
| — `graph_idf` | 0.970 | 0.990 | 0.7199 | 5.28 | 1 |
| D `graph_gate` | 1.000 | 1.000 | 0.9650 | 0.00 | 0 |
| E `graph_idf_gate` | 1.000 | 1.000 | 0.9650 | 0.00 | 0 |

### 4.4 Paired bootstrap versus vector-only, holdout

2,000 paired resamples, seed 42, 95% interval on the mean difference.

| Strategy | Metric | Observed Δ | 95% CI |
| --- | --- | ---: | ---: |
| B `graph_production` | MRR | −0.4926 | [−0.5634, −0.4178] |
| B `graph_production` | Recall@5 | −0.2400 | [−0.3200, −0.1600] |
| B `graph_production` | Recall@10 | −0.0800 | [−0.1300, −0.0300] |
| C `graph_idf_rerank` | MRR | −0.2209 | [−0.2821, −0.1585] |
| C `graph_idf_rerank` | Recall@5 | −0.0200 | [−0.0500, 0.0000] |
| C `graph_idf_rerank` | Recall@10 | 0.0000 | [0.0000, 0.0000] |
| — `graph_idf` | MRR | −0.2451 | [−0.3086, −0.1788] |
| — `graph_idf` | Recall@5 | −0.0300 | [−0.0700, 0.0000] |
| — `graph_idf` | Recall@10 | −0.0100 | [−0.0300, 0.0000] |
| D/E selected gate | all | 0.0000 | [0.0000, 0.0000] |

The selected gate is exactly vector-only by construction, so its interval is degenerate.
The negative intervals for B, C, and `graph_idf` exclude zero.

## 5. Why graph expansion degrades

### 5.1 Candidate similarity

Cosine similarity of the fixed candidate pools:

| Split | Seeds mean | Seeds median | Seeds p90 | Graph mean | Graph median | Graph p90 | Graph max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 0.5892 | 0.5693 | 0.7596 | 0.1623 | 0.1504 | 0.3246 | 0.6091 |
| Development | 0.5844 | 0.5616 | 0.7599 | 0.1626 | 0.1501 | 0.3258 | 0.6091 |
| Holdout | 0.5940 | 0.5763 | 0.7591 | 0.1619 | 0.1506 | 0.3226 | 0.6023 |

Graph candidates are on average about 0.43 cosine points weaker than the vector seeds,
and 90% of them fall below 0.33 while the median seed is 0.57. The graph is therefore
proposing semantically distant Chunks.

### 5.2 Generic Entities dominate expansion

The Entity extractor stores all mentions with a single generic type (`ENTITY`), and the
most frequent Entities are section boilerplate:

| Entity | Document frequency | IDF |
| --- | ---: | ---: |
| patients | 8,935 | 2.3269 |
| study | 3,893 | 3.1576 |
| results | 2,909 | 3.4489 |
| methods | 2,481 | 3.6080 |
| treatment | 2,004 | 3.8214 |
| groups | 1,868 | 3.8916 |
| years | 1,857 | 3.8975 |
| participants | 1,749 | 3.9574 |
| background | 1,573 | 4.0634 |
| group | 1,546 | 4.0807 |

Document-frequency distribution: minimum 1, median 1, mean 4.4086, maximum 8,935.
IDF examples: `df=1 → 10.7316`, `df=100 → 6.8097`, `df=1000 → 4.5160`.

Because expansion ranks candidates by **number** of shared Entities, Chunks that share
boilerplate such as "patients", "study", "methods", and "results" are promoted. The
production score then adds a full distance bonus (`1/3`) and an Entity bonus up to
`1/2` to every graph candidate, while a seed receives a distance bonus of `1` and no
Entity bonus. A graph candidate with cosine 0.5 and several shared Entities can
therefore outrank a seed with cosine around 0.4. Since the correct Article is usually
already at rank 1–3, those promotions lower MRR and sometimes push the target out of the
top 10.

This also explains why vector-only Recall@5 is already 0.99 on the full sample and 1.00
on the holdout: there is essentially no recall headroom. Graph expansion can only
displace correct evidence, not recover missing evidence, under this relevance proxy.

## 6. Gate behaviour and sensitivity

Development gate curves (each gated strategy is tuned independently):

Count-based gate (`graph_gate`):

| Threshold | Admitted | Rejected | R@5 | R@10 | MRR | Mean additions | Mean admitted cos |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0000 | 1,914 | 86 | 0.720 | 0.910 | 0.4463 | 7.87 | 0.2210 |
| 0.0192 | 1,868 | 132 | 0.720 | 0.910 | 0.4463 | 7.87 | 0.2254 |
| 0.0776 | 1,662 | 338 | 0.720 | 0.910 | 0.4463 | 7.86 | 0.2448 |
| 0.1501 | 1,264 | 736 | 0.720 | 0.910 | 0.4467 | 7.63 | 0.2866 |
| 0.2380 | 811 | 1,189 | 0.730 | 0.920 | 0.4518 | 6.66 | 0.3433 |
| 0.3258 | 448 | 1,552 | 0.800 | 0.950 | 0.4763 | 4.40 | 0.4018 |
| 0.3807 | 260 | 1,740 | 0.820 | 0.980 | 0.5428 | 2.60 | 0.4411 |
| 0.4820 | 68 | 1,932 | 0.970 | 0.980 | 0.7843 | 0.68 | 0.5114 |
| 0.6091 | 0 | 2,000 | 0.980 | 0.980 | 0.9633 | 0.00 | — |
| 1.0000 | 0 | 2,000 | 0.980 | 0.980 | 0.9633 | 0.00 | — |

IDF gate (`graph_idf_gate`), same development questions:

| Threshold | Admitted | Rejected | R@5 | R@10 | MRR | Mean additions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0000 | 1,942 | 58 | 0.910 | 0.950 | 0.6860 | 5.74 |
| 0.0192 | 1,911 | 89 | 0.910 | 0.950 | 0.6860 | 5.74 |
| 0.0776 | 1,786 | 214 | 0.910 | 0.950 | 0.6860 | 5.74 |
| 0.1501 | 1,503 | 497 | 0.910 | 0.950 | 0.6860 | 5.72 |
| 0.2380 | 1,097 | 903 | 0.910 | 0.950 | 0.6860 | 5.66 |
| 0.3258 | 709 | 1,291 | 0.910 | 0.950 | 0.6933 | 5.18 |
| 0.3807 | 437 | 1,563 | 0.910 | 0.960 | 0.7035 | 3.87 |
| 0.4820 | 124 | 1,876 | 0.960 | 0.980 | 0.8023 | 1.21 |
| 0.6091 | 0 | 2,000 | 0.980 | 0.980 | 0.9633 | 0.00 |
| 1.0000 | 0 | 2,000 | 0.980 | 0.980 | 0.9633 | 0.00 |

The IDF gate dominates the count gate at every non-degenerate threshold. At threshold
0, development MRR is 0.6860 versus 0.4463; at 0.482 it is 0.8023 versus 0.7843. This
confirms that downweighting generic Entities improves candidate quality, not just final
reranking. Both strategies still select the reject-all control `1.0`.

As the threshold rises, candidate quality rises and the damage shrinks, but MRR never
exceeds vector-only. The selection rule chooses `1.0`, the explicit reject-all control,
because it has the best development MRR and no graph additions. `0.6091` is the rounded
maximum observed development graph cosine; the rounding places it just above the single
highest candidate, so it also admits none. This is a boundary effect, not a hidden tuning
choice.

### Secondary sensitivity analysis (not the selected configuration)

To show what a gate that actually admits candidates does, the best development threshold
with at least one admitted candidate (`0.4820`) was evaluated once on the holdout:

| Strategy at threshold 0.482 | Holdout R@5 | Holdout R@10 | Holdout MRR | Mean additions |
| --- | ---: | ---: | ---: | ---: |
| `graph_gate` | 1.000 | 1.000 | 0.7755 | 0.73 |
| `graph_idf_gate` | 0.990 | 1.000 | 0.7995 | 1.38 |
| `vector_only` | 1.000 | 1.000 | **0.9650** | 0.00 |

Even the best non-degenerate gate remains 0.17–0.19 MRR below vector-only. This
sensitivity result is clearly secondary; it did not drive the primary selection.

## 7. Interpretation

1. **Graph retrieval does not add retrieval value on this benchmark.** No A–E strategy
   beats vector-only on holdout. The production reranker is actively harmful.
2. **The harm is caused by candidate quality and generic Entities, not by the idea of
   graph evidence.** The graph candidates are semantically weak (mean cosine 0.162) and
   are selected by shared boilerplate Entity counts. IDF weighting confirms the diagnosis:
   downweighting generic Entities raises MRR from 0.459 to 0.736, a large improvement,
   but cannot make weak candidates competitive with strong vector seeds.
3. **Gating works as a safety valve, not as an improvement mechanism.** It can recover
   vector-only performance by rejecting expansion, but every gate that admits a
   meaningful number of graph candidates lowers MRR. IDF makes the gate curve uniformly
   better, yet the curve still stays below vector-only at every threshold that admits
   candidates.
4. **Recall is saturated under the current relevance proxy.** Vector-only Recall@5 is
   0.99 on 200 questions and 1.00 on holdout. Any reranking that promotes graph
   candidates can only move the target down.
5. **The production default should remain vector-only.** If graph context is retained for
   answer generation, it should be supplied as optional background evidence, not used to
   reorder vector results.

## 8. Limitations

- Relevance is a single target Article per question. A future multi-Article or
  answer-grounded relevance definition could change the recall picture.
- The sample is 200 PubMedQA yes/no questions from one corpus and one embedding model.
  Results should not be generalised to other domains without replication.
- All Entities have a single generic type, so the experiment cannot test type-aware
  weighting or biomedical entity linking.
- Graph candidates are capped at 200 per question to make the ablation tractable; the
  production retriever uses 20. The production strategy reproduced production ranking
  exactly on a 10-question check.
- Gate thresholds are empirical development quantiles plus boundary controls. No
  threshold outside the observed similarity range was tuned.
- Generation quality (ROUGE-L/BERTScore) is outside Phase 4.2 and remains blocked because
  Ollama is not installed. No generation numbers are reported.
- The paired bootstrap describes uncertainty on this sample; it is not a claim about the
  broader PubMedQA population.

## 9. Reproduction

```powershell
.\.venv\Scripts\python.exe scripts\run_phase4_2_graph_ablation.py `
  --sample-size 200 `
  --dev-fraction 0.5 `
  --split-seed 1042 `
  --universe-limit 200 `
  --output reports\tables\phase4_2_graph_ablation.json `
  --per-question-output reports\tables\phase4_2_per_question.jsonl `
  --figures-dir reports\figures
```

Outputs:

| Artifact | Path |
| --- | --- |
| Full report | `reports/tables/phase4_2_graph_ablation.json` |
| Strategy metrics table | `reports/tables/phase4_2_strategy_metrics.csv` |
| Gate grid table | `reports/tables/phase4_2_gate_grid.csv` |
| Gate sensitivity table | `reports/tables/phase4_2_gate_sensitivity.csv` |
| Per-question rows (1,200) | `reports/tables/phase4_2_per_question.jsonl` |
| Recall@5 chart | `reports/figures/phase4_2_recall5.png` |
| Recall@10 chart | `reports/figures/phase4_2_recall10.png` |
| MRR chart | `reports/figures/phase4_2_mrr.png` |
| Rank-change chart | `reports/figures/phase4_2_rank_changes.png` |
| Gate acceptance/rejection chart | `reports/figures/phase4_2_gate_acceptance.png` |
| Development vs holdout chart | `reports/figures/phase4_2_dev_vs_holdout.png` |

## 10. Integrity checks

- **Production ranking unchanged.** The experimental module does not import or call the
  production reranker except for the reproduction check.
- **Production reproduction.** `graph_production` matched the production retriever
  exactly on 10/10 checked questions.
- **Phase 4 reproduction.** Full-sample `graph_production` metrics (Recall@5 0.740,
  Recall@10 0.915, MRR 0.4594) match the Phase 4 live Neo4j results exactly.
- **Fixed inputs.** Seed 42, the same 200 questions, the same vector seeds, the same graph
  universe, and top-k 10.
- **No reference-answer leakage.** Reference answers are used only by the evaluator and
  are never passed to retrieval.
- **No graph writes.** Neo4j is queried read-only; the graph was not rebuilt or reset.
- **Phase 1/2 hashes unchanged:**

| Artifact | SHA-256 prefix | Status |
| --- | --- | --- |
| `articles_chunkable.jsonl` | `32d3dedd` | MATCH |
| `chunks_semantic.jsonl` | `87acf4eb` | MATCH |
| `embeddings_semantic.jsonl` | `ee23452a` | MATCH |
| `graph_manifest.json` | `60a80eb3` | MATCH |
| `retrieval_metadata.json` | `14f780a9` | MATCH |
| `pubmedqa_eval.jsonl` | `ab928e11` | MATCH |

- **Tests.** 21 new tests cover Entity document frequency, IDF, generic weighting,
  relevance gates, candidate filtering, duplicates, determinism, empty expansion, missing
  Entities, invalid thresholds, threshold selection, rank-change counting, and paired
  bootstrap. Full suite: 152 passed, 3 skipped (live Neo4j and network integration tests
  are opt-in).
- **Lint/format.** Ruff check and Ruff format pass on the new files.

## 11. Files added

| File | Purpose |
| --- | --- |
| `src/sci_graphrag/evaluation/graph_optimization.py` | Isolated strategies, IDF statistics, gates, split, bootstrap, rank summaries |
| `src/sci_graphrag/evaluation/graph_optimization_plots.py` | Ablation charts |
| `scripts/run_phase4_2_graph_ablation.py` | End-to-end experiment runner |
| `tests/evaluation/test_graph_optimization.py` | Unit tests for the experimental logic |
| `docs/phase4_graph_optimization.md` | This document |

Production retrieval code, configuration defaults, Phase 1 data, Phase 2 graph data, and
embeddings were not modified.
