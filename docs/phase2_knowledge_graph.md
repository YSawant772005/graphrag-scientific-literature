# Phase 2 — Neo4j knowledge graph

Phase 2 builds a Neo4j graph from the already-generated Phase 1 artifacts. It does not
re-download PubMed records or read the PubMedQA evaluation file.

## Verified live build

The live graph was independently validated on 2026-12-04. It contains 4,990 Article nodes,
33,683 Chunk nodes, 78,184 Entity nodes, 33,683 `HAS_CHUNK` relationships, 344,683
`MENTIONS` relationships, and 9,589 `SEMANTIC_SIMILAR` relationships. All 33,683 Chunk
embeddings contain 384 finite values, and the `chunk_embedding` cosine vector index is
`ONLINE`. The graph counts match the Phase 2 manifest.

## Graph shape

| Label / relationship | Properties | Identity |
| --- | --- | --- |
| `(:Article)` | `article_id`, `title`, `pub_date` | `article_id = "pmid:<PMID>"` |
| `(:Chunk)` | `chunk_id`, `text`, `embedding`, `article_id` | `chunk_id = "<PMID>:semantic:<index>"` |
| `(:Entity)` | `name`, `type` | Lower-cased normalized name + model label |
| `(:Article)-[:HAS_CHUNK]->(:Chunk)` | — | `MERGE` on endpoint keys |
| `(:Chunk)-[:MENTIONS]->(:Entity)` | — | `MERGE` on endpoint keys |
| `(:Chunk)-[:SEMANTIC_SIMILAR]->(:Chunk)` | `cosine_similarity` | Canonically oriented endpoint pair |

Uniqueness constraints protect all node identities. All writes use parameterized Cypher
`UNWIND` batches and `MERGE`, so rerunning the import updates node values without creating
duplicate nodes or links. Article and Chunk nodes are sourced only from the chunkable
article JSONL, semantic chunk JSONL, and matching semantic embedding JSONL. Evaluation
questions, answers, decisions, and context labels are not graph inputs.

## Biomedical entity extraction

The configured model is `en_core_sci_sm`. It detects scientific/biomedical entity spans;
the importer normalizes whitespace and case, keeps model labels, removes duplicate
mentions within a chunk, and links each unique mention back to its source Chunk.
Only spans returned by the model are considered, rather than treating every token as an
entity. Empty spans are valid. If spaCy/scispaCy or the configured model cannot load, the
import logs the issue, writes the Article/Chunk graph, reports entity extraction as
unavailable, and creates no MENTIONS relationships. Inference errors are counted and
reported per batch while later batches continue.

The small model's mention detector is not a biomedical ontology classifier: the model
documentation says its spans can be broad and may include verbs or ordinary words. It
does not provide typed categories such as DISEASE or CHEMICAL. The importer faithfully
stores its label (typically the generic `ENTITY` label); it does not guess disease,
chemical, gene, or other classes. Entity recall and precision should therefore be treated
as exploratory until evaluated or linked to an ontology.

In the independently audited graph, 340 chunks have no extracted entities and zero chunks
failed entity extraction. All 78,184 Entity nodes currently have the generic `ENTITY` type.
This is entity-span detection, not detailed biomedical entity classification.

Install the configured dependencies and model before running:

```powershell
python -m pip install -e ".[phase2]"
```

Install the `en_core_sci_sm` versioned model artifact published for the installed
scispaCy release using the [official model instructions](https://allenai.github.io/scispacy/).
The small model artifact is separate from the `scispacy` Python package.

## Neo4j configuration and startup

The existing Compose file configures Neo4j `2026.10.2`, APOC `2026.10.2`, and GDS
`2026.10`; Phase 2 does not upgrade these versions. Set a local password in `.env` (never
commit that file), then start the configured service:

```powershell
Copy-Item .env.example .env
# Set NEO4J_PASSWORD in .env to a private local value.
docker compose up -d neo4j
docker compose ps
```

The Python driver uses `GRAPHRAG_GRAPH__URI`, `GRAPHRAG_GRAPH__USER`,
`NEO4J_PASSWORD`, and `GRAPHRAG_GRAPH__DATABASE`. Other Phase 2 settings include:

- `GRAPHRAG_GRAPH__BATCH_SIZE` (default 500)
- `GRAPHRAG_GRAPH__ENTITY_MODEL` (default `en_core_sci_sm`)
- `GRAPHRAG_GRAPH__ENTITY_EXTRACTION_BATCH_SIZE` (default 64)
- `GRAPHRAG_GRAPH__SIMILARITY_THRESHOLD` (default 0.85)
- `GRAPHRAG_GRAPH__SIMILARITY_TOP_K` (default 20 neighbors per Chunk)
- `GRAPHRAG_GRAPH__SIMILARITY_CONCURRENCY` (default 1; GDS requires 1 when using a seed)
- `GRAPHRAG_GRAPH__VECTOR_INDEX_WAIT_SECONDS` (default 60)

Run Phase 2 only after Phase 1 artifacts and Neo4j are available:

```powershell
python scripts/run_phase2.py
```

The script validates connectivity, creates constraints, inserts the graph, waits for the
vector index to be `ONLINE`, and writes `data/manifests/graph_manifest.json`. On connection
or schema failure it exits with an explicit error. It does not start Phase 3.

## Embeddings, vector index, and semantic links

Phase 2 uses Phase 1's semantic chunks as the primary graph input. Each Chunk must have a
matching embedding JSONL row with exactly 384 finite numbers. The embedding is stored on
the node as a Neo4j `LIST<FLOAT>`. The vector index is configured for 384 dimensions and
cosine similarity; setup verifies the index name, node label, property, dimensions,
similarity function, and `ONLINE` state before proceeding.

For scalable similarity-graph construction, the importer projects Chunk embeddings into
the configured Neo4j Graph Data Science library and uses `gds.knn.stream` rather than a
Python all-pairs loop. GDS uses an approximate, iterative k-nearest-neighbor algorithm and
normalizes cosine scores from `[-1, 1]` to `[0, 1]`; Phase 2 converts scores back to raw
cosine and applies the strict `cosine_similarity > 0.85` condition. Candidate pairs are
canonically oriented and `MERGE`d, so self-links and duplicate edges are avoided.

The default `topK=20` bounds candidate links to each chunk's nearest neighbors. Consequently,
the graph is a bounded approximate neighbor graph: a qualifying pair outside the returned
top-K candidates is not guaranteed to be represented. Raising top-K can increase recall,
edge count, memory use, and GDS runtime; it does not change the similarity threshold.
GDS only permits `randomSeed` with `concurrency=1`, so Phase 2 defaults to single-threaded
kNN to preserve seeded behavior.
The graph manifest records the directed neighbor candidates emitted by kNN, the number of
unique undirected candidate pairs after canonicalization, and the number of unique pairs
above the threshold. These candidate counts describe kNN's emitted neighbor set, not every
internal similarity comparison performed by the approximate algorithm. The actual
persisted relationship count and run duration are also recorded. Estimate GDS memory for
the configured corpus before increasing top-K.

### Measured Phase 2 run

For the 2026-12-03 build, GDS emitted 673,660 directed neighbor candidates, which collapsed
to 509,902 unique undirected pairs; 9,589 pairs exceeded the strict 0.85 raw-cosine
threshold and were persisted.

An exact cosine check on a deterministic 500-chunk reservoir sample (seed 42, paired
semantic JSONL row order) compared all 124,750 unordered pairs. Five pairs exceeded 0.85
under exact cosine; two were present in the GDS graph, giving 40% recall and 100% precision
for this sample. The sample is small and contains only five qualifying pairs, so this is a
diagnostic observation, not a corpus-wide recall estimate. It confirms that top-K pruning
can miss qualifying pairs and that the graph must not be described as exhaustive.

Neo4j's `db.index.vector.queryNodes` procedure works but is deprecated and replaced by the
Cypher `SEARCH` clause. Migrating vector-query code is a future compatibility task; this
Phase 2 documentation cleanup does not migrate the procedure.

## Inspecting the graph

Run these examples in Neo4j Browser or `cypher-shell`:

```cypher
MATCH (a:Article) RETURN count(a) AS articles;
MATCH (c:Chunk) RETURN count(c) AS chunks;
MATCH (e:Entity) RETURN count(e) AS entities;

MATCH (c:Chunk {chunk_id: '21645374:semantic:0000'})-[:MENTIONS]->(e:Entity)
RETURN e.name, e.type;

MATCH (a:Chunk)-[:MENTIONS]->(e:Entity)<-[:MENTIONS]-(b:Chunk)
WHERE a <> b
RETURN e.name, a.chunk_id, b.chunk_id
LIMIT 25;

MATCH (c:Chunk {chunk_id: '21645374:semantic:0000'})
      -[r:SEMANTIC_SIMILAR]-(neighbor:Chunk)
RETURN neighbor.chunk_id, r.cosine_similarity
ORDER BY r.cosine_similarity DESC
LIMIT 20;
```

Phase 2 itself only builds the index and graph. Phase 3 now uses the index for read-only
vector retrieval and expands candidates through shared `Entity` nodes; it does not modify
the graph schema or data. See [`phase3_retrieval.md`](phase3_retrieval.md) for the query
flow and its limitations.

## Validation and current execution status

Unit tests exercise configuration, connection failure handling, batched `UNWIND`/`MERGE`
writes, extraction/normalization, strict similarity filtering, vector-index validation,
and idempotent graph-building logic with mocked Neo4j sessions. The opt-in live integration
test (`RUN_NEO4J_INTEGRATION_TESTS=1`) has also passed against Neo4j. The database was
healthy during the independent graph audit, which verified the node and relationship counts
above, uniqueness and integrity checks, and the online vector index. These live results are
distinct from the mocked unit-test coverage.
