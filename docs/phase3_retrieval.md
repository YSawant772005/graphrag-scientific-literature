# Phase 3 — Retrieval and answer generation

Phase 3 answers a scientific question from the already-built Neo4j knowledge graph.
It reuses the Phase 1 `all-MiniLM-L6-v2` encoder and stored 384-dimensional Chunk
embeddings. Retrieval and generation are separate components, and Phase 3 does not write
to Neo4j or modify Phase 1 artifacts.

## Architecture

```mermaid
flowchart LR
    Q[Scientific question] --> E[all-MiniLM-L6-v2 query embedding]
    E --> V[Neo4j Chunk vector index]
    V --> S[Top-k vector seeds]
    S --> X[Shared Entity expansion<br/>Chunk → Entity → Chunk]
    S --> D[Deduplicate and rerank]
    X --> D
    D --> R[Ranked evidence with Article and Chunk IDs]
    R --> L[Configured OpenAI / Ollama / TGI-compatible provider]
    L --> A[Structured answer or explicit insufficiency]
```

`GraphRAGRetriever.retrieve(query, top_k=5, expand_graph=True)` returns a
`RetrievalResult` with three distinct collections:

- `vector_results`: the original vector-index results, in vector-search order.
- `graph_expanded_results`: non-seed Chunks found through shared `Entity` nodes.
- `ranked_results`: the final `top_k` candidates, with source and score metadata.

Each result includes Chunk text, `article_id` (`pmid:<PMID>`), `chunk_id`
(`<PMID>:semantic:<index>`), raw cosine similarity, vector score/rank where applicable,
graph distance, shared Entities, source seeds, and reranking score. The top-level
`sci_graphrag.retrieval.retrieve` function uses the active project settings and manages
the Neo4j connection.

## Vector retrieval

The query is encoded once with the configured project embedding model. Existing corpus
embeddings are not regenerated. Search uses the existing `chunk_embedding` vector index,
over `Chunk.embedding`, 384 dimensions, cosine similarity. The default `auto` query mode
uses Cypher 25 `SEARCH` where supported and otherwise uses Neo4j's legacy
`db.index.vector.queryNodes` procedure. The latter is deprecated by Neo4j and remains only
as a compatibility fallback; migration is a future task.

The vector index returns its normalized 0–1 score. The retriever recomputes raw cosine
similarity against each returned Chunk embedding so scoring is consistent across the
Cypher 25 and legacy query paths. Invalid queries, malformed vectors, and Neo4j failures
raise explicit errors rather than returning success-shaped empty results.

## Graph expansion and ranking

Expansion follows `(:Chunk)-[:MENTIONS]->(:Entity)<-[:MENTIONS]-(:Chunk)`, a two-edge
path. It excludes the original seed Chunk IDs, limits the number of additions using
`GRAPHRAG_GRAPH__MAX_EXPANDED_CHUNKS` (default 20), deduplicates Chunk IDs, and retains
the shared Entity and seed provenance. `GRAPHRAG_GRAPH__MAX_TRAVERSAL_DEPTH` is capped at
2; setting it below 2 disables this two-edge expansion. The current implementation does
not traverse `SEMANTIC_SIMILAR` edges.

Candidates use an explainable equal-weight baseline:

```text
S = (V + G + E) / 3
V = (cosine_similarity + 1) / 2
G = 1 / (1 + graph_distance)
E = n / (n + 1)
```

`n` is the number of distinct shared Entity names. Vector candidates have distance 0 and
no shared Entity contribution; graph candidates have distance 2. Each component is
normalized to `[0, 1]`, and the equal weights avoid implying a calibration that has not
been measured. This is a transparent starting baseline, not a validated relevance model.
Ties are resolved by cosine score and then Chunk ID.

Expansion quality is not guaranteed. All current Entity nodes use generic type `ENTITY`,
340 Chunks have no extracted Entities, and the Phase 2 similarity graph is an approximate
top-20 GDS graph rather than an exhaustive set of cosine-neighbor edges. The retrieval
expansion currently uses shared Entity mentions, not the approximate similarity edges.
Review vector seeds and graph additions separately when judging noise or useful evidence.
The Phase 2 `> 0.85` threshold applies only when constructing `SEMANTIC_SIMILAR` edges;
it does not filter vector results or Entity-expanded candidates.

## Answer generation

`AnswerGenerator.generate(question, evidence)` is independent of retrieval and accepts
only the question and retrieved Chunk evidence. It supports:

- `openai`: OpenAI Chat Completions-compatible API.
- `ollama`: local Ollama `/api/chat` endpoint.
- `tgi`: an OpenAI-compatible Text Generation Inference endpoint.

Configure `GRAPHRAG_LLM__PROVIDER`, the matching model and base URL, plus an API key only
where required. OpenAI also recognizes the local `OPENAI_API_KEY` alias; TGI can use
`GRAPHRAG_LLM__API_KEY`. Keep secrets in the ignored local `.env`, never in repository
files. The implementation uses HTTP with the standard library and does not silently
switch providers.

The prompt restricts generation to retrieved scientific evidence and requests a JSON
answer, sufficiency flag, and cited Chunk IDs. Returned Chunk citations are checked
against supplied evidence and converted to Article/Chunk references. Empty evidence
returns an explicit insufficiency answer without contacting the provider. Provider
unavailability, malformed output, and unknown citations are surfaced as errors.
Prompting and output validation improve traceability but do not guarantee scientific
correctness; review generated answers and cited source text.

## Reproducible retrieval comparison

Run the diagnostic comparison against the local evaluation JSONL and built graph:

```powershell
python scripts/run_phase3_evaluation.py --sample-size 10 --seed 42 --top-k 5
```

This selects eligible question/PMID pairs by sorting on Article ID and sampling with
`random.Random(seed)`. It compares the top-k vector results with the top-k combined
results and records graph additions (items in the expanded top-k that were not in the
vector-only top-k), Article IDs, and whether the PubMedQA-linked target Article appeared.
That target-Article hit is only a retrieval proxy, not a human relevance judgment or a
Phase 4 metric.

Add `--generate` to request separate answers using vector-only and expanded evidence:

```powershell
python scripts/run_phase3_evaluation.py --sample-size 10 --seed 42 --top-k 5 --generate
```

Use `--output path\to\report.json` to save a JSON copy. The comparison code reads only
each record's `pubid` and `question`. `long_answer`, `final_decision`, and `context` are
not passed to retrieval, prompts, or generation; answers and labels remain available
only to later evaluation work. The sample and results are diagnostic, not a corpus-wide
claim that graph expansion improves relevance. If the configured provider is unavailable,
generation fails explicitly; run the retrieval-only comparison without `--generate`.

The unit suite mocks external services. The live retrieval smoke test is read-only and
opt-in:

```powershell
$env:RUN_NEO4J_INTEGRATION_TESTS = "1"
pytest -q tests/integration/test_phase3_retrieval.py
```

It verifies an actual vector query and shared-Entity expansion without creating schema,
changing graph data, or using evaluation answers.

## Live Ollama validation procedure

The configured defaults are `GRAPHRAG_LLM__PROVIDER=ollama`,
`GRAPHRAG_LLM__OLLAMA_MODEL=llama3.1`, and
`GRAPHRAG_LLM__OLLAMA_BASE_URL=http://localhost:11434`. Ollama's native HTTP integration
uses `POST /api/chat` through Python's standard-library HTTP client; no dependency
change is required.

Install Ollama for Windows using the official installer from
[ollama.com/download](https://ollama.com/download). The Windows app normally starts the
service in the background. If the API is not responding and the Ollama app is not
already running, start `ollama serve` in a separate PowerShell window and leave it
running. In another PowerShell window, pull and verify the configured model:

```powershell
ollama pull llama3.1
ollama list
ollama show llama3.1
(Invoke-RestMethod -Method Get -Uri "http://localhost:11434/api/tags").models |
    Select-Object name
```

`ollama show llama3.1` must succeed and the `/api/tags` output must include the installed
model. Verify the application's effective provider settings without printing any
credentials:

```powershell
@'
from sci_graphrag.config import get_settings

settings = get_settings()
assert settings.llm.provider == "ollama"
assert settings.llm.ollama_model == "llama3.1"
assert settings.llm.ollama_base_url == "http://localhost:11434"
print(settings.llm.provider, settings.llm.ollama_model, settings.llm.ollama_base_url)
'@ | python -
```

Do not copy credentials into repository files.

Run the application against three deterministically selected PubMedQA questions. This
performs vector-only and graph-expanded retrieval and makes one generation request for
each evidence set:

```powershell
python scripts/run_phase3_evaluation.py `
  --sample-size 3 --seed 42 --top-k 5 --generate `
  --output reports/tables/phase3_ollama_smoke.json
```

The command uses the application’s configured provider and fails with a non-zero exit
if the provider is unavailable, the response is malformed, or a cited Chunk ID was not
in the supplied evidence. The following check verifies that all six generated answers
were returned and that every citation is present in that answer's retrieved evidence:

```powershell
@'
import json
from pathlib import Path

report = json.loads(
    Path("reports/tables/phase3_ollama_smoke.json").read_text(encoding="utf-8")
)
assert report["generation_enabled"] and report["sample_size"] == 3
assert len(report["comparisons"]) == 3
for row in report["comparisons"]:
    for mode, answer_key, evidence_key in (
        ("vector", "vector_answer", "vector_chunks"),
        ("expanded", "expanded_answer", "expanded_chunks"),
    ):
        answer = row[answer_key]
        assert answer is not None
        evidence_ids = {chunk["chunk_id"] for chunk in row[evidence_key]}
        citation_ids = {citation["chunk_id"] for citation in answer["citations"]}
        assert citation_ids <= evidence_ids
        if answer["sufficient_evidence"]:
            assert citation_ids
        print(row["article_id"], mode, "sufficient=", answer["sufficient_evidence"])
print("Validated six answers and their evidence citations.")
'@ | python -
```

The report includes questions, retrieved scientific text, generated answers, and
citations, but not `long_answer`, `final_decision`, or PubMedQA `context`; it is ignored
by Git under `reports/tables/`.

Check empty-evidence abstention independently. This path does not contact Ollama:

```powershell
@'
from sci_graphrag.config import get_settings
from sci_graphrag.generation import AnswerGenerator

answer = AnswerGenerator(get_settings()).generate(
    "What does the evidence show?",
    [],
)
assert not answer.sufficient_evidence and not answer.citations
assert "insufficient" in answer.answer.lower()
print(answer.answer)
'@ | python -
```

Check provider-error and timeout handling with the deterministic unit tests:

```powershell
python -m pytest -q tests/unit/test_generation.py
```

That test module simulates an HTTP 503 response and a request timeout, and verifies that
they surface as `GenerationError`. These are not live Ollama failure tests. To confirm
the connection-failure path against a local closed port without changing `.env`, run:

```powershell
@'
from types import SimpleNamespace
from sci_graphrag.config import get_settings
from sci_graphrag.generation import AnswerGenerator, GenerationError

settings = get_settings()
settings.llm.ollama_base_url = "http://127.0.0.1:1"
evidence = [SimpleNamespace(
    article_id="pmid:1",
    chunk_id="1:semantic:0000",
    text="A small test evidence passage.",
)]
try:
    AnswerGenerator(settings, timeout=1).generate("Test question?", evidence)
except GenerationError as exc:
    print("Expected provider error:", exc)
else:
    raise SystemExit("Expected the closed local port to fail.")
'@ | python -
```

Run the seeded 10-question comparison only after the three-question smoke test succeeds:

```powershell
python scripts/run_phase3_evaluation.py `
  --sample-size 10 --seed 42 --top-k 5 --generate `
  --output reports/tables/phase3_ollama_evaluation.json
```

This compares generated answers; it does not establish clinical correctness by itself.
Review each answer against its cited retrieved text. PubMedQA reference answers and
labels remain evaluation-only and are not passed into retrieval or generation.

## Phase 4.1 live validation status (2026-12-04)

**Neo4j retrieval: validated live.** The existing `neo4j:2026.10.2` compose service was
started from its existing data volume without rebuilding or resetting it. Verified counts
matched the Phase 2 manifest (4,990 Articles, 33,683 Chunks, 78,184 Entities, 344,683
`MENTIONS`) and vector index `chunk_embedding` was `ONLINE`. Both opt-in live tests passed:

```powershell
$env:RUN_NEO4J_INTEGRATION_TESTS = "1"
$env:NEO4J_PASSWORD = "<from local .env>"
pytest -q tests/integration/test_neo4j_external.py tests/integration/test_phase3_retrieval.py
```

The 200-question Phase 4 run then compared Neo4j vector-only and graph-expanded semantic
retrieval. Graph expansion reduced the target-Article proxy sharply (MRR 0.964 → 0.459;
Recall@10 0.990 → 0.915). This is consistent with the warning above about generic shared
Entities. It is a retrieval proxy, not a clinical judgment. Full tables and per-question
counts are in `docs/phase4_evaluation.md`; no ranking weights or algorithms were changed.

**Ollama generation: not validated live.** Ollama is not installed on this machine
(`ollama` is not on `PATH`; `http://localhost:11434` is unreachable). The configured
provider was left unchanged at `ollama` / `llama3.1` /
`http://localhost:11434`; no silent provider switch was made. To complete live generation,
install Ollama from [ollama.com/download](https://ollama.com/download), then run:

```powershell
ollama serve
ollama pull llama3.1
ollama list
ollama show llama3.1
```

After the API responds, run the three-question smoke test and citation checks in the
previous section, then the seeded 10-question comparison. Until then, generation metrics
remain unevaluated and no generated answers are reported.

**Generation paths validated without a model.** Empty-evidence abstention returned
`sufficient_evidence=False` with no citations. A request to a closed local port raised
`GenerationError` rather than returning success-shaped output. Provider HTTP-error and
timeout behavior remains covered by the deterministic unit tests. ROUGE-L and BERTScore
remain unmeasured because no genuine answers exist.
