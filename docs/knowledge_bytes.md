# Knowledge Bytes — GraphRAG for Scientific Literature

A concise technical guide covering the end-to-end **architecture workflow** and the key **engineering knowledge bytes** distilled from building, benchmarking, and hardening this scientific GraphRAG system.

---

## 1. Project Architecture & End-to-End Workflow

The system separates **offline corpus & graph construction** (Phases 1–2) from **online question answering, claim verification, and evaluation** (Phases 3–5), ensuring evaluation ground truth never leaks into retrieval or generation.

```mermaid
flowchart TB
    subgraph Offline["1 · Offline Data & Knowledge Graph Pipeline (Phases 1–2)"]
        A["NCBI PubMed E-utilities<br/>1,000 PubMedQA PMIDs + 4,000 seeded PMIDs"] --> B["Clean & Filter<br/>4,990 chunkable abstracts (10 excluded)"]
        B --> C["Chunking Strategies<br/>Fixed · Sentence · Semantic (Agglomerative)"]
        C --> D["Sentence-Transformers<br/>all-MiniLM-L6-v2 (384-dim vectors)"]
        D --> E["SciSpacy Entity Extraction<br/>en_core_sci_sm (78,184 Entities)"]
        D --> F[("Neo4j + APOC + GDS<br/>4,990 Articles · 33,683 Chunks<br/>387,955 Relationships · Vector Index")]
        E --> F
    end

    subgraph Online["2 · Online Query, Verification & UI Workflow (Phases 3–5)"]
        Q["User Scientific Question"] --> OptDec{"Optional Query<br/>Decomposition?"}
        OptDec -- "Yes (validated subquestions)" --> Enc["Encode Queries<br/>all-MiniLM-L6-v2 (384-dim)"]
        OptDec -- "No" --> Enc
        Enc --> Vec["Neo4j Vector Search<br/>chunk_embedding (cosine, vector-only default)"]
        Vec --> Exp{"Experimental<br/>Graph / GDS?"}
        Exp -- "Production Default" --> Ev["Deduplicated Evidence Passages"]
        Exp -- "Experimental" --> GExp["Shared-Entity Expansion /<br/>GDS PageRank & Betweenness"] --> Ev
        Ev --> Gen["Bounded LLM Generation<br/>OpenAI / Ollama / TGI (Strict JSON Claims)"]
        Gen --> Ver["Claim-Level Evidence Verifier<br/>SUPPORTED · CONTRADICTED · NOT_ESTABLISHED"]
        Ver --> UI["Streamlit Split Workspace<br/>Verified Key Findings ↔ Passages & Plotly Subgraph"]
    end

    F -. "Read-only queries" .-> Vec
    F -. "Query-scoped subgraph" .-> UI
```

### Step-by-Step Workflow
1. **Ingest & Isolate (`Phase 1`):** Fetch 5,000 PubMed abstracts via NCBI E-utilities (`1,000` PubMedQA-linked + `4,000` seeded supplemental). PubMedQA `long_answer`, `final_decision`, and `context` labels are stored separately for evaluation only and never enter chunks or prompts.
2. **Chunk & Embed (`Phase 1`):** Segment abstracts using fixed-token, sentence-boundary, and agglomerative semantic clustering (`33,683` semantic chunks), then encode each chunk into a normalized `384`-dimensional `all-MiniLM-L6-v2` vector.
3. **Construct Knowledge Graph (`Phase 2`):** Batch-load `Article`, `Chunk`, and `Entity` nodes (`HAS_CHUNK`, `MENTIONS`), run Neo4j GDS approximate kNN (`cosine > 0.85`) for `9,589` `SEMANTIC_SIMILAR` edges, and verify the `ONLINE` `chunk_embedding` vector index.
4. **Retrieve Evidence (`Phase 3` & `Phase 4.2`):** Encode the user query once, retrieve top-k semantic chunks via Neo4j vector search (production default), and optionally decompose complex questions or inspect experimental graph expansion / GDS centrality.
5. **Generate & Verify Claims (`Phase 5.3+`):** Prompt the explicitly configured LLM (`openai`, `ollama`, or `tgi`) to emit atomic claims with `chunk_id` citations, reject unknown/malformed citations, and verify every claim for sentence-level polarity, numeric grounding, and causal overreach before displaying findings.
6. **Explore Interactively (`Phase 5 UI`):** Present verified findings side-by-side with clickable `PMID` source passages and a dark-slate interactive Plotly `Article`–`Chunk`–`Entity` subgraph.

---

## 2. Knowledge Bytes

### Byte 1 — Semantic Chunking vs. Baseline Chunking (Measure, Don't Assume)
- **Concept:** Semantic chunking embeds individual sentences with `all-MiniLM-L6-v2` and groups topically related sentences using agglomerative clustering, preserving sentence and article provenance (`<PMID>:semantic:<index>`).
- **Measured Result (200-question Phase 4 offline sample):**
  - Fixed-token: `Recall@5 = 0.995`, `Recall@10 = 0.995`, `MRR = 0.980`
  - Sentence-boundary: `Recall@5 = 0.995`, `Recall@10 = 1.000`, `MRR = 0.988`
  - Semantic clustering: `Recall@5 = 0.995`, `Recall@10 = 0.995`, `MRR = 0.967`
- **Takeaway:** On short structured abstracts, all three strategies achieve near-ceiling recall (`~99.5%`), while sentence-boundary slightly leads MRR. Semantic chunking shines primarily as the unit of graph linkage (`Chunk`–`Entity`–`Chunk`).

### Byte 2 — Why Naive Graph Expansion Degraded Retrieval (`0.964` → `0.459` MRR)
- **What Happened:** Expanding 2 hops through `(:Chunk)-[:MENTIONS]->(:Entity)<-[:MENTIONS]-(:Chunk)` and reranking with equal weights `(V + G + E) / 3` dropped live Neo4j `MRR` from `0.964` (vector-only) to `0.459` and displaced the target article out of top-10 for 15/200 questions.
- **Root Cause:** `en_core_sci_sm` assigns the generic `ENTITY` label to broad scientific words (`patients` in `8,935` chunks, `study` in `3,893`, `results` in `2,909`). Graph candidates had a mean query cosine of only `0.162` (vs `0.589` for vector seeds), yet received fixed graph/entity bonuses that outranked true vector matches.
- **Ablation Lesson (`Phase 4.2`):** Weighting entities by smoothed IDF (`E_idf`) improved holdout MRR from `0.472` to `0.744`, and adding a cosine relevance gate reached `0.800`, yet neither beat vector-only (`0.965`). **Decision:** Keep vector-only retrieval as the production default and isolate graph reranking as experimental.

### Byte 3 — Neo4j GDS Subgraph Centrality & Boilerplate Entity Filtering
- **Pattern:** Instead of computing centrality across the entire 116k-node graph, [`GdsSubgraphRanker`](file:///c:/Users/Dell/OneDrive/Desktop/Documents/Default%20Project/graphrag-scientific-literature/src/sci_graphrag/retrieval/graph_reranking.py) projects only the retrieved chunks and their non-generic entities into a temporary GDS graph via `gds.graph.project(...)`, runs `gds.pageRank.stream` or `gds.betweenness.stream`, and drops the projection in `finally`.
- **Why Filter Generic Entities First:** Stripping boilerplate terms (`patients`, `study`, `methods`, `cohort`, etc.) and high-document-frequency entities prevents hubs like `"study"` from dominating PageRank/Betweenness scores.

### Byte 4 — Citation ID Validation $\neq$ Scientific Truthfulness
- **Critical Bug Discovered:** During live `qwen2.5:0.5b` testing, an answer passed structural citation validation (`2/2` Chunk IDs resolved to retrieved chunks) while **contradicting** its cited abstract—claiming physicians *knew* medical care costs when the abstract concluded *"few respondents estimated costs accurately"* and *"little awareness"*.
- **Solution ([verification.py](file:///c:/Users/Dell/OneDrive/Desktop/Documents/Default%20Project/graphrag-scientific-literature/src/sci_graphrag/generation/verification.py)):**
  1. Generate atomic factual claims paired with `supporting_chunk_ids`.
  2. Verify each claim deterministically on **overlapping sentences** inside its cited (and retrieved) passages for:
     - **Polarity / directional contradiction** (`few`/`little`/`not`/`reduced` vs `know`/`increased`) → `CONTRADICTED`.
     - **Quantitative fabrication** (numbers/percentages absent from the cited passage) → `NOT_ESTABLISHED`.
     - **Causal overreach** (`causes`/`proves` when the source states `associated with`/`correlated`) → `NOT_ESTABLISHED`.
  3. Combine conservatively with an optional second-stage LLM verifier (which can downgrade a claim but cannot override a deterministic block).
  4. Synthesize the final answer exclusively from `SUPPORTED` claims and surface excluded claims explicitly.

### Byte 5 — Zero-Leakage Evaluation & Multi-Scenario Metrics
- **Leakage Guard:** `detect_reference_leakage()` scans serialized evaluation reports to guarantee PubMedQA `long_answer` text never leaks into retrieval or per-question payloads.
- **Beyond Overlap Metrics:** While ROUGE-L and BERTScore measure surface similarity to reference abstracts, [`answer_quality.py`](file:///c:/Users/Dell/OneDrive/Desktop/Documents/Default%20Project/graphrag-scientific-literature/src/sci_graphrag/evaluation/answer_quality.py) tracks `claim_support_rate`, `contradiction_rate`, `unsupported_claim_rate`, `insufficient_evidence_abstention_accuracy`, and `citation_provenance_rate` across 6 scientific categories (`answerable`, `insufficient_evidence`, `conflicting_findings`, `quantitative`, `causality_association`, `multi_article`), plus a blind CSV worksheet for human annotation.

### Byte 6 — Honest LLM Provider Architecture & Failure Transparency
- **No Silent Fallback:** The app never swaps providers silently or fabricates mock answers when an endpoint fails.
- **Non-Billable Preflight:** `check_provider_availability` uses `GET /api/tags` (Ollama), `GET /v1/models` (OpenAI), or `GET /health` (TGI) without spending generation tokens.
- **Actionable Error Codes:** On `HTTPError`, `AnswerGenerator` safely extracts only the short sanitized `error.code` (e.g. `HTTP 429 (credit_balance_exhausted)` vs `rate_limit_exceeded`) without exposing secrets or raw payloads.

### Byte 7 — Streamlit State & Dark-Mode UI Engineering
- **Callback Ordering Rule:** Modifying a widget-bound key (`st.session_state["retrieval_mode"]`) *after* its widget renders raises `StreamlitWidgetAlreadyInstantiatedError`. Using `on_click=restore_search_history` executes before widgets instantiate on rerun.
- **Live Sidebar Updates:** Rendering sidebar history via an `st.empty()` placeholder populated *after* `_run_search()` ensures **Recent searches** updates on the exact same click.
- **Theme Consistency:** Defining `.streamlit/config.toml` (`#0B1120` canvas, `#38BDF8` accent, `#F1F5F9` text) prevents dark-mode text-on-white-background contrast failures.
