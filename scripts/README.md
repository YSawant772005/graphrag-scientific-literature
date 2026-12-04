# Scripts

Phase-specific command-line entry points and reproducible experiment scripts.

## Phase 1

```powershell
$env:NCBI_EMAIL = "you@example.org"
python scripts/run_phase1.py
```

The script writes ignored artifacts under `data/` and diagnostics under `reports/`, then prints a JSON summary. It does not commit or download datasets into Git.

## Phase 2

```powershell
python scripts/run_phase2.py
```

This requires a running Neo4j instance configured through `.env` and the `phase2`
dependencies. It reads the Phase 1 semantic chunks and 384-dimensional embeddings without
re-running Phase 1 or reading PubMedQA evaluation records.

## Phase 3

```powershell
python scripts/run_phase3_evaluation.py --sample-size 10 --seed 42 --top-k 5
```

Add `--generate` to request answers from the configured provider. See
`docs/phase3_retrieval.md` for provider setup and interpretation limits.

## Phase 4

```powershell
python -m pip install -e ".[phase4]"
python scripts/run_phase4_evaluation.py `
  --sample-size 200 --seed 42 --top-k 10 --mode offline
```

`--mode offline` runs exact in-memory vector retrieval for fixed, sentence, and semantic
chunking without Neo4j or an LLM. `--mode all` also attempts semantic vector and
graph-expanded retrieval against Neo4j and records unavailability. The live Neo4j path has
been executed against the existing graph; graph expansion lowered the target-Article
proxy on the 200-question sample. Add `--generate` for live answers or
`--predictions <path>` to score precomputed answers with ROUGE-L and BERTScore. Live
generation still requires an installed Ollama instance and the configured `llama3.1`
model. The runner writes Git-ignored reports, per-question results, and charts; see
`docs/phase4_evaluation.md`.
