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
