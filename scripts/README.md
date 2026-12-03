# Scripts

Phase-specific command-line entry points and reproducible experiment scripts.

## Phase 1

```powershell
$env:NCBI_EMAIL = "you@example.org"
python scripts/run_phase1.py
```

The script writes ignored artifacts under `data/` and diagnostics under `reports/`, then prints a JSON summary. It does not commit or download datasets into Git.
