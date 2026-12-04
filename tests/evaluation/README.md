# Evaluation tests

Phase 4 unit tests for dataset filtering and PMID matching, Recall@k and MRR edge cases,
exact in-memory retrieval, ROUGE-L and BERTScore adapters, missing generated answers,
report generation, leakage detection, charts, and runner orchestration.

The BERTScore test uses an injected scorer so it does not download a model. ROUGE-L tests
use the real `rouge-score` package on controlled fixture text. Fixture scores are test
values, not experimental results.

Run:

```powershell
pytest -q tests/evaluation
```
