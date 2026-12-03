# Integration tests

Integration tests require external infrastructure, such as a running Neo4j instance. They are excluded by default with:

```powershell
pytest -m "not integration"
```

No integration tests are implemented in Phase 0.
