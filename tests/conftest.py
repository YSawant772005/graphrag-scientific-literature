"""Shared pytest fixtures for Phase 0 tests."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from sci_graphrag.config.settings import get_settings, reload_settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_graphrag_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Prevent developer environment variables from leaking into tests."""
    for key in list(os.environ):
        if key.startswith("GRAPHRAG_"):
            monkeypatch.delenv(key, raising=False)
    for key in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "NCBI_API_KEY",
        "NCBI_EMAIL",
        "OPENAI_API_KEY",
        "NEO4J_PASSWORD",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("GRAPHRAG_PROJECT_ROOT", str(PROJECT_ROOT))
    reload_settings()
    yield
    get_settings.cache_clear()
