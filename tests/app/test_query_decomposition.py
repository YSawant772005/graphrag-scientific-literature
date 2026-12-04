"""Tests that query decomposition remains an honest unavailable placeholder."""

from __future__ import annotations

import pytest

from app.services.query_decomposition import (
    ProviderBackedQueryDecomposer,
    QueryDecompositionUnavailable,
)
from sci_graphrag.config import get_settings


def test_query_decomposition_reports_unavailable_without_fabricating_subquestions() -> None:
    decomposer = ProviderBackedQueryDecomposer(get_settings())

    status = decomposer.status()

    assert status.available is False
    assert "placeholder" in status.message
    with pytest.raises(QueryDecompositionUnavailable, match="no decomposition"):
        decomposer.decompose("What evidence is available?")
